"""Meme dataset pipeline.

    python src/pipeline.py                      # everything (resumable; caches OCR + images)
    python src/pipeline.py --limit 20           # 20 images per dataset (deterministic sample)
    python src/pipeline.py --only excel         # rebuild xlsx/csv/README/notebook/links from cache
    python src/pipeline.py --mode crop --sharpen --datasets MUTE

Raw dataset folders are only ever opened for reading. All output goes to processed/.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import JsonlCache, load_config, normalize_text, output_format_label, setup_logging, sha1_file, similarity  # noqa: E402
from dataset_io import enumerate_images, load_annotations, map_label  # noqa: E402
from imaging import TRANSFORM_VERSION, border_color, load_clean, phash_hex, save_image, transform  # noqa: E402
from ocr import OCREngine  # noqa: E402
import outputs  # noqa: E402
import qa  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to config.yaml (default: next to this script)")
    ap.add_argument("--limit", type=int, default=None, help="process only N images per dataset (seeded sample)")
    ap.add_argument("--mode", choices=["pad", "stretch", "crop"], default=None, help="resize mode (default from config: pad)")
    ap.add_argument("--sharpen", action="store_true", help="apply mild UnsharpMask after resizing")
    ap.add_argument("--datasets", nargs="*", default=None, help="dataset codes or names to process (default: all)")
    ap.add_argument("--only", choices=["excel"], default=None, help="excel = only rebuild sheet/CSV/README/notebook")
    ap.add_argument("--ignore-size-limit", action="store_true", help="write the Excel even if images/ > size_limit_mb")
    ap.add_argument("--no-sharpen-qa", action="store_true", help="skip the sharpen before/after QA image")
    return ap.parse_args()


# --------------------------------------------------------------------------- per dataset
def process_dataset(ds, cfg, mode, sharpen_on, limit, engine, log, out_dir):
    p = cfg["processing"]
    size = p["size"]
    fmt = "png" if p["image_format"].lower() == "png" else "jpeg"
    sharpen = p["sharpen"] if sharpen_on else None
    sig = json.dumps({"v": TRANSFORM_VERSION, "size": size, "mode": mode, "fmt": fmt,
                      "q": p["jpeg_quality"] if fmt == "jpeg" else None,
                      "sharpen": {k: sharpen[k] for k in ("radius", "percent", "threshold")} if sharpen else None,
                      "border": p["pad_border_px"], "fallback": list(p["pad_fallback_rgb"])}, sort_keys=True)
    langs = list(ds["ocr_languages"])
    lang_key = "+".join(langs)
    thr = p["readability_threshold"]

    items = enumerate_images(ds, cfg, log)
    ann = load_annotations(ds, log)
    if limit:
        rng = random.Random(f"{p['sample_seed']}-{ds['code']}")
        selected = sorted(rng.sample(items, min(limit, len(items))), key=lambda it: it.number)
    else:
        selected = items

    if ann:
        names = {it.src.name.casefold() for it in items} | {it.src.stem.casefold() for it in items}
        orphan = [k for k in ann if k not in names]
        if orphan:
            log.warning(f"[{ds['code']}] {len(orphan)} annotation rows have no image file, e.g. {orphan[:3]}")

    cache_dir = out_dir / "cache"
    src_cache = JsonlCache(cache_dir / f"source_{ds['name']}.jsonl", "key")
    out_cache = JsonlCache(cache_dir / f"output_{ds['name']}.jsonl", "new_name")
    ocr_cache = JsonlCache(cache_dir / f"ocr_{ds['name']}.jsonl", "key")
    img_dir = out_dir / "images" / ds["name"]
    img_dir.mkdir(parents=True, exist_ok=True)

    records, failed = [], 0
    stats = {"decoded": 0, "resized": 0, "ocr_orig": 0, "ocr_small": 0}
    for it in tqdm(selected, desc=f"{ds['name']:>8}", unit="img", dynamic_ncols=True):
        tag = f"[{ds['code']}] {it.rel} -> {it.new_name}"
        try:
            sha = sha1_file(it.src)
        except OSError as e:
            log.error(f"{tag}: FAILED to read file: {e!r} - skipped")
            failed += 1
            continue

        rgb = None

        def get_rgb():
            nonlocal rgb
            if rgb is None:
                rgb, _ = load_clean(it.src)
                stats["decoded"] += 1
            return rgb

        # ---- Step 1: load, clean, phash (cached by file content)
        meta = src_cache.get(sha)
        if meta is None:
            try:
                rgb, info = load_clean(it.src)
                stats["decoded"] += 1
                meta = {"key": sha, "width": rgb.width, "height": rgb.height, **info,
                        "phash": phash_hex(rgb),
                        "border_rgb": list(border_color(rgb, p["pad_border_px"], p["pad_fallback_rgb"]))}
                src_cache.put(meta)
            except Exception as e:  # noqa: BLE001
                log.error(f"{tag}: FAILED to open/decode (corrupt or unreadable): {e!r} - skipped")
                failed += 1
                continue

        # ---- Step 3 + 5: resize and save (cached by source hash + transform settings)
        out_path = img_dir / it.new_name
        o = out_cache.get(it.new_name)
        small = None
        fresh = (o is not None and o["src_sha1"] == sha and o["sig"] == sig and out_path.exists()
                 and sha1_file(out_path) == o["out_sha1"])
        if not fresh:
            try:
                small, tmeta = transform(get_rgb(), size, mode, tuple(meta["border_rgb"]), sharpen)
                save_image(small, out_path, fmt, p["jpeg_quality"])
                o = {"new_name": it.new_name, "src_sha1": sha, "sig": sig, "out_sha1": sha1_file(out_path),
                     "src_rel": it.rel, **tmeta}
                out_cache.put(o)
                stats["resized"] += 1
            except Exception as e:  # noqa: BLE001
                log.error(f"{tag}: FAILED to resize/save: {e!r} - skipped")
                failed += 1
                continue

        # ---- Step 2: OCR on the original full-resolution image
        k1 = f"orig|{lang_key}|{sha}"
        r1 = ocr_cache.get(k1)
        if r1 is None:
            try:
                res = engine.read(get_rgb(), langs)
                r1 = {"key": k1, "stage": "original", "file": it.rel, **res}
                ocr_cache.put(r1)
                stats["ocr_orig"] += 1
            except Exception as e:  # noqa: BLE001
                log.error(f"{tag}: OCR (original) FAILED: {e!r} - OCR fields left blank")
                r1 = {"text": None, "conf": None}

        # ---- Step 4: OCR on the 240x240 image
        k2 = f"small|{lang_key}|{o['out_sha1']}"
        r2 = ocr_cache.get(k2)
        if r2 is None:
            try:
                if small is None:
                    with Image.open(out_path) as im:
                        small = im.convert("RGB")
                res = engine.read(small, langs)
                r2 = {"key": k2, "stage": f"{size}px", "file": it.new_name, **res}
                ocr_cache.put(r2)
                stats["ocr_small"] += 1
            except Exception as e:  # noqa: BLE001
                log.error(f"{tag}: OCR ({size}px) FAILED: {e!r} - Readability left blank")
                r2 = {"text": None, "conf": None}

        # ---- Step 6: labels
        # label files may list "meme_12.jpg" or just "meme_12" (no extension)
        a = ann.get(it.src.name.casefold()) or ann.get(it.src.stem.casefold())
        if a is None and ann:
            log.warning(f"{tag}: no label row in the annotation files - Type/Binary_Label blank")
        a = a or {}
        type_, binary = map_label(ds, a.get("label_raw"), log, it.rel)
        orig_text = a.get("text") or None
        ocr_text = r1.get("text")
        readability = None
        if normalize_text(ocr_text) and r2.get("text") is not None:  # blank when no text in original
            readability = similarity(r2["text"], ocr_text)

        records.append({
            "File_Name": it.new_name,
            "Format": output_format_label(cfg),
            "Sentiment": "",
            "Dataset": ds["name"],
            "Type": type_,
            "Content_Category": "",
            "Binary_Label": binary,
            "Original_Label": a.get("label_raw"),
            "Target": (a.get("target_raw") or "").strip().casefold() or None,
            "OCR_Text": ocr_text,
            "OCR_Confidence": r1.get("conf"),
            "Original_Text": orig_text,
            "OCR_Match": similarity(ocr_text or "", orig_text) if orig_text else None,
            "Readability": readability,
            "Low_Readability": readability is not None and readability < thr,
            "Upscaled": bool(o["upscaled"]),
            "Duplicate_Of": "",
            "Original_File_Name": it.rel,
            "Original_Width": meta["width"],
            "Original_Height": meta["height"],
            "Scale": o["scale"],
            "Pad_Left": o["pad_left"],
            "Pad_Top": o["pad_top"],
            # internal (not exported)
            "_number": it.number,
            "_phash": meta["phash"],
            "_ocr_small_text": r2.get("text"),
            "_split": a.get("split"),
        })

    for c in (src_cache, out_cache, ocr_cache):
        c.close()
    info = {"inputs": len(selected), "total_in_dataset": len(items), "failed": failed,
            "limit": limit, "labelled": sum(1 for r in records if r["Type"]), **stats}
    return records, info


def load_reference_hashes(cfg: dict, log=None) -> list[dict]:
    """Memes processed elsewhere (e.g. by a teammate), as {File_Name, Dataset, _phash}.
    They are compared against but never written to this run's sheet."""
    out, base = [], cfg["_config_path"].parent
    names_here = {ds["name"] for ds in cfg["datasets"]}
    for ref in cfg["processing"].get("reference_hashes") or []:
        path = (base / ref).resolve()
        if not path.exists():
            if log:
                log.error(f"reference hash file not found: {path}")
            continue
        import csv
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("PHash") and row.get("Dataset") not in names_here:
                    out.append({"File_Name": row["File_Name"], "Dataset": row["Dataset"], "_phash": row["PHash"]})
    return out


def mark_duplicates(records: list[dict], cfg: dict, reference: list[dict] | None = None) -> None:
    maxd = cfg["processing"]["phash_max_distance"]
    order_ds = {ds["name"]: i for i, ds in enumerate(cfg["datasets"])}
    recs = sorted(records, key=lambda r: (order_ds.get(r["Dataset"], 999), r["_number"]))
    if not recs:
        return
    ref = list(reference or [])        # reference memes count as "earlier" than everything here
    allr = ref + recs
    h = np.array([int(r["_phash"], 16) for r in allr], dtype=np.uint64)
    for r in recs:
        r["Duplicate_Of"] = ""
    for i in range(max(1, len(ref)), len(allr)):
        d = np.bitwise_count(h[:i] ^ h[i])
        idx = np.nonzero(d <= maxd)[0]
        if idx.size:
            idx = sorted(idx.tolist(), key=lambda j: (int(d[j]), j))
            names = [allr[j]["File_Name"] for j in idx[:20]]
            allr[i]["Duplicate_Of"] = "; ".join(names) + (f"; (+{len(idx) - 20} more)" if len(idx) > 20 else "")


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


# --------------------------------------------------------------------------- main
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    args = parse_args()
    cfg = load_config(args.config)
    out_dir: Path = cfg["_output_dir"]
    for sub in ("images", "cache", "logs", "qa", "notebooks"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log = setup_logging(out_dir / "logs" / "errors.log")
    log.info(f"===== run started: {' '.join(sys.argv[1:]) or '(full run)'}")

    p = cfg["processing"]
    mode = args.mode or p["mode"]
    sharpen_on = bool(args.sharpen or p["sharpen"]["enabled"])
    want = {s.upper() for s in args.datasets} if args.datasets else None
    datasets = [ds for ds in cfg["datasets"] if not want or ds["code"].upper() in want or ds["name"].upper() in want]

    rec_path = out_dir / "cache" / "records.json"
    store = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {"run": {"datasets": {}}, "records": []}
    engine = OCREngine(p["ocr"]["gpu"], p["ocr"]["paragraph_x_ths"], p["ocr"]["paragraph_y_ths"])
    t0 = time.time()

    if args.only != "excel":
        print(f"OCR device: {engine.device}   mode: {mode}   sharpen: {sharpen_on}   limit: {args.limit or 'none'}")
        keep = [r for r in store["records"] if r["Dataset"] not in {d["name"] for d in datasets}
                and r["Dataset"] in {d["name"] for d in cfg["datasets"]}]
        new_records = []
        for ds in datasets:
            recs, info = process_dataset(ds, cfg, mode, sharpen_on, args.limit, engine, log, out_dir)
            new_records += recs
            store["run"]["datasets"][ds["name"]] = info
            print(f"  {ds['name']}: {len(recs)} processed, {info['failed']} failed  "
                  f"(decoded {info['decoded']}, resized {info['resized']}, OCR orig {info['ocr_orig']}, OCR {p['size']}px {info['ocr_small']})")
        records = keep + new_records
        reference = load_reference_hashes(cfg, log)
        if reference:
            print(f"  comparing against {len(reference)} reference memes for cross-team duplicates")
        mark_duplicates(records, cfg, reference)
        store["records"] = records
        store["run"].update({"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "mode": mode,
                             "sharpen": sharpen_on, "ocr_device": engine.device,
                             "ocr_calls": engine.calls, "ocr_seconds": round(engine.seconds, 1)})
        tmp = rec_path.with_name("records.json.tmp")
        tmp.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
        tmp.replace(rec_path)
    else:
        if not store["records"]:
            sys.exit("No cache/records.json yet - run the pipeline first.")
        records = store["records"]
        store["run"]["generated"] = datetime.now().strftime("%Y-%m-%d %H:%M")

    run_info = store["run"]
    ds_order = {ds["name"]: i for i, ds in enumerate(cfg["datasets"])}
    records.sort(key=lambda r: (ds_order.get(r["Dataset"], 999), r["_number"]))

    # ---- size check (Step 5)
    img_bytes = dir_size(out_dir / "images")
    limit_mb = p["size_limit_mb"]
    print(f"processed/images total: {img_bytes / 2**20:.1f} MB")
    if img_bytes > limit_mb * 2**20 and not args.ignore_size_limit:
        msg = (f"STOP: processed/images is {img_bytes / 2**20:.0f} MB > {limit_mb} MB (GitHub repo size). "
               "Excel not written. Options: set processing.image_format: jpeg (quality 95) and re-run, "
               "or re-run with --ignore-size-limit.")
        log.error(msg)
        print(msg)
        sys.exit(2)

    # ---- Step 7/8/9 outputs
    rows = outputs.finalize_rows(cfg, records)
    outputs.write_excel(cfg, rows, run_info, out_dir / "memes_master.xlsx")
    outputs.write_csv(rows, out_dir / "memes_master.csv")
    outputs.write_readme_md(cfg, run_info, rows, out_dir / "README.md")
    outputs.write_notebook(cfg, out_dir / "notebooks" / "load_dataset.ipynb")
    outputs.write_gitignore(cfg, out_dir / ".gitignore")

    # ---- Step 10 QA
    for ds in cfg["datasets"]:
        qa.contact_sheet(ds["name"], records, out_dir / "images", out_dir / "qa" / f"contact_sheet_{ds['name']}.png",
                         p["sample_seed"])
    sharpen_res = []
    if args.only != "excel" and not args.no_sharpen_qa:
        try:
            sharpen_res = qa.sharpen_comparison(cfg, records, engine, out_dir / "qa" / "sharpen_comparison.png")
        except Exception as e:  # noqa: BLE001
            log.error(f"sharpen comparison failed: {e!r}")
    checks = qa.run_checks(cfg, records, run_info, out_dir)

    # ---- summary
    S = ["", "=" * 72, "SUMMARY", "=" * 72]
    for ds in cfg["datasets"]:
        name = ds["name"]
        rs = [r for r in records if r["Dataset"] == name]
        info = run_info["datasets"].get(name, {})
        if not rs and not info:
            continue
        m = [r["OCR_Match"] for r in rs if r["OCR_Match"] is not None]
        rd = [r["Readability"] for r in rs if r["Readability"] is not None]
        S.append(f"{name:<8} rows {len(rs):>5} | failed {info.get('failed', '?'):>3} | labelled {sum(1 for r in rs if r['Type']):>5} | "
                 f"duplicates {sum(1 for r in rs if r['Duplicate_Of']):>4} | upscaled {sum(1 for r in rs if r['Upscaled']):>5} | "
                 f"low readability {sum(1 for r in rs if r['Low_Readability']):>5} | "
                 f"mean OCR_Match {np.mean(m):.3f} (n={len(m)})" if m else
                 f"{name:<8} rows {len(rs):>5} | failed {info.get('failed', '?'):>3} | labelled {sum(1 for r in rs if r['Type']):>5} | "
                 f"duplicates {sum(1 for r in rs if r['Duplicate_Of']):>4} | upscaled {sum(1 for r in rs if r['Upscaled']):>5} | "
                 f"low readability {sum(1 for r in rs if r['Low_Readability']):>5} | mean OCR_Match n/a (no Original_Text)")
        if rd:
            S.append(f"{'':<8} mean Readability {np.mean(rd):.3f}")
    S.append(f"processed/images: {img_bytes / 2**20:.1f} MB (limit {limit_mb} MB)")
    if run_info.get("ocr_calls"):
        S.append(f"OCR: {run_info['ocr_calls']} calls in this run, {run_info['ocr_seconds']:.0f} s "
                 f"({run_info['ocr_seconds'] / run_info['ocr_calls']:.2f} s/call on {run_info['ocr_device']})"
                 + (f", {engine.cpu_fallbacks} image(s) retried on CPU after GPU out-of-memory" if engine.cpu_fallbacks else ""))
    if sharpen_res:
        S.append("sharpen QA (Readability default -> sharpened): " +
                 ", ".join(f"{s['File_Name']} {s['readability_default']} -> {s['readability_sharpen']}" for s in sharpen_res))
    S.append("")
    S += checks
    todo = outputs.placeholders_left(cfg)
    no_ann = [ds["name"] for ds in cfg["datasets"] if not ds["annotations"]]
    S.append("")
    S.append("CONFIG TO FILL BEFORE UPLOADING: " + (", ".join(todo) if todo else "none (links are final)"))
    if no_ann:
        S.append("DATASETS WITHOUT ANNOTATION FILES: " + ", ".join(no_ann))
    S.append(f"errors/warnings log: {out_dir / 'logs' / 'errors.log'}")
    S.append(f"elapsed: {time.time() - t0:.0f} s")
    text = "\n".join(S)
    print(text)
    (out_dir / "qa" / "summary.txt").write_text(text + "\n", encoding="utf-8")
    log.info(f"===== run finished ({time.time() - t0:.0f} s)")
    if any(line.startswith("FAIL") for line in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Step 0: inspect raw dataset folders and suggest config.yaml entries.

    python src/inspect_datasets.py --config path/to/config.yaml

For every folder inside paths.datasets_root it reports: number of images, real
file formats (vs. extension), colour modes, images smaller than the output size,
unreadable files, and every annotation file it finds (columns, likely image /
label / text columns, label values). It then suggests a dataset entry for
config.yaml. If the config still has `datasets: []`, the suggestions are written
straight into it (lines that need a human decision are marked  # CHECK).
Nothing in the dataset folders is changed.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image  # noqa: E402

from common import load_config, natural_key  # noqa: E402
from dataset_io import IMAGE_EXTS, _read_rows  # noqa: E402

ANN_EXTS = {".xlsx": "xlsx", ".csv": "csv", ".tsv": "tsv", ".jsonl": "jsonl", ".json": "json"}
BN_RE = re.compile(r"[ঀ-৿]")
NEG_RE = re.compile(r"(^|[^a-z])(not|non|no|none|neutral|benign|harmless)([^a-z]|$)|^0(\.0)?$", re.I)
KNOWN_CODES = {"bhm": "BHM", "banmime": "BANMIME", "bn-hib": "BNHIB", "bnhib": "BNHIB",
               "harmeme": "HARM", "mute": "MUTE"}
EST_KB_PER_IMAGE = 70          # 240x240 PNG, measured on HarMeme + MUTE
EST_S_PER_IMAGE_CPU = {"bn": 30, "en": 12}   # both OCR passes, laptop CPU


def _safe_name(folder: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", folder).strip("_") or "Dataset"


def _code(folder: str) -> str:
    k = folder.casefold()
    if k in KNOWN_CODES:
        return KNOWN_CODES[k]
    return (re.sub(r"[^A-Z0-9]", "", folder.upper()) or "DS")[:8]


def _split_of(name: str) -> str:
    n = name.casefold()
    for key, val in (("train", "train"), ("valid", "val"), ("val", "val"), ("dev", "val"), ("test", "test")):
        if key in n:
            return val
    return ""


def _q(s) -> str:
    """YAML-quote a string."""
    return '"' + str(s).replace("\\", "/").replace('"', '\\"') + '"'


def scan_images(root: Path, size: int):
    imgs, by_dir = [], Counter()
    for p in sorted(root.rglob("*"), key=lambda x: natural_key(x.as_posix())):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            imgs.append(p)
            top = p.relative_to(root).parts
            by_dir[top[0] if len(top) > 1 else "."] += 1
    fmt, mode, mism, small, bad, anim = Counter(), Counter(), 0, 0, [], 0
    ext_fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP", ".gif": "GIF",
               ".bmp": "BMP", ".tif": "TIFF", ".tiff": "TIFF"}
    for p in imgs:
        try:
            with Image.open(p) as im:
                fmt[im.format] += 1
                mode[im.mode] += 1
                if ext_fmt.get(p.suffix.lower()) != im.format:
                    mism += 1
                if max(im.size) < size:
                    small += 1
                if getattr(im, "n_frames", 1) > 1:
                    anim += 1
        except Exception as e:  # noqa: BLE001
            bad.append(f"{p.relative_to(root).as_posix()} ({type(e).__name__})")
    names = Counter(p.name.casefold() for p in imgs)
    dup_names = [n for n, c in names.items() if c > 1]
    return {"images": imgs, "by_dir": by_dir, "formats": fmt, "modes": mode, "ext_mismatch": mism,
            "small": small, "unreadable": bad, "animated": anim, "dup_names": dup_names}


def analyse_annotation(path: Path, img_names: set[str], img_stems: set[str]):
    fmt = ANN_EXTS[path.suffix.lower()]
    rows = list(_read_rows(path, fmt, None))
    cols = list(rows[0].keys()) if rows else []
    info = {"path": path, "format": fmt, "rows": len(rows), "columns": cols, "split": _split_of(path.name)}
    if not rows:
        return info
    vals = {c: [r.get(c) for r in rows] for c in cols}

    def match_rate(c):
        hits = 0
        for v in vals[c]:
            if v in (None, ""):
                continue
            b = Path(str(v).replace("\\", "/")).name.casefold()
            hits += b in img_names or b in img_stems
        return hits / len(rows)

    rates = {c: match_rate(c) for c in cols}
    image_col = max(cols, key=lambda c: rates[c]) if cols else None
    info["image_col"], info["image_match"] = image_col, rates.get(image_col, 0)

    def nonempty(c):
        return [str(v).strip() for v in vals[c] if v not in (None, "") and str(v).strip()]

    uniq = {c: Counter(nonempty(c)) for c in cols if c != image_col}
    binary_cols = [c for c, u in uniq.items() if u and set(u) <= {"0", "1", "0.0", "1.0", "True", "False"}]
    hint = re.compile(r"label|class|hate|harm|offen|misogyn|sentiment|category|target|type|toxic", re.I)
    cand = [c for c, u in uniq.items() if 2 <= len(u) <= 12 and c not in binary_cols]
    cand.sort(key=lambda c: (not hint.search(c), -sum(uniq[c].values())))
    info["label_col"] = cand[0] if cand else None
    info["target_col"] = next((c for c in cand[1:] if re.search(r"target|victim|type", c, re.I)), None)
    info["onehot_cols"] = binary_cols if len(binary_cols) >= 2 and not cand else []
    info["label_values"] = uniq.get(info["label_col"], Counter()) if info["label_col"] else Counter(
        {c: int(sum(1 for v in vals[c] if str(v).strip() in ("1", "1.0", "True"))) for c in info["onehot_cols"]})
    texty = [c for c in cols if c != image_col and c not in binary_cols and c not in cand]
    avg = {c: sum(len(s) for s in nonempty(c)) / max(1, len(nonempty(c))) for c in texty}
    texty.sort(key=lambda c: (not re.search(r"text|caption|ocr|transcri|content", c, re.I), -avg[c]))
    info["text_col"] = texty[0] if texty and avg.get(texty[0], 0) >= 8 else None
    sample = " ".join(nonempty(info["text_col"])[:200]) if info["text_col"] else ""
    info["has_bengali"] = bool(BN_RE.search(sample))
    info["all_columns_preview"] = {c: list(uniq[c].most_common(4)) if c in uniq else "(image names)" for c in cols}
    return info


def suggest_entry(folder: Path, root: Path, scan: dict, anns: list[dict]) -> str:
    name, code = _safe_name(folder.name), _code(folder.name)
    dirs = sorted(d for d in scan["by_dir"] if d != ".")
    bengali = any(a.get("has_bengali") for a in anns) or re.search(r"bn|bangla|beng", folder.name, re.I)
    langs = "[bn, en]" if bengali else "[en]"
    L = [f"  - name: {name}",
         f"    code: {code}",
         f"    full_name: {_q(folder.name)}            # CHECK: full dataset name",
         f"    path: {_q(folder.relative_to(root).as_posix())}"]
    if dirs and "." not in scan["by_dir"]:
        L.append(f"    image_dirs: [{', '.join(_q(d) for d in dirs)}]")
    L.append(f"    ocr_languages: {langs}" + ("" if bengali else "            # CHECK: use [bn, en] if memes contain Bengali"))
    usable = [a for a in anns if a.get("image_col") and a.get("image_match", 0) >= 0.3 and (a.get("label_col") or a.get("onehot_cols"))]
    if not usable:
        L += ["    annotations: []            # CHECK: no label file matched the image names - add it by hand",
              "    annotation_fields: {image: null, label: null, target: null, text: null}",
              "    label_map: {}            # CHECK"]
    else:
        L.append("    annotations:")
        first = usable[0]
        for a in usable:
            rel = a["path"].relative_to(folder).as_posix()
            extra = ""
            if a["image_col"] != first["image_col"] or a.get("label_col") != first.get("label_col") or a.get("text_col") != first.get("text_col"):
                extra = (f", fields: {{image: {_q(a['image_col'])}, label: {_q(a['label_col']) if a.get('label_col') else a['onehot_cols']}, "
                         f"text: {_q(a['text_col']) if a.get('text_col') else 'null'}}}")
            L.append(f"      - {{path: {_q(rel)}, format: {a['format']}, split: {a['split'] or 'all'}{extra}}}"
                     + ("            # CHECK split" if not a["split"] else ""))
        label_spec = _q(first["label_col"]) if first.get("label_col") else "[" + ", ".join(_q(c) for c in first["onehot_cols"]) + "]"
        L += ["    annotation_fields:",
              f"      image: {_q(first['image_col'])}",
              f"      label: {label_spec}",
              f"      target: {_q(first['target_col']) if first.get('target_col') else 'null'}",
              f"      text: {_q(first['text_col']) if first.get('text_col') else 'null'}",
              "    label_map:            # CHECK every line: binary 1 = offensive, 0 = not offensive"]
        values = Counter()
        for a in usable:
            values.update(a["label_values"])
        for v, n in values.most_common():
            t = re.sub(r"\s+", " ", str(v)).strip().casefold()
            b = 0 if NEG_RE.search(t) else 1
            L.append(f"      {_q(v)}: {{type: {_q(t)}, binary: {b}}}            # {n} memes")
    L.append(f"    citation: {_q('CHECK: authors, year, title, venue')}")
    return "\n".join(L)


def main(config_path=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    cfg = load_config(config_path)
    root: Path = cfg["_datasets_root"]
    size = cfg["processing"]["size"]
    out = []

    def say(s=""):
        print(s)
        out.append(s)

    if not root.exists():
        sys.exit(f"Datasets folder not found: {root}\nCreate it and put each extracted dataset in its own sub-folder.")
    folders = [p for p in sorted(root.iterdir(), key=lambda p: natural_key(p.name)) if p.is_dir()]
    if not folders:
        sys.exit(f"No dataset folders inside {root}. Put each extracted dataset in its own sub-folder.")

    try:
        import torch
        gpu = torch.cuda.is_available()
        say(f"PyTorch {torch.__version__} | NVIDIA GPU usable: {'YES - ' + torch.cuda.get_device_name(0) if gpu else 'no (CPU will be used)'}")
    except Exception as e:  # noqa: BLE001
        gpu = False
        say(f"PyTorch not importable ({e!r}) - install requirements first.")

    suggestions, total_imgs, total_s = [], 0, 0
    for folder in folders:
        say("")
        say("=" * 78)
        say(f"DATASET FOLDER: {folder.name}")
        say("=" * 78)
        scan = scan_images(folder, size)
        imgs = scan["images"]
        total_imgs += len(imgs)
        say(f"images: {len(imgs)}   by sub-folder: {dict(scan['by_dir'])}")
        say(f"real formats: {dict(scan['formats'])}   colour modes: {dict(scan['modes'])}")
        say(f"extension does not match real format: {scan['ext_mismatch']}   smaller than {size}px: {scan['small']}   "
            f"animated: {scan['animated']}   unreadable: {len(scan['unreadable'])}")
        if scan["unreadable"]:
            say("  unreadable e.g.: " + "; ".join(scan["unreadable"][:5]))
        if scan["dup_names"]:
            say(f"  WARNING: {len(scan['dup_names'])} file names appear in more than one sub-folder (labels are matched by "
                f"file name, so check these): {scan['dup_names'][:5]}")
        names = {p.name.casefold() for p in imgs}
        stems = {p.stem.casefold() for p in imgs}
        anns = []
        for p in sorted(folder.rglob("*"), key=lambda x: natural_key(x.as_posix())):
            if p.is_file() and p.suffix.lower() in ANN_EXTS:
                try:
                    a = analyse_annotation(p, names, stems)
                except Exception as e:  # noqa: BLE001
                    say(f"\nannotation file {p.relative_to(folder)}: could not read ({e!r})")
                    continue
                anns.append(a)
                say(f"\nannotation file: {p.relative_to(folder).as_posix()}  ({a['rows']} rows, split guess: {a['split'] or '?'})")
                say(f"  columns: {a['columns']}")
                if a["rows"]:
                    say(f"  image column guess: {a.get('image_col')!r}  ({a.get('image_match', 0):.0%} of rows match an image file)")
                    say(f"  label column guess: {a.get('label_col')!r}" + (f"   one-hot label columns: {a['onehot_cols']}" if a.get("onehot_cols") else ""))
                    say(f"  label values: {dict(a['label_values'])}")
                    say(f"  target column guess: {a.get('target_col')!r}   text column guess: {a.get('text_col')!r}   Bengali text: {a.get('has_bengali')}")
                    for c, v in a["all_columns_preview"].items():
                        say(f"    - {c}: {v}")
        for p in folder.rglob("*.xls"):
            say(f"\nNOTE: {p.relative_to(folder)} is old .xls - open it in Excel and Save As .xlsx so it can be read.")
        if not anns:
            say("\nNo annotation file (.xlsx/.csv/.tsv/.json/.jsonl) found - labels will be blank unless you add one.")
        entry = suggest_entry(folder, root, scan, anns)
        suggestions.append(entry)
        lang = "bn" if "[bn, en]" in entry else "en"
        secs = len(imgs) * EST_S_PER_IMAGE_CPU[lang]
        total_s += secs
        say(f"\nestimated output size: ~{len(imgs) * EST_KB_PER_IMAGE / 1024:.0f} MB   "
            f"estimated time: ~{secs / 3600:.1f} h on a laptop CPU" + (" (much less on your GPU)" if gpu else ""))
        say("\nSuggested config.yaml entry:")
        say(entry)

    say("")
    say("=" * 78)
    say(f"TOTAL: {total_imgs} images, ~{total_imgs * EST_KB_PER_IMAGE / 1024:.0f} MB output, "
        f"~{total_s / 3600:.1f} h on CPU" + (" (GPU detected: expect several times faster)" if gpu else ""))

    cfg_path: Path = cfg["_config_path"]
    text = cfg_path.read_text(encoding="utf-8")
    block = "datasets:\n" + "\n\n".join(suggestions) + "\n"
    out_dir: Path = cfg["_output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if re.search(r"^datasets:\s*\[\]", text, re.M):
        cfg_path.write_text(re.sub(r"^datasets:\s*\[\].*$", block.rstrip("\n").replace("\\", "\\\\"), text, count=1, flags=re.M),
                            encoding="utf-8")
        say(f"The suggested entries were written into {cfg_path.name}. Open it and check every line marked  # CHECK.")
    else:
        (out_dir / "config_suggested.yaml").write_text(block, encoding="utf-8")
        say(f"{cfg_path.name} already has datasets, so suggestions were saved to {out_dir / 'config_suggested.yaml'} instead.")
    (out_dir / "inspect_report.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    say(f"Full report: {out_dir / 'inspect_report.txt'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    main(ap.parse_args().config)

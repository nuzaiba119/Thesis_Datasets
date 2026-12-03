"""QA: contact sheets, sharpen before/after comparison, final verification checks."""
from __future__ import annotations

import random
import re
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image, ImageDraw, ImageFont

from common import similarity
from imaging import border_color, load_clean, transform
from outputs import COLUMNS, build_urls


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _ascii(s) -> str:
    return "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(s))


def contact_sheet(ds_name: str, records: list[dict], images_dir: Path, out_path: Path, seed: int, grid: int = 5) -> int:
    recs = [r for r in records if r["Dataset"] == ds_name]
    if not recs:
        return 0
    rng = random.Random(f"{seed}-{ds_name}")
    pick = rng.sample(recs, min(grid * grid, len(recs)))
    pick.sort(key=lambda r: r["File_Name"])
    cell, cap, gap, head = 240, 40, 6, 44
    cols = grid
    rows = (len(pick) + cols - 1) // cols
    W = cols * cell + (cols + 1) * gap
    H = head + rows * (cell + cap) + (rows + 1) * gap
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    f_title, f1, f2 = _font(20), _font(15), _font(13)
    d.text((gap, 10), f"{ds_name} - {len(pick)} random processed images (of {len(recs)})   flags: U=upscaled  L=low readability  D=duplicate",
           fill=(0, 0, 0), font=f_title)
    for i, r in enumerate(pick):
        x = gap + (i % cols) * (cell + gap)
        y = head + gap + (i // cols) * (cell + cap + gap)
        try:
            with Image.open(images_dir / r["Dataset"] / r["File_Name"]) as im:
                sheet.paste(im.convert("RGB"), (x, y))
        except OSError:
            d.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(255, 0, 0), width=3)
        d.rectangle([x - 1, y - 1, x + cell, y + cell], outline=(180, 180, 180))
        flags = "".join(k for k, c in (("U", "Upscaled"), ("L", "Low_Readability"), ("D", "Duplicate_Of")) if r.get(c))
        d.text((x + 2, y + cell + 3), r["File_Name"], fill=(0, 0, 0), font=f1)
        t = r.get("Type") or "unlabelled"
        d.text((x + 2, y + cell + 21), _ascii(f"{t}  {('[' + flags + ']') if flags else ''}"), fill=(90, 90, 90), font=f2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)
    return len(pick)


def sharpen_comparison(cfg: dict, records: list[dict], engine, out_path: Path, per_dataset: int = 2) -> list[dict]:
    """Same images resized without and with --sharpen, shown at 2x (nearest) so the
    difference is visible, plus the Readability each version gets."""
    p = cfg["processing"]
    size, sh = p["size"], p["sharpen"]
    chosen = []
    for ds in cfg["datasets"]:
        recs = [r for r in records if r["Dataset"] == ds["name"] and r.get("OCR_Text")]
        if not recs:
            continue
        recs.sort(key=lambda r: (-len(r["OCR_Text"]), r["File_Name"]))
        pick = [recs[0]]
        up = [r for r in recs if r.get("Upscaled") and r is not recs[0]]
        pick.append(up[0] if up else (recs[1] if len(recs) > 1 else None))
        chosen += [(ds, r) for r in pick[:per_dataset] if r]
    if not chosen:
        return []
    zoom, lab = 2, 46
    tile = size * zoom
    W = 2 * tile + 3 * 10
    H = 40 + len(chosen) * (tile + lab + 10)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    f, fs = _font(18), _font(14)
    d.text((10, 10), f"Left: default   |   Right: --sharpen (UnsharpMask r={sh['radius']}, {sh['percent']}%, t={sh['threshold']})   [shown at {zoom}x]",
           fill=(0, 0, 0), font=f)
    results = []
    for k, (ds, r) in enumerate(chosen):
        src = ds["_root"] / r["Original_File_Name"]
        rgb, _ = load_clean(src)
        pad = border_color(rgb, p["pad_border_px"], p["pad_fallback_rgb"])
        a, _ = transform(rgb, size, "pad", pad, None)
        b, _ = transform(rgb, size, "pad", pad, sh)
        ra = similarity(engine.read(a, ds["ocr_languages"])["text"], r["OCR_Text"])
        rb = similarity(engine.read(b, ds["ocr_languages"])["text"], r["OCR_Text"])
        y = 40 + k * (tile + lab + 10)
        sheet.paste(a.resize((tile, tile), Image.NEAREST), (10, y))
        sheet.paste(b.resize((tile, tile), Image.NEAREST), (20 + tile, y))
        d.text((10, y + tile + 4), f"{r['File_Name']}  (original {r['Original_Width']}x{r['Original_Height']}{', upscaled' if r.get('Upscaled') else ''})", fill=(0, 0, 0), font=fs)
        d.text((10, y + tile + 22), f"Readability: {ra}", fill=(60, 60, 60), font=fs)
        d.text((20 + tile, y + tile + 22), f"Readability: {rb}", fill=(60, 60, 60), font=fs)
        results.append({"File_Name": r["File_Name"], "readability_default": ra, "readability_sharpen": rb})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)
    return results


URL_RE = re.compile(r"^https://(github\.com/[^/\s]+/[^/\s]+/blob|raw\.githubusercontent\.com/[^/\s]+/[^/\s]+)/[^\s]+/images/[^/\s]+/[A-Z0-9]+_\d{5}\.(png|jpg)$")


def _url_ok(u: str) -> bool:
    if not isinstance(u, str) or not URL_RE.match(u):
        return False
    p = urlparse(u)
    return p.scheme == "https" and bool(p.netloc) and " " not in u


def run_checks(cfg: dict, records: list[dict], run_info: dict, out_dir: Path) -> list[str]:
    """Returns lines of the check report; lines starting with 'FAIL' are problems."""
    import openpyxl

    size = cfg["processing"]["size"]
    fmt = "PNG" if cfg["processing"]["image_format"] == "png" else "JPEG"
    images_dir = out_dir / "images"
    lines = []

    # ---- counts
    lines.append("COUNTS (input = output images = Excel rows, minus logged failures)")
    for ds in cfg["datasets"]:
        name = ds["name"]
        info = run_info.get("datasets", {}).get(name)
        recs = [r for r in records if r["Dataset"] == name]
        if info is None:
            lines.append(f"  {name}: not processed")
            continue
        exp = info["inputs"] - info["failed"]
        on_disk = {p.name for p in (images_dir / name).glob(f"{ds['code']}_*")} if (images_dir / name).exists() else set()
        rec_names = {r["File_Name"] for r in recs}
        status = "OK  " if exp == len(recs) and rec_names <= on_disk else "FAIL"
        lines.append(f"{status} {name}: inputs={info['inputs']} failed={info['failed']} expected={exp} rows={len(recs)} "
                     f"files_for_rows={len(rec_names & on_disk)} files_in_folder={len(on_disk)}"
                     + (f" (limit={info['limit']})" if info.get("limit") else ""))
        extra = on_disk - rec_names
        if extra and not info.get("limit"):
            lines.append(f"WARN {name}: {len(extra)} file(s) in images/{name}/ not in the sheet, e.g. {sorted(extra)[:3]}")

    # ---- images
    bad = []
    for r in records:
        p = images_dir / r["Dataset"] / r["File_Name"]
        try:
            with Image.open(p) as im:
                if im.size != (size, size) or im.mode != "RGB" or im.format != fmt:
                    bad.append(f"{r['File_Name']}: {im.size} {im.mode} {im.format}")
        except OSError as e:
            bad.append(f"{r['File_Name']}: {e!r}")
    lines.append(f"{'OK  ' if not bad else 'FAIL'} every image is {size}x{size}, RGB, {fmt}: {len(records) - len(bad)}/{len(records)}")
    lines += [f"     {b}" for b in bad[:20]]

    # ---- Excel read-back: rows, files, hyperlinks
    xl = out_dir / "memes_master.xlsx"
    wb = openpyxl.load_workbook(xl)
    ws = wb["Memes"]
    header = [c.value for c in ws[1]]
    lines.append(f"{'OK  ' if header == COLUMNS else 'FAIL'} Excel header order (first five: {header[:5]})")
    ci = {h: i for i, h in enumerate(header)}
    missing, badlink, n = [], [], 0
    for row in ws.iter_rows(min_row=2):
        n += 1
        fn = row[ci["File_Name"]].value
        dsn = row[ci["Dataset"]].value
        if not (images_dir / str(dsn) / str(fn)).exists():
            missing.append(fn)
        gh_exp, raw_exp = build_urls(cfg, dsn, fn)
        link = row[ci["File_Name"]].hyperlink.target if row[ci["File_Name"]].hyperlink else None
        gh, raw = row[ci["GitHub_URL"]].value, row[ci["Raw_URL"]].value
        if not (link == gh == gh_exp and raw == raw_exp and _url_ok(gh) and _url_ok(raw)):
            badlink.append(fn)
    lines.append(f"{'OK  ' if n == len(records) else 'FAIL'} Excel rows = {n} (records {len(records)})")
    lines.append(f"{'OK  ' if not missing else 'FAIL'} every Excel row's image exists ({n - len(missing)}/{n})" + (f" missing e.g. {missing[:5]}" if missing else ""))
    lines.append(f"{'OK  ' if not badlink else 'FAIL'} every hyperlink well-formed and matching config ({n - len(badlink)}/{n})" + (f" bad e.g. {badlink[:5]}" if badlink else ""))
    sv = {m.group(0) for dv in ws.data_validations.dataValidation if (m := re.match(r"[A-Z]+", str(dv.sqref)))}
    lines.append(f"{'OK  ' if {'C', 'F'} <= sv or n == 0 else 'FAIL'} dropdowns on Sentiment (C) and Content_Category (F)")
    lines.append(f"{'OK  ' if 'README' in wb.sheetnames else 'FAIL'} README sheet present")

    # ---- CSV
    import csv
    with open(out_dir / "memes_master.csv", encoding="utf-8-sig", newline="") as f:
        crow = list(csv.reader(f))
    lines.append(f"{'OK  ' if crow and crow[0] == COLUMNS and len(crow) - 1 == len(records) else 'FAIL'} CSV (UTF-8 BOM) rows = {len(crow) - 1}")
    return lines

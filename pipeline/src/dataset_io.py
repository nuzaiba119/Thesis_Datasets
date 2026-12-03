"""Dataset discovery: enumerate images (deterministic numbering) and read label files."""
from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from common import natural_key, norm_label, output_ext

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}


@dataclass
class Item:
    dataset: str
    code: str
    number: int
    new_name: str
    src: Path
    rel: str  # path relative to the dataset folder, forward slashes


def enumerate_images(ds: dict, cfg: dict, log) -> list[Item]:
    """All images of a dataset, numbered 1..N in natural sort order of the original
    file name (tie-break: relative path). Numbering always covers the FULL dataset,
    so names are identical whether or not --limit is used."""
    root: Path = ds["_root"]
    dirs = [root / d for d in (ds.get("image_dirs") or ["."])]
    seen, files = set(), []
    for d in dirs:
        if not d.is_dir():
            log.error(f"[{ds['code']}] image folder not found: {d}")
            continue
        for dp, dns, fns in os.walk(d):
            dns.sort()
            for fn in sorted(fns):
                p = Path(dp) / fn
                rel = p.relative_to(root).as_posix()
                if p.suffix.lower() not in IMAGE_EXTS:
                    log.warning(f"[{ds['code']}] SKIPPED non-image file: {rel}")
                    continue
                if rel in seen:
                    continue
                seen.add(rel)
                files.append((p, rel))
    files.sort(key=lambda t: (natural_key(t[0].name), natural_key(t[1])))
    if len(files) > 99999:
        raise ValueError(f"{ds['name']}: more than 99,999 images; widen the number format")
    ext = output_ext(cfg)
    return [
        Item(ds["name"], ds["code"], i, f"{ds['code']}_{i:05d}{ext}", p, rel)
        for i, (p, rel) in enumerate(files, start=1)
    ]


# --------------------------------------------------------------------------- labels
def _get_field(rec: dict, spec):
    """spec: "col", "col[idx]" (element of a list field), or a list of column names
    for one-hot files (returns the name of the first column whose value is 1/true)."""
    if not spec:
        return None
    if isinstance(spec, (list, tuple)):
        for col in spec:
            v = rec.get(col)
            if str(v).strip().lower() in ("1", "1.0", "true", "yes"):
                return col
        return None
    m = re.fullmatch(r"(.+?)\[(-?\d+)\]", spec)
    if m:
        v = rec.get(m.group(1))
        idx = int(m.group(2))
        if isinstance(v, (list, tuple)):
            return v[idx] if -len(v) <= idx < len(v) else None
        return v if idx == 0 else None
    return rec.get(spec)


def _read_rows(path: Path, fmt: str, sheet: str | None):
    fmt = fmt.lower()
    if fmt == "xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb[sheet] if sheet else wb.worksheets[0]
        rows = ws.iter_rows(values_only=True)
        header = [str(h).strip() if h is not None else "" for h in next(rows)]
        for r in rows:
            if r is None or all(v is None for v in r):
                continue
            yield dict(zip(header, r))
        wb.close()
    elif fmt in ("csv", "tsv"):
        with open(path, encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f, delimiter="\t" if fmt == "tsv" else ",")
    elif fmt == "jsonl":
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    elif fmt == "json":
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, dict):  # {"data": [...]} or {"id": {...}}
            lists = [v for v in data.values() if isinstance(v, list)]
            data = lists[0] if lists else list(data.values())
        yield from data
    else:
        raise ValueError(f"unsupported annotation format: {fmt}")


def load_annotations(ds: dict, log) -> dict[str, dict]:
    """Returns {image basename (case-folded): {label_raw, target_raw, text, split, source}}."""
    out: dict[str, dict] = {}
    if not ds["annotations"]:
        log.warning(f"[{ds['code']}] no annotation files configured - Type/Binary_Label/Target/Original_Text will be blank")
        return out
    fields = ds["annotation_fields"]
    for ann in ds["annotations"]:
        path = (ds["_root"] / ann["path"]).resolve()
        if not path.exists():
            log.error(f"[{ds['code']}] annotation file not found: {path}")
            continue
        f = {**fields, **(ann.get("fields") or {})}
        fmt = ann.get("format") or path.suffix.lstrip(".")
        n = 0
        try:
            for rec in _read_rows(path, fmt, ann.get("sheet")):
                img = _get_field(rec, f.get("image"))
                if img in (None, ""):
                    continue
                key = Path(str(img).replace("\\", "/")).name.casefold()
                if key in out:
                    log.warning(f"[{ds['code']}] image listed twice in annotations ({out[key]['source']} and {path.name}): {img}; keeping the first")
                    continue
                label = _get_field(rec, f.get("label"))
                target = _get_field(rec, f.get("target"))
                text = _get_field(rec, f.get("text"))
                out[key] = {
                    "label_raw": None if label is None else str(label),
                    "target_raw": None if target in (None, "") else str(target),
                    "text": None if text is None else str(text).strip(),
                    "split": ann.get("split", ""),
                    "source": path.name,
                }
                n += 1
        except Exception as e:  # noqa: BLE001
            log.error(f"[{ds['code']}] failed to read annotations {path}: {e!r}")
        log.info(f"[{ds['code']}] read {n} annotation rows from {path.name}")
    return out


def map_label(ds: dict, label_raw: str | None, log, file_rel: str):
    """-> (Type, Binary_Label)."""
    if label_raw in (None, ""):
        return "", None
    m = ds["_label_map"].get(norm_label(label_raw))
    if m is None:
        log.warning(f"[{ds['code']}] label '{label_raw}' not in label_map (file {file_rel}); Binary_Label left blank")
        return norm_label(label_raw), None
    return m["type"], m.get("binary")

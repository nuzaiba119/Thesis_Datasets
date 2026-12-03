"""Shared helpers: config, logging, JSONL caches, natural sort, text similarity."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from pathlib import Path

import yaml
from rapidfuzz.distance import Levenshtein

SRC_DIR = Path(__file__).resolve().parent
CODE_RE = re.compile(r"^[A-Z0-9]+$")
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


# --------------------------------------------------------------------------- config
def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else SRC_DIR / "config.yaml"
    path = path.resolve()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = path.parent
    cfg["_config_path"] = path
    cfg["_datasets_root"] = (base / cfg["paths"]["datasets_root"]).resolve()
    cfg["_output_dir"] = (base / cfg["paths"]["output_dir"]).resolve()

    seen_codes, seen_names = set(), set()
    for ds in cfg["datasets"]:
        for key in ("name", "code", "path", "ocr_languages", "label_map"):
            if key not in ds:
                raise ValueError(f"dataset entry {ds.get('name', '?')} is missing '{key}'")
        if not CODE_RE.match(ds["code"]):
            raise ValueError(f"code '{ds['code']}' must be upper-case letters/digits")
        if not NAME_RE.match(ds["name"]):
            raise ValueError(f"name '{ds['name']}' must be URL-safe (letters, digits, . _ -)")
        if ds["code"] in seen_codes or ds["name"] in seen_names:
            raise ValueError(f"duplicate dataset code/name: {ds['code']} / {ds['name']}")
        seen_codes.add(ds["code"])
        seen_names.add(ds["name"])
        ds["_root"] = (cfg["_datasets_root"] / ds["path"]).resolve()
        ds.setdefault("annotations", [])
        ds.setdefault("annotation_fields", {})
        ds.setdefault("full_name", ds["name"])
        ds.setdefault("citation", "")
        ds["_label_map"] = {norm_label(k): v for k, v in (ds["label_map"] or {}).items()}

    mode = cfg["processing"]["mode"]
    if mode not in ("pad", "stretch", "crop"):
        raise ValueError(f"processing.mode must be pad|stretch|crop, got {mode}")
    return cfg


def output_ext(cfg: dict) -> str:
    return ".png" if cfg["processing"]["image_format"].lower() == "png" else ".jpg"


def output_format_label(cfg: dict) -> str:
    return "PNG" if output_ext(cfg) == ".png" else "JPEG"


# --------------------------------------------------------------------------- logging
def setup_logging(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("memes")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.addHandler(fh)
    log.propagate = False
    return log


# --------------------------------------------------------------------------- cache
class JsonlCache:
    """Append-only JSONL key/value cache. Last record for a key wins.

    Survives interrupted runs: a half-written last line is ignored, and a
    newline is added before appending so the next record starts cleanly.
    """

    def __init__(self, path: Path, key_field: str = "key"):
        self.path = Path(path)
        self.key_field = key_field
        self.data: dict[str, dict] = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_newline = False
        if self.path.exists():
            raw = self.path.read_bytes()
            needs_newline = bool(raw) and not raw.endswith(b"\n")
            for line in raw.decode("utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if self.key_field in rec:
                    self.data[rec[self.key_field]] = rec
        self._fh = open(self.path, "a", encoding="utf-8", newline="\n")
        if needs_newline:
            self._fh.write("\n")

    def get(self, key: str) -> dict | None:
        return self.data.get(key)

    def put(self, rec: dict) -> None:
        self.data[rec[self.key_field]] = rec
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


# --------------------------------------------------------------------------- misc
def natural_key(s: str) -> list:
    """'memes_2' < 'memes_10'. Deterministic, case-insensitive."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s.casefold())]


def sha1_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def norm_label(v) -> str:
    return re.sub(r"\s+", " ", str(v)).strip().casefold()


def normalize_text(s: str | None) -> str:
    """NFC, case-fold, punctuation/symbols -> space, collapse whitespace.
    Combining marks (Bangla vowel signs etc.) are kept."""
    if not s:
        return ""
    s = unicodedata.normalize("NFC", str(s)).casefold()
    s = "".join(" " if unicodedata.category(c)[0] in ("P", "S") else c for c in s)
    return re.sub(r"\s+", " ", s).strip()


def similarity(a: str | None, b: str | None) -> float | None:
    """rapidfuzz normalised Levenshtein similarity in [0, 1] on normalised text.
    None when both sides are empty (nothing to compare)."""
    na, nb = normalize_text(a), normalize_text(b)
    if not na and not nb:
        return None
    return round(Levenshtein.normalized_similarity(na, nb), 4)

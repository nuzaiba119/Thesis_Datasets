"""Shared start-up checks for the run_*.py scripts (friendly errors instead of tracebacks)."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config.yaml"
TEAM_DATASETS = {"HARM": "HarMeme", "MUTE": "MUTE"}   # already processed by the team

PACKAGES = [("yaml", "PyYAML"), ("PIL", "Pillow"), ("numpy", "numpy"), ("pandas", "pandas"),
            ("openpyxl", "openpyxl"), ("tqdm", "tqdm"), ("imagehash", "ImageHash"),
            ("rapidfuzz", "RapidFuzz"), ("torch", "torch"), ("easyocr", "easyocr")]


def _stop(msg: str):
    print("\n" + "!" * 78 + "\n" + msg.strip() + "\n" + "!" * 78)
    sys.exit(1)


def check_environment():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    if sys.version_info < (3, 10):
        _stop(f"Python {sys.version.split()[0]} is too old. Use Python 3.12 - 3.14 as the project interpreter.")
    missing = []
    for mod, pkg in PACKAGES:
        try:
            importlib.import_module(mod)
        except Exception:  # noqa: BLE001
            missing.append(pkg)
    if missing:
        _stop("Missing packages: " + ", ".join(missing) + """

Install them once. In PyCharm open the Terminal tab (bottom) and run:
    pip install -r requirements.txt
then run this script again.""")
    sys.path.insert(0, str(ROOT / "src"))


def check_datasets(cfg):
    if not cfg["datasets"]:
        _stop("config.yaml has no datasets yet. Run run_1_inspect.py first.")
    for ds in cfg["datasets"]:
        if ds["code"] in TEAM_DATASETS or ds["name"] in TEAM_DATASETS.values():
            _stop(f"Dataset {ds['name']} / code {ds['code']} is already processed by the team. "
                  "Use different names and codes (e.g. BHM, BANMIME, BNHIB).")
    text = CONFIG.read_text(encoding="utf-8")
    left = [ln.strip() for ln in text.splitlines() if "CHECK" in ln and not ln.lstrip().startswith("#")]
    if left:
        print("Reminder: config.yaml still has lines marked CHECK. Make sure you reviewed them:")
        for ln in left[:12]:
            print("   ", ln)
        print()


def run_pipeline(extra_args: list[str]):
    check_environment()
    from common import load_config
    cfg = load_config(CONFIG)
    check_datasets(cfg)
    import pipeline
    sys.argv = ["pipeline.py", "--config", str(CONFIG), *extra_args]
    pipeline.main()

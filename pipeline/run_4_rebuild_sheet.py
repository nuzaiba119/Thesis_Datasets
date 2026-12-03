"""STEP 4 (optional) - Rebuild the Excel/CSV/README from the finished run in a few minutes.

Use after changing only label_map, full_name or citation in config.yaml.
(Changing annotation files or fields needs run_3_full.py again; it is fast because
images and OCR are cached.)
"""
from src.kit_runner import run_pipeline

if __name__ == "__main__":
    run_pipeline(["--only", "excel"])

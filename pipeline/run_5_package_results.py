"""STEP 5 - Pack the results into one zip to send back for merging into HAMLET.

Creates HAMLET_results_<codes>_<date>.zip next to this file, containing the
processed images, the master sheet, QA files, the error log, the run records
(needed for merging) and config.yaml. Raw datasets are NOT included.
Share the zip privately (e.g. Google Drive shared only with the team).
"""
import json
import sys
import zipfile
from datetime import date

from src.kit_runner import CONFIG, ROOT, check_environment

if __name__ == "__main__":
    check_environment()
    from common import load_config
    cfg = load_config(CONFIG)
    out = cfg["_output_dir"]
    rec = out / "cache" / "records.json"
    if not rec.exists() or not (out / "memes_master.xlsx").exists():
        sys.exit("No finished run found in output/. Run run_3_full.py first.")
    store = json.loads(rec.read_text(encoding="utf-8"))
    limited = [n for n, i in store["run"]["datasets"].items() if i.get("limit")]
    if limited:
        sys.exit(f"The last run was only a test (--limit) for: {limited}. Run run_3_full.py first.")
    codes = "_".join(ds["code"] for ds in cfg["datasets"])
    zpath = ROOT / f"HAMLET_results_{codes}_{date.today():%Y%m%d}.zip"
    files = [CONFIG, rec, out / "memes_master.xlsx", out / "memes_master.csv", out / "README.md",
             out / "logs" / "errors.log", out / "inspect_report.txt"]
    files += sorted((out / "qa").glob("*"))
    for ds in cfg["datasets"]:
        files += sorted((out / "images" / ds["name"]).glob("*"))
    n = 0
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.is_file():
                arc = "config.yaml" if f == CONFIG else f.relative_to(out).as_posix()
                # PNGs are already compressed: store them as-is (much faster)
                z.write(f, arc, compress_type=zipfile.ZIP_STORED if f.suffix.lower() == ".png" else zipfile.ZIP_DEFLATED)
                n += 1
    print(f"Packed {n} files into {zpath} ({zpath.stat().st_size / 2**20:.0f} MB).")
    print("Send this zip privately to the team. Do not upload it anywhere public.")

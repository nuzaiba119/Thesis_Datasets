"""STEP 2 - Test run on 20 memes per dataset (about 10-30 minutes on a CPU).

Check afterwards:
  output/qa/contact_sheet_<Dataset>.png   -> images look right (upright, colours, padding)?
  output/memes_master.xlsx                -> labels and text look right?
  output/qa/summary.txt                   -> every line starts with OK?
"""
from src.kit_runner import run_pipeline

if __name__ == "__main__":
    run_pipeline(["--limit", "20"])

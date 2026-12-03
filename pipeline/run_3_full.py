"""STEP 3 - Full run on all memes (hours to a day or more on a CPU; much faster on a GPU).

Safe to stop and restart at any time: finished memes are cached and skipped.
Keep the laptop plugged in and stop it from sleeping while this runs.
Problems are listed in output/logs/errors.log; the summary is output/qa/summary.txt.
"""
from src.kit_runner import run_pipeline

if __name__ == "__main__":
    run_pipeline([])

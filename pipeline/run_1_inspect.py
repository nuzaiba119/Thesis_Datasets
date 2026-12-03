"""STEP 1 - Inspect the datasets and fill config.yaml.

Looks at every folder in datasets/, reports what it finds (image counts, formats,
label files, label values) and writes suggested dataset entries into config.yaml.
Afterwards open config.yaml and check every line marked  # CHECK.
Report: output/inspect_report.txt
"""
from src.kit_runner import CONFIG, check_environment

if __name__ == "__main__":
    check_environment()
    import inspect_datasets
    inspect_datasets.main(CONFIG)

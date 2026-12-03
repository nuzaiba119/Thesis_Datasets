"""Excel / CSV / README.md / notebook / .gitignore writers.

Everything here depends only on records.json + config.yaml, so
`python src/pipeline.py --only excel` regenerates all links after editing the config.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import quote

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

COLUMNS = [
    # first five: fixed by the supervisor - do not reorder
    "File_Name", "Format", "Sentiment", "Dataset", "Type",
    "Content_Category", "Binary_Label", "Original_Label", "Target",
    "OCR_Text", "OCR_Confidence", "Original_Text", "OCR_Match",
    "Readability", "Low_Readability", "Upscaled", "Duplicate_Of",
    "Original_File_Name", "Original_Width", "Original_Height",
    "GitHub_URL", "Raw_URL",
    # transform parameters (Step 3) so the resize can be reversed
    "Scale", "Pad_Left", "Pad_Top",
    # analysis helpers
    "Split", "Dup_Group", "Text_Script", "PHash",
]

SENTIMENT_CHOICES = ["positive", "negative", "neutral"]
CATEGORY_CHOICES = ["religious", "political", "gender", "other"]


def column_docs(cfg: dict) -> dict[str, str]:
    p = cfg["processing"]
    n = p["size"]
    return {
        "File_Name": f"New file name <CODE>_<5-digit number>.png, numbered in natural sort order of the original file name. Clickable link to the image on GitHub.",
        "Format": "Image format of the processed file (PNG).",
        "Sentiment": "Blank - to be filled manually. Dropdown: " + ", ".join(SENTIMENT_CHOICES) + ".",
        "Dataset": "Source dataset short name (also the images/<Dataset>/ folder).",
        "Type": "The dataset's own label, normalised to lower-case words (see Label mappings).",
        "Content_Category": "Blank - for manual tagging. Dropdown: " + ", ".join(CATEGORY_CHOICES) + ".",
        "Binary_Label": "1 = offensive, 0 = not offensive, from the label mapping in config.yaml. Blank if the meme has no label.",
        "Original_Label": "Raw label value exactly as it appears in the dataset's annotation file.",
        "Target": "The dataset's own target field (HarMeme: individual / organization / community / society). Blank if none.",
        "OCR_Text": "EasyOCR text from the ORIGINAL full-resolution image (paragraph mode, reading order; paragraphs separated by new lines).",
        "OCR_Confidence": "Mean EasyOCR confidence over all detected text boxes (0-1). Blank if no text was found.",
        "Original_Text": "Meme text shipped with the dataset (MUTE: Captions; HarMeme: text). Blank if the dataset has none.",
        "OCR_Match": "rapidfuzz normalised Levenshtein similarity (0-1) between OCR_Text and Original_Text, after Unicode NFC, case-folding, removing punctuation/symbols and collapsing spaces. Blank if there is no Original_Text.",
        "Readability": f"Similarity (same measure) between OCR of the {n}x{n} image and OCR of the original image. Blank if no text was found in the original.",
        "Low_Readability": f"TRUE when Readability < {p['readability_threshold']}. Flag only; nothing is dropped.",
        "Upscaled": f"TRUE when the image had to be enlarged (longest side < {n} px in pad mode).",
        "Duplicate_Of": f"Earlier image(s) (across all datasets, in config order) whose perceptual hash (imagehash.phash) is within Hamming distance {p['phash_max_distance']}. Nearest first. Blank = no earlier duplicate. Duplicates are not removed.",
        "Original_File_Name": "Original file path, relative to the dataset folder.",
        "Original_Width": "Width of the original image in pixels (after EXIF orientation fix).",
        "Original_Height": "Height of the original image in pixels (after EXIF orientation fix).",
        "GitHub_URL": "Web link to the image on GitHub (same target as the File_Name link).",
        "Raw_URL": "Direct raw.githubusercontent.com link, for loading the image from code.",
        "Scale": "Resize factor applied to the original (pad: size/max(w,h); crop: size/min(w,h); blank for stretch).",
        "Pad_Left": "Pixels of padding on the left (pad mode). Negative = pixels cropped (crop mode). Original x = (x - Pad_Left) / Scale.",
        "Pad_Top": "Pixels of padding on top (pad mode). Negative = pixels cropped (crop mode). Original y = (y - Pad_Top) / Scale.",
        "Split": "The dataset's own split (train / val / test) from the annotation file the label came from. Blank if unlabelled.",
        "Dup_Group": "Duplicate cluster: the earliest File_Name of a group of near-duplicate memes (shared by every member, including that earliest one). Blank = no duplicates. Keep a whole group in the same train/test split.",
        "Text_Script": "Script of the meme text (Original_Text if present, else OCR_Text): bengali, english, mixed (both, neither >= 80% of letters) or none (fewer than 3 letters).",
        "PHash": "64-bit perceptual hash (hex) of the cleaned original image; used for duplicate detection across team members and datasets.",
    }


WIDTHS = {
    "File_Name": 16, "Format": 8, "Sentiment": 11, "Dataset": 10, "Type": 17,
    "Content_Category": 16, "Binary_Label": 12, "Original_Label": 17, "Target": 13,
    "OCR_Text": 50, "OCR_Confidence": 14, "Original_Text": 50, "OCR_Match": 11,
    "Readability": 11, "Low_Readability": 15, "Upscaled": 10, "Duplicate_Of": 18,
    "Original_File_Name": 34, "Original_Width": 14, "Original_Height": 15,
    "GitHub_URL": 40, "Raw_URL": 40, "Scale": 9, "Pad_Left": 9, "Pad_Top": 9,
    "Split": 8, "Dup_Group": 16, "Text_Script": 12, "PHash": 18,
}
WRAP_COLS = {"OCR_Text", "Original_Text"}


def github_parts(cfg: dict) -> tuple[str, str, str]:
    g = cfg["github"]
    return str(g["github_user"]).strip(), str(g["github_repo"]).strip(), str(g["branch"]).strip()


def build_urls(cfg: dict, dataset: str, file_name: str) -> tuple[str, str]:
    user, repo, branch = github_parts(cfg)
    rel = f"images/{quote(dataset)}/{quote(file_name)}"
    u, r, b = quote(user), quote(repo), quote(branch, safe="/")
    return (f"https://github.com/{u}/{r}/blob/{b}/{rel}",
            f"https://raw.githubusercontent.com/{u}/{r}/{b}/{rel}")


def placeholders_left(cfg: dict) -> list[str]:
    user, repo, branch = github_parts(cfg)
    out = []
    if not user or user.upper().startswith("YOUR_"):
        out.append("github.github_user")
    if not repo or repo.upper().startswith("YOUR_"):
        out.append("github.github_repo")
    if not branch:
        out.append("github.branch")
    return out


_DUP_NAME_RE = re.compile(r"[A-Z0-9]+_\d{5}\.[A-Za-z]+")
_BN_RE = re.compile(r"[ঀ-৿]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def text_script(text: str | None) -> str:
    """bengali / english / mixed / none, from the share of Bengali vs Latin letters."""
    if not text:
        return "none"
    bn, la = len(_BN_RE.findall(text)), len(_LATIN_RE.findall(text))
    if bn + la < 3:
        return "none"
    if bn >= 0.8 * (bn + la):
        return "bengali"
    if la >= 0.8 * (bn + la):
        return "english"
    return "mixed"


def dup_groups(rows: list[dict]) -> dict[str, str]:
    """Union-find over Duplicate_Of links -> {File_Name: earliest member of its group}.
    Names not in rows (e.g. memes from a teammate's reference list) count as earliest."""
    order = {r["File_Name"]: i for i, r in enumerate(rows)}
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def rank(x):
        return (order.get(x, -1), x)

    for r in rows:
        for other in _DUP_NAME_RE.findall(str(r.get("Duplicate_Of") or "")):
            a, b = find(r["File_Name"]), find(other)
            if a != b:
                lo, hi = sorted((a, b), key=rank)
                parent[hi] = lo
    members: dict[str, list[str]] = {}
    for name in list(parent):
        members.setdefault(find(name), []).append(name)
    return {n: root for root, ns in members.items() if len(ns) > 1 for n in ns}


def finalize_rows(cfg: dict, records: list[dict]) -> list[dict]:
    rows = []
    for r in records:
        row = {c: r.get(c) for c in COLUMNS}
        row["GitHub_URL"], row["Raw_URL"] = build_urls(cfg, r["Dataset"], r["File_Name"])
        row["Split"] = (r.get("_split") or "") if r.get("Type") else ""
        row["PHash"] = r.get("_phash")
        row["Text_Script"] = text_script(r.get("Original_Text") or r.get("OCR_Text"))
        rows.append(row)
    groups = dup_groups(rows)
    for row in rows:
        row["Dup_Group"] = groups.get(row["File_Name"], "")
    return rows


def _clean_str(v: str) -> str:
    return ILLEGAL_CHARACTERS_RE.sub("", v)


# --------------------------------------------------------------------------- Excel
def write_excel(cfg: dict, rows: list[dict], run_info: dict, path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Memes"
    hdr_font = Font(bold=True)
    hdr_fill = PatternFill("solid", fgColor="DDEBF7")
    ws.append(COLUMNS)
    for c in ws[1]:
        c.font = hdr_font
        c.fill = hdr_fill
        c.alignment = Alignment(vertical="center")
    wrap = Alignment(wrap_text=True, vertical="top")
    top = Alignment(vertical="top")
    col_idx = {c: i + 1 for i, c in enumerate(COLUMNS)}
    for ri, row in enumerate(rows, start=2):
        for c in COLUMNS:
            v = row[c]
            if isinstance(v, str):
                v = _clean_str(v)
            cell = ws.cell(row=ri, column=col_idx[c], value=v if v != "" else None)
            if isinstance(v, str) and v.startswith("="):
                cell.data_type = "s"  # never let OCR text become a formula
            cell.alignment = wrap if c in WRAP_COLS else top
        fcell = ws.cell(row=ri, column=col_idx["File_Name"])
        fcell.hyperlink = row["GitHub_URL"]
        fcell.style = "Hyperlink"
        fcell.alignment = top
    last = len(rows) + 1
    for c, w in WIDTHS.items():
        ws.column_dimensions[get_column_letter(col_idx[c])].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{last}"
    if rows:
        for col, choices in (("Sentiment", SENTIMENT_CHOICES), ("Content_Category", CATEGORY_CHOICES)):
            dv = DataValidation(type="list", formula1='"' + ",".join(choices) + '"', allow_blank=True,
                                showErrorMessage=True, errorTitle="Invalid value",
                                error="Choose: " + ", ".join(choices))
            letter = get_column_letter(col_idx[col])
            dv.add(f"{letter}2:{letter}{last}")
            ws.add_data_validation(dv)
    _write_readme_sheet(wb.create_sheet("README"), cfg, run_info, rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    wb.save(tmp)
    tmp.replace(path)


def _processing_lines(cfg: dict, run_info: dict) -> list[tuple[str, str]]:
    p = cfg["processing"]
    n = p["size"]
    sh = p["sharpen"]
    mode = run_info.get("mode", p["mode"])
    sharpen_on = run_info.get("sharpen", sh["enabled"])
    return [
        ("1. Load & clean", "Pillow; EXIF orientation fixed (ImageOps.exif_transpose); RGBA/LA/transparent palette composited onto white; palette/CMYK/grayscale -> RGB; animated GIF -> first frame. Unreadable files are logged and skipped."),
        ("   Duplicates", f"imagehash.phash (64-bit) on the cleaned original; Hamming distance <= {p['phash_max_distance']} = duplicate/near-duplicate, within and across datasets. Recorded in Duplicate_Of, never deleted."),
        ("2. OCR (original)", f"EasyOCR on the original full-resolution image, languages per dataset, paragraph grouping (x_ths={p['ocr']['paragraph_x_ths']}, y_ths={p['ocr']['paragraph_y_ths']}), reading order kept. Device: {run_info.get('ocr_device', '?')}. Cached in cache/ocr_<dataset>.jsonl."),
        ("3. Resize", f"mode = {mode}. pad: scale = {n}/max(w,h), Image.LANCZOS (also when upscaling, Upscaled=TRUE), centred and padded to {n}x{n} with ONE solid colour = median colour of the outer {p['pad_border_px']}-px border of the original (fallback white). No stretching, no cropping."),
        ("   Sharpen", f"{'ON' if sharpen_on else 'OFF'} (UnsharpMask radius={sh['radius']}, percent={sh['percent']}, threshold={sh['threshold']}, applied to the resized content before padding)."),
        ("4. Readability", f"EasyOCR again on the {n}x{n} image; Readability = similarity to the original-resolution OCR; Low_Readability when < {p['readability_threshold']}."),
        ("5. Format & naming", f"{p['image_format'].upper()}" + (" (lossless, optimize=True)" if p["image_format"] == "png" else f" quality {p['jpeg_quality']}") + "; <CODE>_<00001>, numbered in natural sort order of the original file name; deterministic across runs."),
        ("6. Labels", "Type = dataset label normalised; Binary_Label from config label_map; Target from dataset where present; Content_Category and Sentiment left blank with dropdowns."),
        ("Similarity measure", "rapidfuzz.distance.Levenshtein.normalized_similarity on text normalised by: Unicode NFC, case-fold, punctuation & symbols -> space, collapse whitespace."),
    ]


def _write_readme_sheet(ws, cfg: dict, run_info: dict, rows: list[dict]) -> None:
    bold = Font(bold=True)
    h = Font(bold=True, size=13)
    wrap = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 34
    ws.column_dimensions["C"].width = 22
    ws.column_dimensions["D"].width = 90

    def put(*vals, font=None):
        ws.append(list(vals))
        for c in ws[ws.max_row]:
            c.alignment = wrap
            if font:
                c.font = font

    put("Meme datasets - master sheet", font=Font(bold=True, size=15))
    put("Generated", run_info.get("generated", date.today().isoformat()))
    put("Rows", len(rows))
    put()
    put("COLUMNS", font=h)
    put("Column", "Description", font=bold)
    for c, d in column_docs(cfg).items():
        ws.append([c, d])
        ws.merge_cells(start_row=ws.max_row, start_column=2, end_row=ws.max_row, end_column=4)
        for cell in ws[ws.max_row]:
            cell.alignment = wrap
        ws.row_dimensions[ws.max_row].height = 30 if len(d) > 110 else 15
    put()
    put("LABEL MAPPINGS (config.yaml -> label_map)", font=h)
    put("Dataset", "Raw label (Original_Label)", "Type", "Binary_Label (1 = offensive)", font=bold)
    for ds in cfg["datasets"]:
        for raw, m in ds["label_map"].items():
            put(ds["name"], raw, m["type"], m.get("binary"))
    put()
    put("PROCESSING STEPS & PARAMETERS", font=h)
    for k, v in _processing_lines(cfg, run_info):
        ws.append([k, v])
        ws.merge_cells(start_row=ws.max_row, start_column=2, end_row=ws.max_row, end_column=4)
        for cell in ws[ws.max_row]:
            cell.alignment = wrap
        ws.row_dimensions[ws.max_row].height = 45
    put()
    put("DATASETS & CITATIONS", font=h)
    put("Dataset", "Full name", "OCR languages", "Citation", font=bold)
    for ds in cfg["datasets"]:
        put(ds["name"], ds["full_name"], ", ".join(ds["ocr_languages"]), ds["citation"])
        ws.row_dimensions[ws.max_row].height = 48
    put()
    put("LINKS", font=h)
    user, repo, branch = github_parts(cfg)
    put("GitHub repo", f"https://github.com/{user}/{repo} (branch {branch})")
    put("Regenerate links", "Edit github_user / github_repo / branch in src/config.yaml, then run: python src/pipeline.py --only excel")


# --------------------------------------------------------------------------- CSV
def _csv_val(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "True" if v else "False"
    return v


def write_csv(rows: list[dict], path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([_csv_val(r[c]) for c in COLUMNS])
    tmp.replace(path)


# --------------------------------------------------------------------------- README.md
def write_readme_md(cfg: dict, run_info: dict, rows: list[dict], path: Path) -> None:
    user, repo, branch = github_parts(cfg)
    n = cfg["processing"]["size"]
    counts = {}
    for r in rows:
        counts[r["Dataset"]] = counts.get(r["Dataset"], 0) + 1
    L = []
    L.append("# HAMLET: Human vs AI Meme Labelling Evaluation Test\n")
    L.append("*To offend or not to offend.*\n")
    L.append(f"Cleaned, uniformly formatted meme images ({n}x{n} {cfg['processing']['image_format'].upper()}) "
             "with one master sheet (`memes_master.xlsx` / `memes_master.csv`) linking every row to its image on GitHub. "
             "Prepared for a thesis comparing how humans and AI models judge memes as offensive or not.\n")
    L.append(f"_Generated {run_info.get('generated', date.today().isoformat())}._\n")
    L.append("## Contents\n")
    L.append("| Dataset | Full name | Images | OCR languages |\n|---|---|---|---|")
    for ds in cfg["datasets"]:
        L.append(f"| {ds['name']} | {ds['full_name']} | {counts.get(ds['name'], 0):,} | {', '.join(ds['ocr_languages'])} |")
    L.append("")
    L.append("```\nimages/<Dataset>/<CODE>_00001.png   processed images\nmemes_master.xlsx                    master sheet (Memes + README sheets)\n"
             "memes_master.csv                     same data, UTF-8 with BOM\nnotebooks/load_dataset.ipynb         Colab / Kaggle loader\n"
             "src/                                 pipeline code, config.yaml, requirements.txt\nqa/                                  contact sheets, sharpen comparison, checks\n```\n")
    L.append("## Sources and citations\n")
    L.append("Please cite the original datasets when using this data. The images and labels belong to their original authors and are redistributed here only for research.\n")
    for ds in cfg["datasets"]:
        L.append(f"- **{ds['name']}** - {ds['citation']}")
    L.append("")
    L.append("## Label mapping\n")
    L.append("`Type` is the dataset's own label (normalised). `Binary_Label`: 1 = offensive, 0 = not offensive.\n")
    L.append("| Dataset | Raw label | Type | Binary_Label |\n|---|---|---|---|")
    for ds in cfg["datasets"]:
        for raw, m in ds["label_map"].items():
            L.append(f"| {ds['name']} | `{raw}` | {m['type']} | {m.get('binary')} |")
    L.append("")
    L.append("## Processing steps\n")
    for k, v in _processing_lines(cfg, run_info):
        L.append(f"- **{k.strip()}** - {v}")
    L.append("")
    L.append("## Column dictionary\n")
    L.append("| Column | Description |\n|---|---|")
    for c, d in column_docs(cfg).items():
        L.append(f"| `{c}` | {d} |")
    L.append("")
    L.append("## Loading in Google Colab / Kaggle\n")
    L.append("Open `notebooks/load_dataset.ipynb`. The repo is private, so the notebook reads a GitHub token from secrets - it is never hard-coded.\n")
    L.append("1. Create a fine-grained GitHub personal access token with **read-only Contents** access to this repo.")
    L.append("2. **Colab:** key icon (Secrets) -> add `GITHUB_TOKEN`, enable notebook access. "
             "**Kaggle:** Add-ons -> Secrets -> add `GITHUB_TOKEN`, attach it to the notebook, and turn Internet on.")
    L.append("3. Run the notebook. It clones the repo and loads the CSV:\n")
    L.append("```python\nimport pandas as pd\n"
             f"df = pd.read_csv('{repo}/memes_master.csv', encoding='utf-8-sig')\n"
             "offensive_mute = df[(df.Dataset == 'MUTE') & (df.Binary_Label == 1)]\n```\n")
    try:
        from thesis import readme_lines  # thesis study section (src/thesis/), only in the main repo
        L += readme_lines()
    except ImportError:
        pass
    L.append("## Reproducing\n")
    L.append("The raw datasets are not in this repo. With them extracted next to this folder (paths in `src/config.yaml`):\n")
    L.append("```bash\npython -m venv .venv\n.venv\\Scripts\\pip install -r src/requirements.txt\n"
             "python src/pipeline.py --limit 20     # quick test\npython src/pipeline.py                # everything (cached, resumable)\n"
             "python src/pipeline.py --only excel   # rebuild sheet/links after editing config.yaml\n```\n")
    L.append("Options: `--mode pad|stretch|crop` (default pad), `--sharpen` (mild UnsharpMask, off by default), `--datasets HARM MUTE`.\n")
    L.append(f"Repo: https://github.com/{user}/{repo} (branch `{branch}`)\n")
    path.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------- notebook
def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def _code(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def write_notebook(cfg: dict, path: Path) -> None:
    user, repo, branch = github_parts(cfg)
    cells = [
        _md(f"""
# Load the meme datasets (Colab / Kaggle)

Clones the **private** repo `{user}/{repo}` using a token stored in **Colab Secrets** or **Kaggle Secrets**
(name: `GITHUB_TOKEN`, read-only access to the repo). The token is never printed or saved in the notebook.

* Colab: key icon in the left bar -> *Add new secret* `GITHUB_TOKEN` -> enable *Notebook access*.
* Kaggle: *Add-ons -> Secrets* -> add `GITHUB_TOKEN` and attach it; also switch **Internet on** in the settings panel.
"""),
        _code(f"""
GITHUB_USER = "{user}"
GITHUB_REPO = "{repo}"
BRANCH      = "{branch}"
import os
# On Kaggle, /kaggle/working is saved as the notebook's output; clone into /kaggle/temp
# instead so the private images are never stored with a notebook version.
REPO_DIR = f"/kaggle/temp/{{GITHUB_REPO}}" if os.path.isdir("/kaggle") else GITHUB_REPO
"""),
        _code("""
import os

def get_github_token():
    # 1) Google Colab secrets
    try:
        from google.colab import userdata
        tok = userdata.get("GITHUB_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
    # 2) Kaggle secrets
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
    # 3) environment variable (local Jupyter)
    tok = os.environ.get("GITHUB_TOKEN")
    if tok:
        return tok
    raise RuntimeError("No GITHUB_TOKEN found in Colab/Kaggle secrets or environment.")

token = get_github_token()
print("Token loaded:", "yes" if token else "no")
"""),
        _code("""
import subprocess

if not os.path.isdir(REPO_DIR):
    url = f"https://x-access-token:{token}@github.com/{GITHUB_USER}/{GITHUB_REPO}.git"
    res = subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, url, REPO_DIR],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError("git clone failed:\\n" + res.stderr.replace(token, "***"))
    # remove the token from the saved remote URL
    subprocess.run(["git", "-C", REPO_DIR, "remote", "set-url", "origin",
                    f"https://github.com/{GITHUB_USER}/{GITHUB_REPO}.git"], check=True)
    print("Cloned into", REPO_DIR)
else:
    print(REPO_DIR, "already exists - skipping clone")
del token
"""),
        _code("""
import pandas as pd

df = pd.read_csv(os.path.join(REPO_DIR, "memes_master.csv"), encoding="utf-8-sig")
df["path"] = [os.path.join(REPO_DIR, "images", d, f) for d, f in zip(df["Dataset"], df["File_Name"])]
print(df.shape)
df.head()
"""),
        _md("## Filtering examples"),
        _code("""
print(df["Dataset"].value_counts(), "\\n")
print(df.groupby("Dataset")["Type"].value_counts(dropna=False), "\\n")
print(df.groupby("Dataset")["Binary_Label"].value_counts(dropna=False))
"""),
        _code("""
mute        = df[df["Dataset"] == "MUTE"]
very_harm   = df[df["Type"] == "very harmful"]
offensive   = df[df["Binary_Label"] == 1]
clean_ocr   = df[~df["Low_Readability"].astype(bool)]
mute_hate   = df[(df["Dataset"] == "MUTE") & (df["Binary_Label"] == 1)]
print(len(mute), len(very_harm), len(offensive), len(clean_ocr), len(mute_hate))
"""),
        _md("## Show 8 images"),
        _code("""
import matplotlib.pyplot as plt
from PIL import Image

sample = df.sample(8, random_state=0)
fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
for ax, (_, row) in zip(axes.flat, sample.iterrows()):
    ax.imshow(Image.open(row["path"]))
    ax.set_title(f"{row['File_Name']}\\n{row['Type'] if isinstance(row['Type'], str) else 'unlabelled'}", fontsize=10)
    ax.axis("off")
plt.tight_layout()
plt.show()
"""),
    ]
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "cells": cells,
    }
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- .gitignore
def write_gitignore(cfg: dict, path: Path) -> None:
    lines = [
        "# caches, logs, secrets",
        "cache/", "logs/", ".env", "*.env", "*.tmp",
        "__pycache__/", "*.pyc", ".venv/", "venv/", ".ipynb_checkpoints/",
        "",
        "# editor settings (PyCharm / VS Code)",
        ".idea/", ".vscode/",
        "",
        "# original (raw) dataset folders - never commit them",
        "# (anchored with a leading / so images/<Dataset>/ is NOT ignored)",
    ]
    for ds in cfg["datasets"]:
        top = Path(ds["path"]).parts[0]
        lines.append(f"/{top}/")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

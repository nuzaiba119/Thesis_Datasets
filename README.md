# HAMLET: Human vs AI Meme Labelling Evaluation Test

*To offend or not to offend.*

Cleaned, uniformly formatted meme images (240x240 PNG) with one master sheet (`memes_master.xlsx` / `memes_master.csv`) linking every row to its image on GitHub. Prepared for a thesis comparing how humans and AI models judge memes as offensive or not.

_Generated 2026-12-06 14:51._

## Contents

| Dataset | Full name | Images | OCR languages |
|---|---|---|---|
| BHM | Bengali Hateful Memes (BHM) | 3,819 | bn, en |
| BN-HIB | BN-HIB | 3,286 | bn, en |
| BanMiMe | BanMiMe | 2,000 | bn, en |
| MultiOFF | MultiOFF | 746 | en |

```
images/<Dataset>/<CODE>_00001.png   processed images
memes_master.xlsx                    master sheet (Memes + README sheets)
memes_master.csv                     same data, UTF-8 with BOM
notebooks/load_dataset.ipynb         Colab / Kaggle loader
src/                                 pipeline code, config.yaml, requirements.txt
qa/                                  contact sheets, sharpen comparison, checks
```

## Sources and citations

Please cite the original datasets when using this data. The images and labels belong to their original authors and are redistributed here only for research.

- **BHM** - CHECK: authors, year, title, venue
- **BN-HIB** - CHECK: authors, year, title, venue
- **BanMiMe** - CHECK: authors, year, title, venue
- **MultiOFF** - CHECK: authors, year, title, venue

## Label mapping

`Type` is the dataset's own label (normalised). `Binary_Label`: 1 = offensive, 0 = not offensive.

| Dataset | Raw label | Type | Binary_Label |
|---|---|---|---|
| BHM | `Non Hate` | non hate | 0 |
| BHM | `Hate` | hate | 1 |
| BN-HIB | `Targeted Trolling` | targeted trolling | 1 |
| BN-HIB | `Provocative_Trolls` | provocative trolling | 1 |
| BN-HIB | `Harmless Trolling` | harmless trolling | 0 |
| BanMiMe | `shaming` | shaming | 1 |
| BanMiMe | `stereotype` | stereotype | 1 |
| BanMiMe | `objectification` | objectification | 1 |
| BanMiMe | `violence` | violence | 1 |
| MultiOFF | `Non-offensive` | non-offensive | 0 |
| MultiOFF | `offensive` | offensive | 1 |

## Processing steps

- **1. Load & clean** - Pillow; EXIF orientation fixed (ImageOps.exif_transpose); RGBA/LA/transparent palette composited onto white; palette/CMYK/grayscale -> RGB; animated GIF -> first frame. Unreadable files are logged and skipped.
- **Duplicates** - imagehash.phash (64-bit) on the cleaned original; Hamming distance <= 5 = duplicate/near-duplicate, within and across datasets. Recorded in Duplicate_Of, never deleted.
- **2. OCR (original)** - EasyOCR on the original full-resolution image, languages per dataset, paragraph grouping (x_ths=1.0, y_ths=0.5), reading order kept. Device: cpu. Cached in cache/ocr_<dataset>.jsonl.
- **3. Resize** - mode = pad. pad: scale = 240/max(w,h), Image.LANCZOS (also when upscaling, Upscaled=TRUE), centred and padded to 240x240 with ONE solid colour = median colour of the outer 2-px border of the original (fallback white). No stretching, no cropping.
- **Sharpen** - OFF (UnsharpMask radius=1.0, percent=60, threshold=2, applied to the resized content before padding).
- **4. Readability** - EasyOCR again on the 240x240 image; Readability = similarity to the original-resolution OCR; Low_Readability when < 0.6.
- **5. Format & naming** - PNG (lossless, optimize=True); <CODE>_<00001>, numbered in natural sort order of the original file name; deterministic across runs.
- **6. Labels** - Type = dataset label normalised; Binary_Label from config label_map; Target from dataset where present; Content_Category and Sentiment left blank with dropdowns.
- **Similarity measure** - rapidfuzz.distance.Levenshtein.normalized_similarity on text normalised by: Unicode NFC, case-fold, punctuation & symbols -> space, collapse whitespace.

## Column dictionary

| Column | Description |
|---|---|
| `File_Name` | New file name <CODE>_<5-digit number>.png, numbered in natural sort order of the original file name. Clickable link to the image on GitHub. |
| `Format` | Image format of the processed file (PNG). |
| `Sentiment` | Blank - to be filled manually. Dropdown: positive, negative, neutral. |
| `Dataset` | Source dataset short name (also the images/<Dataset>/ folder). |
| `Type` | The dataset's own label, normalised to lower-case words (see Label mappings). |
| `Content_Category` | Blank - for manual tagging. Dropdown: religious, political, gender, other. |
| `Binary_Label` | 1 = offensive, 0 = not offensive, from the label mapping in config.yaml. Blank if the meme has no label. |
| `Original_Label` | Raw label value exactly as it appears in the dataset's annotation file. |
| `Target` | The dataset's own target field (HarMeme: individual / organization / community / society). Blank if none. |
| `OCR_Text` | EasyOCR text from the ORIGINAL full-resolution image (paragraph mode, reading order; paragraphs separated by new lines). |
| `OCR_Confidence` | Mean EasyOCR confidence over all detected text boxes (0-1). Blank if no text was found. |
| `Original_Text` | Meme text shipped with the dataset (MUTE: Captions; HarMeme: text). Blank if the dataset has none. |
| `OCR_Match` | rapidfuzz normalised Levenshtein similarity (0-1) between OCR_Text and Original_Text, after Unicode NFC, case-folding, removing punctuation/symbols and collapsing spaces. Blank if there is no Original_Text. |
| `Readability` | Similarity (same measure) between OCR of the 240x240 image and OCR of the original image. Blank if no text was found in the original. |
| `Low_Readability` | TRUE when Readability < 0.6. Flag only; nothing is dropped. |
| `Upscaled` | TRUE when the image had to be enlarged (longest side < 240 px in pad mode). |
| `Duplicate_Of` | Earlier image(s) (across all datasets, in config order) whose perceptual hash (imagehash.phash) is within Hamming distance 5. Nearest first. Blank = no earlier duplicate. Duplicates are not removed. |
| `Original_File_Name` | Original file path, relative to the dataset folder. |
| `Original_Width` | Width of the original image in pixels (after EXIF orientation fix). |
| `Original_Height` | Height of the original image in pixels (after EXIF orientation fix). |
| `GitHub_URL` | Web link to the image on GitHub (same target as the File_Name link). |
| `Raw_URL` | Direct raw.githubusercontent.com link, for loading the image from code. |
| `Scale` | Resize factor applied to the original (pad: size/max(w,h); crop: size/min(w,h); blank for stretch). |
| `Pad_Left` | Pixels of padding on the left (pad mode). Negative = pixels cropped (crop mode). Original x = (x - Pad_Left) / Scale. |
| `Pad_Top` | Pixels of padding on top (pad mode). Negative = pixels cropped (crop mode). Original y = (y - Pad_Top) / Scale. |
| `Split` | The dataset's own split (train / val / test) from the annotation file the label came from. Blank if unlabelled. |
| `Dup_Group` | Duplicate cluster: the earliest File_Name of a group of near-duplicate memes (shared by every member, including that earliest one). Blank = no duplicates. Keep a whole group in the same train/test split. |
| `Text_Script` | Script of the meme text (Original_Text if present, else OCR_Text): bengali, english, mixed (both, neither >= 80% of letters) or none (fewer than 3 letters). |
| `PHash` | 64-bit perceptual hash (hex) of the cleaned original image; used for duplicate detection across team members and datasets. |

## Loading in Google Colab / Kaggle

Open `notebooks/load_dataset.ipynb`. The repo is private, so the notebook reads a GitHub token from secrets - it is never hard-coded.

1. Create a fine-grained GitHub personal access token with **read-only Contents** access to this repo.
2. **Colab:** key icon (Secrets) -> add `GITHUB_TOKEN`, enable notebook access. **Kaggle:** Add-ons -> Secrets -> add `GITHUB_TOKEN`, attach it to the notebook, and turn Internet on.
3. Run the notebook. It clones the repo and loads the CSV:

```python
import pandas as pd
df = pd.read_csv('Thesis_Datasets/memes_master.csv', encoding='utf-8-sig')
offensive_mute = df[(df.Dataset == 'MUTE') & (df.Binary_Label == 1)]
```

## Reproducing

The raw datasets are not in this repo. With them extracted next to this folder (paths in `src/config.yaml`):

```bash
python -m venv .venv
.venv\Scripts\pip install -r src/requirements.txt
python src/pipeline.py --limit 20     # quick test
python src/pipeline.py                # everything (cached, resumable)
python src/pipeline.py --only excel   # rebuild sheet/links after editing config.yaml
```

Options: `--mode pad|stretch|crop` (default pad), `--sharpen` (mild UnsharpMask, off by default), `--datasets HARM MUTE`.

Repo: https://github.com/nuzaiba119/Thesis_Datasets (branch `main`)

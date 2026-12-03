# HAMLET data preparation: guidelines

This project prepares new meme datasets (BHM, BanMiMe, Bn-HIB, ...) exactly the way HarMeme and MUTE were prepared, so all results can be merged into the HAMLET dataset.

**What it does to every meme:** fixes rotation and colours, flags duplicates (including memes already in HarMeme/MUTE), reads the text with OCR (Bengali + English), resizes to 240 x 240 without distortion, checks how readable the text still is, adds the dataset's labels, and builds one master Excel/CSV sheet.

## 1. Setup (once, about 20 minutes)
1. Install **Python 3.14** from python.org (tick *Add python.exe to PATH*), and **PyCharm** (the free version is enough).
2. Unzip this folder somewhere with plenty of free space, e.g. `D:\HAMLET_DataPrep`. Keep the folder name.
3. PyCharm → **File → Open** → choose the `HAMLET_DataPrep` folder.
4. Set the interpreter: **File → Settings → Project → Python Interpreter → Add Interpreter → Add Local Interpreter → Virtualenv → New**, base interpreter Python 3.14 → **OK**.
5. Open the **Terminal** tab at the bottom of PyCharm and run:
   ```
   pip install -r requirements.txt
   ```
   This takes 5 to 15 minutes and about 1 GB.
6. *(Optional, only with an NVIDIA graphics card)* Also run `pip install -r requirements-gpu.txt`. OCR then becomes several times faster.

## 2. Put the datasets in place
Copy each extracted dataset into its own folder inside `datasets\`, e.g. `datasets\BHM\`. Keep the images and label files exactly as the authors provide them. **Never edit, rename or delete files in `datasets\`.**

## 3. Run the five steps
Use the Run menu at the top right of PyCharm (choose the step, then press ▶), or right-click a `run_...py` file → **Run**.

| Step | Run | What to do afterwards |
|---|---|---|
| 1 | **1 Inspect datasets** (`run_1_inspect.py`) | Open `config.yaml`. Check every line marked `# CHECK`: dataset full name, citation, OCR languages, and above all the **label_map** (`binary: 1` = offensive, `0` = not offensive). Read `output\inspect_report.txt` if something looks wrong. |
| 2 | **2 Test run (20 memes)** (`run_2_test_20.py`) | Open `output\qa\contact_sheet_*.png` (do the images look right?), `output\memes_master.xlsx` (labels and text?), and `output\qa\summary.txt` (every check says **OK**?). |
| 3 | **3 Full run** (`run_3_full.py`) | This takes hours to a day or more on a CPU. If it stops (crash, sleep, power), **just run it again**: it continues where it stopped. |
| 4 | *(optional)* **4 Rebuild sheet** | Only after changing `label_map`, `full_name` or `citation`. Takes minutes. |
| 5 | **5 Package results** (`run_5_package_results.py`) | Creates `HAMLET_results_....zip`. Send it to the team privately (e.g. Google Drive shared only with the team). |

## 4. Rules
- **Do not change** the `processing:` part of `config.yaml`. The same settings must be used for every dataset.
- Dataset codes must be new (e.g. `BHM`, `BANMIME`, `BNHIB`), never `HARM` or `MUTE`.
- Keep the laptop **plugged in** and stop it from sleeping during step 3.
- Do not upload the datasets or results anywhere public, and do not push to the GitHub repository. The team merges the zip.
- Do not delete `output\cache\`. It holds the finished work that lets runs resume.

## 5. New columns in the sheet
On top of the HarMeme/MUTE columns, every row also has:
- **Split:** the dataset's own train / val / test split.
- **Dup_Group:** all near-duplicate memes share one group name. Keep a whole group in the same split.
- **Text_Script:** whether the meme text is bengali, english, mixed or none.
- **PHash:** the image fingerprint used for duplicate checks.

Memes that match a HarMeme or MUTE meme show that meme's name in **Duplicate_Of**.

## 6. If something goes wrong
| Message | Fix |
|---|---|
| `Missing packages: ...` | Run `pip install -r requirements.txt` in PyCharm's Terminal. |
| `No interpreter` / red Run button | Do Setup step 4 again. |
| `config.yaml has no datasets yet` | Run step 1 first. |
| Many `no label row` warnings in `output\logs\errors.log` | The label file's image column does not match the file names: fix `annotation_fields: image:` in `config.yaml`. |
| `label '...' not in label_map` | Add that label to `label_map` in `config.yaml`, then run step 4. |
| `STOP: ... MB > 900 MB` | Tell the team. The images are bigger than the GitHub limit. |
| Anything else | Send `output\logs\errors.log` and `output\qa\summary.txt` to the team. |

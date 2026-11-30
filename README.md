# Isda yarn? (CS333 Data Analytics)

A photo classifier for **20 Philippine freshwater fish species**, with a leak-free evaluation and a small web app.
Gaurano, Herrera and Dizon, College of Science, Technological University of the Philippines - Manila, 2026.

- **App model:** EfficientNetB0 with all layers fine-tuned, strong augmentation and 30 epochs (`runs/efficientnet_b0-full-strong`, 16.4 MB).
- **Test results** on the leak-free split (861 images): 91.1% accuracy and 0.897 macro-F1. Across three training seeds, the mean is 91.8% (SD 0.8).
- **"Not sure" threshold:** 0.64, tuned on validation only (`config/app.json`). A photo whose top answer scores below it gets "not sure" instead of a species.
- **Field test:** phone and recent web photos from wet markets and pet shops (`reports/r20/field/results.md`).
- **Dataset:** see [DATASET.md](DATASET.md). The images are not in this repo (license and watermarks), but the split file is.

## Quick start (Windows, PowerShell)
You need [uv](https://docs.astral.sh/uv/). Install it once with `winget install astral-sh.uv`, then open a new PowerShell window. On first run, uv downloads Python 3.12 and the packages (about 1 GB, 2 to 5 minutes).

```powershell
git clone https://github.com/zekurou1/isda-yarn.git
cd isda-yarn
powershell -ExecutionPolicy Bypass -File .\run-app.ps1
```
Then open http://127.0.0.1:7860 in a browser, upload a fish photo and click **Identify**. The app runs on CPU, so no GPU is needed. Press Ctrl+C in PowerShell to stop it.

## What is in this repo
| Path | What |
|---|---|
| `app/` | Gradio web app (`app.py`) and the predictor with the "not sure" rule (`predictor.py`) |
| `scripts/` | Data checks, split builder, training, evaluation, significance tests, threshold tuning, field test |
| `config/` | `classes.json` (the 20 kept classes and why), `app.json` (app model and threshold) |
| `splits/` | The leak-free split (`split-seed42-20class.csv`) and per-class counts |
| `runs/` | The app model's weights (`efficientnet_b0-full-strong/best.pt`), plus the config, class list and training log of every run. The other weights are left out because of their size. |
| `reports/r20/` | All 20-class results: validation, test, significance tests, seeds, leak checks, field test |
| `reports/` (other folders) | Earlier 22-class runs and checks, kept for the record. The paper uses only `reports/r20/`. |
| `kaggle/` | The Kaggle notebooks used for GPU training |
| `tests/` | Unit tests |

## Rebuild everything from the Kaggle download
Shortcut used below: `$py = "uv run --no-project --python 3.12 --with-requirements requirements-cpu.txt python"`, then `Invoke-Expression "$py scripts\dataset_stats.py"` and so on, or type the full `uv run ...` line each time.

1. Download the Kaggle dataset (markdaniellampa/fish-dataset, CDLA-Sharing 1.0) and unzip it under `data/raw/`.
2. Run the duplicate check and build the leak-free split, which writes `data/filtered/`: `scripts\dataset_stats.py`, then `scripts\check_splits.py`, then `scripts\build_filtered.py`.
3. Train. A GPU is recommended; we used the notebooks in `kaggle/` on a Kaggle T4. Example: `scripts\train.py --model efficientnet_b0 --mode full --aug strong --epochs 30 --lr 0.01 --device cuda`
4. Score: `scripts\evaluate.py --split val`. Score the test split only once, at the end: `--split test`.
5. Field photos: put them in `field-photos\Market Fish\<species>\`, `field-photos\Aquarium Fish\<species>\` and `field-photos\_other\`, then run `scripts\field_test.py --exclude field-photos-exclude.txt`.

## Tests
```powershell
uv run --no-project --python 3.12 --with-requirements requirements-cpu.txt --with pytest pytest -q tests
```
Tests that need `data/filtered/` are skipped when it is missing.

## License
No license has been chosen yet; the authors still have to decide. The model weights were trained on a CDLA-Sharing-1.0 dataset (M. D. Lampa, Kaggle "Fish Dataset").

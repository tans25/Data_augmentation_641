# Environment Setup

Requires Python 3.10 or newer. Check with `python --version` (use `python3` on Mac/Linux if needed).

## 1. Clone the repo

```bash
git clone <REPO_URL>
cd <REPO_NAME>
```

## 2. Create a virtual environment

**Mac / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell)**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**Windows (Command Prompt)**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

Your prompt should now start with `(venv)`.

## 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Download NLTK data

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## 5. Verify the setup

```bash
python -c "import datasets, pandas, numpy, sklearn, nltk; print('OK')"
```

## 6. Register the environment as a Jupyter kernel (optional)

```bash
pip
---

# Step C: DistilBERT fine-tuning (RQ2)

Code: `src/run_distilbert.py` · Colab notebook: `notebooks/distilbert_colab.ipynb`

## What it runs

`distilbert-base-uncased` with a binary classification head, fine-tuned once per training split for every condition:

| Method | Training data |
|---|---|
| `none` | original split only (baseline) |
| `dup` | original split duplicated (control: same size as augmented runs, no new text) |
| `eda`, `eda_strong`, `bt`, `nlpaug`, `nlpaug_clean` | original split + `data/aug/{method}_{size}_{seed}.csv` |

7 methods × 2 sizes (500, 1000) × 3 seeds (0, 1, 2) = **42 runs**, all evaluated on the fixed `data/test.csv` (5,000 reviews). This uses the same conditions as the LR runs (`src/run_lr.py`), so the two models can be compared directly.

## Fixed hyperparameters

These were set once and never tuned on the test set. There is no validation split and no early stopping.

| Setting | Value |
|---|---|
| Model | `distilbert-base-uncased` |
| Max sequence length | 256 tokens (head truncation) |
| Batch size | 16 (train), 64 (predict) |
| Optimizer | AdamW, lr 2e-5, weight decay 0.01 (not on bias/LayerNorm) |
| Schedule | linear warmup over the first 10% of steps, then linear decay |
| Epochs | 3 |
| Gradient clipping | 1.0 |
| Precision | fp16 mixed precision on GPU |
| Seed | same as split seed (Python, NumPy, PyTorch; cuDNN deterministic) |
| Decision threshold | prob ≥ 0.5 |

## How to run (Colab)

1. Open `notebooks/distilbert_colab.ipynb` in Colab and set the runtime to **T4 GPU**.
2. Run all cells. The repo is cloned to Google Drive. Each run writes its predictions as soon as it finishes, and finished runs are skipped, so after a disconnect you just run again from the top.
3. The last cell pushes `results/distilbert_*.csv` to GitHub. It needs a personal access token, entered in a hidden prompt.

Command line (any machine with a GPU):

```bash
python src/run_distilbert.py                                   # all 42 runs (skips finished ones)
python src/run_distilbert.py --methods none eda --sizes 500    # subset
python src/run_distilbert.py --overwrite                       # rerun finished runs
python src/run_distilbert.py --summarize                       # only rebuild summary tables
```

## Outputs (in `results/`)

| File | Contents |
|---|---|
| `distilbert_{method}_{size}_{seed}.csv` | predictions: `id, y_true, y_pred, prob` (prob = P(positive)) |
| `distilbert_summary.csv` | one row per run: acc, macro precision/recall/F1, AUC |
| `distilbert_summary_mean_std.csv` | mean and SD over seeds per size × method |
| `distilbert_runs.csv` | run log for the report: training set size, train/predict seconds, final training loss, GPU, fp16, torch version, full config |

`distilbert_runs.csv` is appended to on every run. If a run is repeated with `--overwrite`, keep the last row per method/size/seed. The summary tables are always rebuilt from the prediction files.

## Notes for the report

- Expected baseline accuracy is roughly 83–88% at 500–1000 training reviews, compared with about 80–83% for TF-IDF + LR.
- `nlpaug` and `nlpaug_clean` gave identical LR results. For an uncased tokenizer, the cleanup changes only spacing and contractions, so DistilBERT results for the two may also be very close.
- Roughly 40% of test reviews are longer than 256 tokens (estimated from word counts), and only their first 256 tokens are used. This applies equally to every condition.
- The pipeline was tested end to end (training, prediction, output format, resume, determinism) with a small randomly initialised model on CPU. The reported numbers must come from the Colab GPU runs.

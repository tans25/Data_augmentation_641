# DistilBERT Results (Step C, RQ2)

Fine-tuning `distilbert-base-uncased` on 500 and 1,000 review splits (3 seeds each), with and without augmentation. Setup and how to rerun: see the Step C section of `README.md`.

Source files: `results/distilbert_summary.csv`, `results/distilbert_summary_mean_std.csv`, `results/distilbert_runs.csv`, `results/rq2_stats.csv` (from `src/rq2_stats.py`).

## 1. Accuracy

42 runs on a Tesla T4 with fp16, about 31 GPU minutes in total.

Test accuracy, mean ± SD over 3 seeds (5,000 test reviews). LR is shown for comparison.

| Method | DistilBERT, 500 | DistilBERT, 1000 | LR, 500 | LR, 1000 |
|---|---|---|---|---|
| none (baseline) | 84.59 ± 1.22 | 86.59 ± 0.33 | 80.25 ± 0.85 | 83.11 ± 0.12 |
| dup (control) | 85.76 ± 0.45 | 87.05 ± 0.27 | 80.16 ± 1.29 | 83.05 ± 0.23 |
| eda | 85.53 ± 0.76 | 86.97 ± 0.32 | 80.19 ± 1.33 | 83.01 ± 0.39 |
| eda_strong | 85.67 ± 0.70 | 87.13 ± 0.30 | 79.93 ± 0.84 | 83.01 ± 0.32 |
| bt | **85.81 ± 0.71** | **87.18 ± 0.21** | 79.96 ± 1.14 | 82.83 ± 0.06 |
| nlpaug | 85.59 ± 0.61 | 87.15 ± 0.21 | 80.06 ± 1.21 | 82.91 ± 0.30 |
| nlpaug_clean | 85.59 ± 0.61 | 87.15 ± 0.21 | 80.06 ± 1.21 | 82.91 ± 0.30 |

## 2. Gain over baseline and over the duplication control

Accuracy change in percentage points, with a 95% paired bootstrap CI (`src/rq2_stats.py` → `results/rq2_stats.csv`):

| DistilBERT | vs none, 500 | vs none, 1000 | vs dup, 500 | vs dup, 1000 |
|---|---|---|---|---|
| dup | +1.17 [0.78, 1.55] | +0.46 [0.06, 0.87] | — | — |
| eda | +0.94 [0.51, 1.37] | +0.37 [0.01, 0.75] | −0.23 [−0.52, 0.05] | −0.09 [−0.41, 0.25] |
| eda_strong | +1.07 [0.67, 1.49] | +0.53 [0.18, 0.89] | −0.09 [−0.38, 0.17] | +0.07 [−0.23, 0.37] |
| bt | +1.22 [0.79, 1.64] | +0.59 [0.18, 1.01] | +0.05 [−0.23, 0.31] | +0.13 [−0.18, 0.43] |
| nlpaug / nlpaug_clean | +0.99 [0.60, 1.39] | +0.55 [0.17, 0.95] | −0.17 [−0.39, 0.05] | +0.09 [−0.16, 0.33] |

## 3. Key findings

- **DistilBERT beats TF-IDF + LR in every condition**: by 4.3 points at 500 reviews and 3.5 points at 1,000.
- **Every augmentation method raises DistilBERT accuracy over the baseline**: by about 1 point at 500 reviews and about 0.5 points at 1,000. LR does not gain from any method; all its differences are ≤ 0 and not significant.
- **The duplication control gives the same gain.** No augmentation method differs from `dup` by more than 0.25 points, every CI includes 0, and no McNemar test is significant on any seed. With 3 fixed epochs, doubling the training set doubles the number of optimisation steps. The DistilBERT gain therefore comes from extra training, not from the new text the augmentation produces.
- **At 500 reviews the baseline is under-trained.** Seed 2 ended with a training loss of 0.42 (others 0.21–0.26) and 83.2% accuracy, and most of the +1 point gain comes from that seed. At 1,000 reviews the gains are smaller but consistent across all 3 seeds.
- **`nlpaug` and `nlpaug_clean` give identical predictions** (same probabilities on all 6 splits). The uncased tokenizer erases the casing and spacing differences, so for DistilBERT they are one condition.
- Back-translation scores highest at both sizes, but it is not significantly better than duplication.
- The bootstrap CIs reflect test-set sampling only. With 3 seeds, seed-to-seed variation at 500 reviews (SD up to 1.2 points) is as large as any augmentation effect.

## 4. Run notes

- Training time per run was about 23 s for 1,000 training reviews and about 47 s for 2,000, plus about 12 s to predict on the 5,000 test reviews.
- Roughly 40% of test reviews are longer than 256 tokens (estimated from word counts), and only their first 256 tokens are used. This applies equally to every condition.

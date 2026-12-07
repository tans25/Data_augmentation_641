# Part D analysis outputs

Run `python src/part_d_analysis.py` from the repository root to regenerate the quantitative tables and figures. The inputs are `data/test.csv` and the saved `results/{model}_{method}_{size}_{seed}.csv` predictions. The script verifies that every file covers the same unique test IDs and labels. It uses the repository's `evaluate()` function for per-run metrics.

| File | Contents |
|---|---|
| `seed_metrics.csv` | Accuracy, macro precision, macro recall, macro F1 and ROC AUC for each prediction run |
| `metrics_summary.csv` | Mean and sample SD across training seeds, plus bootstrap 95% intervals for mean accuracy and mean macro F1 |
| `paired_deltas.csv` | Accuracy and macro F1 differences vs. the baseline and duplication control, in percentage points, with paired bootstrap 95% intervals |
| `confusion_by_seed.csv` | TN, FP, FN and TP counts for each run, with 0 = negative and 1 = positive |
| `error_transitions.csv` | For each matched seed and true label, errors fixed or introduced relative to the reference, plus unchanged correct and incorrect counts |
| `accuracy_by_method.png`, `macro_f1_by_method.png` | Bar charts with bootstrap intervals across the fixed test set |
| `confusion_matrices.png` | Mean test-review counts across seeds in each cell, rounded for display. Shading is the proportion of the true-label row. |
| `rq3_comparison.csv` | Baseline, EDA, back-translation and NLPaug alongside available published metrics, with accuracy changes in percentage points and relative percent |
| `augmentation_error_examples.csv` | 25 AI-assisted, text-reviewed before/after examples, with 5 per augmentation variant and links by file and record number |
| `test_error_examples.csv` | 16 AI-assisted, text-reviewed cases of fixed or newly introduced mistakes, with test IDs, labels and saved probabilities |

The 2,000 bootstrap draws resample 5,000 test-review IDs with replacement and use the same IDs across every compared condition and training seed. Macro F1 is recalculated for each seed and draw before averaging across seeds. These percentile intervals describe test-sample variability conditional on the saved models. The sample SD describes spread across the 3 runs. The paired intervals are pointwise and have no multiplicity adjustment.

## RQ3 comparison notes

| Model and contrast | Project accuracy change at 500 / 1,000 | Paper accuracy change |
|---|---:|---:|
| Logistic regression, EDA vs. baseline | −0.07 / −0.11 pp | +5.18 pp |
| Logistic regression, back-translation vs. baseline | −0.29 / −0.28 pp | +5.94 pp |
| Logistic regression, NLPaug vs. baseline | −0.19 / −0.21 pp | +5.95 pp |
| DistilBERT here / BERT in the paper, NLPaug vs. baseline | +0.99 / +0.55 pp | +8.07 pp from the seed rows |
| DistilBERT NLPaug vs. duplication | −0.17 / +0.09 pp | Unreported |

- Mayaleh & Mayaleh (2026) give the LR results in Table 5 and BERT seed results in Table 7. Table 7 averages to 89.00% baseline and 97.07% with NLPaug. The paper's prose gives 89.2% and 97.1%. The CSV computes changes from Table 7 and preserves the paper's F1 label separately from the project's macro F1. The paper provides no BERT EDA or back-translation numbers in Table 7. [Published article](https://doi.org/10.1007/s44163-025-00813-9)
- Section 3.1 describes a 5,000-review original pool in the paper. The project uses 500 or 1,000 original training reviews, a fixed official-test subset, and DistilBERT. The paper reports LR using 10-fold cross-validation and BERT across three runs. The direction of the NLPaug result agrees for the transformer comparison against baseline, while the size of the gain and the LR pattern differ. [Published article](https://doi.org/10.1007/s44163-025-00813-9)
- All accuracy and macro F1 intervals for augmentation vs. duplication include zero. The fixed-epoch DistilBERT duplication control is consistent with a benefit from additional training steps. These runs leave smaller incremental benefits or harms uncertain.
- The 12 NLPaug and cleaned NLPaug prediction pairs are byte-identical in the checked-in results. The equality holds for scores as well as labels. The analysis uses those files as provided, so the two rows supply identical prediction evidence.

## Error-analysis notes

- At size 500, DistilBERT + EDA averages 90.33 fewer false positives and 43.33 more false negatives than the baseline across seeds. At size 1,000, it averages 47.00 more false positives and 65.67 fewer false negatives. Aggregate gains can mask a reversal in which class benefits.
- The augmentation sample comes from the team's curated example CSVs. Tags identify sentence- or phrase-level changes such as a critique turning into praise, a changed actor name, or a dropped plot detail. A local polarity flip can coexist with the original review-level stance. These selected examples cannot estimate population error rates.
- The test sample uses size 500 and seed 0. For each model, it covers EDA vs. baseline and NLPaug vs. duplication, with one fixed and one broken case for each true label per contrast. The IDs were sampled from reviews between 25 and 130 words without repeated IDs. Mixed sentiment, sarcasm and praise aimed at another film show up in the sample. The tags describe text patterns rather than why a model made its decision.
- The text review is AI-assisted and has no independent human verification. Use the cited record or review ID to check an annotation against the original text.

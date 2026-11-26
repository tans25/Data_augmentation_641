# DATA641 Project Plan: Data Augmentation for Low-Resource Sentiment Classification

Team: Tanaya Joshi, Mridhula Senthilkumar, Anjali Singh, Anjali Dumbre
Assumed deadline: Tue Dec 1 (adjust if different). Plan starts Thu Nov 26.

## Roles

| Role | Owns | Suggested person |
|---|---|---|
| **A: Data and classical baseline** | Repo, splits, shared code, TF-IDF + LR runs (RQ1) | Tanaya |
| **B: Augmentation** | EDA, back-translation, nlpaug | TBD |
| **C: DistilBERT** | Colab fine-tuning runs (RQ2) | TBD |
| **D: Analysis and writing** | Metrics, CIs, error analysis, report (RQ3) | TBD |

## Shared contract (A publishes this first)

- Test set: `data/test.csv`, about 5,000 balanced reviews sampled from the official IMDb test split. Never modified.
- Training splits: `data/splits/{size}_{seed}.csv`, size in {500, 1000}, seed in {0, 1, 2}. Columns: `id, text, label`.
- Augmented data: `data/aug/{method}_{size}_{seed}.csv`. Same columns plus `source_id`. Method in {eda, bt, nlpaug}. Augmentation applies to training data only.
- Predictions: `results/{model}_{method}_{size}_{seed}.csv`. Columns: `id, y_true, y_pred, prob`. Model in {lr, distilbert}; method `none` for baselines.
- Final training set for any augmented run = original split + its augmented file.
- Agree one augmentation multiplier (copies per review, e.g. 1x or 4x) and use it for every method.
- Fixed hyperparameters, set once and never tuned on the test set. DistilBERT: fixed epochs, no early stopping, no validation split.

---

## Order of work (whole team)

1. **Today, first 2 hours:** A sets up the repo, splits, contract. Everyone else reads the proposal and sets up their environment (see per-role Step 0).
2. **Today to Fri 11/27:** B produces EDA files. A produces baseline. C gets DistilBERT running on one split. D drafts the report skeleton.
3. **Fri to Sat 11/28:** A and C run EDA experiments. B moves to back-translation.
4. **Sat to Sun 11/29:** Remaining methods run (back-translation, then nlpaug if time). D builds tables and plots from whatever results exist.
5. **Mon 11/30:** D finishes error analysis and RQ3. Everyone fills in and reviews their own report section. Code freeze at end of day.
6. **Tue 12/1:** Final read-through and submission. Buffer only.

**Core:** baseline + EDA on LR and DistilBERT (answers RQ1 and RQ2).
**Stretch (drop in this order if behind):** nlpaug first, then back-translation.
Drop "extend to other NLP tasks" from the report; it does not fit the timeline.

---

## A: Data and classical baseline

**Step 0 (now):** Create the GitHub repo and add the team. Layout: `data/splits/`, `data/aug/`, `results/`, `src/`, `notebooks/`, `README.md`, `requirements.txt`, `.gitignore`. Pin library versions.

1. Load IMDb from Hugging Face (`stanfordnlp/imdb`), official train and test splits.
2. Sample about 5,000 balanced reviews from the test split with a fixed seed. Save `data/test.csv`.
3. Create 6 class-balanced training splits (sizes 500 and 1000, seeds 0, 1, 2) from the official train split only. Verify no overlap with the test set.
4. Write the file contract (above) into the README. **Push and message the group.**
5. Write `src/` shared code:
   - `clean_text()`: strip HTML tags such as `<br />`, normalize whitespace. Keep case and punctuation in saved CSVs.
   - `evaluate()`: accuracy, macro precision/recall/F1, confusion matrix, AUC-ROC.
   - `run_lr(size, seed, method)`: load split (plus augmented file if method is not `none`), TF-IDF + Logistic Regression, write predictions file. Hyperparameters fixed once (e.g. unigrams + bigrams, `min_df=2`, `C=1`).
6. Settle with B: augmentation multiplier. Settle with C: DistilBERT epochs and learning rate.
7. Run LR baseline: 2 sizes x 3 seeds = 6 runs. Check accuracy is roughly 80-85%; if far off, look for a split or label bug.
8. When B delivers EDA files, run LR with `method="eda"` on the same 6 combinations. Push results.
9. Repeat for back-translation and nlpaug as B delivers them.
10. Finish the README (how to rerun everything). Send D the list of results files.

## B: Augmentation

**Step 0:** Clone the repo, install `nltk` (WordNet, punkt) and, later, `transformers` and `nlpaug`. Wait for A's splits (or test on any 500 reviews meanwhile).

1. Implement EDA (synonym replacement, random insertion, random swap, random deletion) with NLTK WordNet. Use a fixed random seed.
2. Generate `data/aug/eda_{size}_{seed}.csv` for all 6 splits, using the agreed multiplier. Keep `source_id` pointing to the original review. Augment training reviews only.
3. Spot-check 20 augmented reviews for sanity, and save a few before/after examples for D. **Push and tell A and C.** This is the highest priority deliverable.
4. Implement back-translation (MarianMT English to French to English). Test on a few reviews first, since it is slow and long reviews need chunking or truncation. Generate `bt_{size}_{seed}.csv`. Use a GPU (Colab) if needed.
5. Stretch: nlpaug contextual substitution, `nlpaug_{size}_{seed}.csv`.
6. After each method, save 10-20 example pairs (original vs augmented) to `results/aug_examples_{method}.csv` for D's error analysis.
7. Write your report section: how each augmentation works, parameters, multiplier, runtime.

## C: DistilBERT

**Step 0:** Clone the repo, set up a Colab notebook with GPU runtime (T4). Install `transformers`, `datasets`, `torch`. Write results to Drive or push to GitHub often, because Colab sessions can disconnect.

1. Write a fine-tuning function for `distilbert-base-uncased`: binary classification head, max length (e.g. 256), batch size, learning rate, fixed epochs (agree with A, e.g. 3), fixed seed. No validation split.
2. Test it on one split (e.g. 500, seed 0) and confirm it trains and produces sensible accuracy (about 85-89% expected).
3. Make it write predictions in the contract format: `results/distilbert_{method}_{size}_{seed}.csv` with `id, y_true, y_pred, prob`.
4. Run the baseline: 6 runs (`method=none`). Push results.
5. When B delivers EDA files, run `method=eda` on the same 6 combinations (training data = original + augmented). Push results.
6. Run back-translation and nlpaug as B delivers them, if time allows.
7. Record training time and GPU settings per run for the report.
8. Write your report section: model setup, hyperparameters, results summary for RQ2.

## D: Analysis and writing

**Step 0:** Clone the repo. Read the Mayaleh & Mayaleh (2026) paper closely, because RQ3 compares against it.

1. Draft the report skeleton today: introduction/motivation, research questions, dataset, methods, evaluation, results, error analysis, discussion, limitations. Reuse text from the proposal (sections 1, 2, 3, 5).
2. Write analysis code (as soon as A's `evaluate()` and baseline predictions exist):
   - Mean ± SD across seeds for each model, method and size.
   - Bootstrap 95% confidence intervals on the test set.
   - Confusion matrices (which error type does augmentation change).
   - Summary table in the format of proposal section 6 (baseline, + EDA, paper reference).
   - Bar charts of accuracy and F1 by method, with error bars.
3. Rerun this code as new results files arrive, so tables and plots are ready by Sunday.
4. Error analysis (Sunday to Monday): read 20-30 augmented sentences from B's examples, tag failures (semantic drift, flipped polarity, broken grammar). Read a sample of misclassified test reviews and see what augmentation fixed or broke.
5. Write RQ3: do results agree with the paper (LR gains, BERT 89.2% baseline to 97.1% with nlpaug), and where do they differ. Remember absolute numbers differ because of the 10-20x smaller training set; compare direction and relative gain.
6. Collect each member's section, unify style, check numbers against tables, fix citations.
7. Write limitations (small subsets, few seeds, DistilBERT vs BERT, limited compute) and conclusion.

---

## Checkpoints

- **Thu 11/26 evening:** A has pushed splits, test set, contract. Everyone has the repo cloned and the environment running.
- **Fri 11/27:** EDA files exist. LR baseline done. DistilBERT runs on one split.
- **Sat 11/28:** EDA runs complete for LR and DistilBERT. Core results exist.
- **Sun 11/29:** All stretch methods that will happen are done. Tables and plots built.
- **Mon 11/30:** All report sections written. Code freeze.
- **Tue 12/1:** Submit.

If a checkpoint slips by a day, cut stretch methods, not the core experiments or the writing time.

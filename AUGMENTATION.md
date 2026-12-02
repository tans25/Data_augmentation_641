
# Data Augmentation Methodology

## 1. Overview

This project investigates three text augmentation techniques and two additional experimental variants for binary sentiment classification:

- Original Easy Data Augmentation (EDA)
- Strong EDA with additional quality controls
- Back-translation
- Contextual word substitution using BERT and nlpaug
- Cleaned contextual augmentation

Augmentation is performed exclusively on the provided training splits. The fixed test dataset remains unchanged.

Each augmentation dataset contains one augmented review per original training review, maintaining the original class distribution.

The original augmentation datasets are preserved to support reproducible comparisons with the additional experimental variants.

## 2. Dataset Configuration

Two training dataset sizes and three random seeds are used:

| Training Size | Seeds | Augmented Reviews per Variant |
|---|---|---:|
| 500 | 0, 1, 2 | 1,500 |
| 1000 | 0, 1, 2 | 3,000 |
| Total | | 4,500 |

Each variant contains 2,250 positive and 2,250 negative reviews across six splits.

The repository contains 30 augmented dataset files with 22,500 records across five experimental variants. These include 4,500 cleaned versions of previously generated contextual reviews.

## 3. Original Easy Data Augmentation

EDA generates lexical variations using four operations:

- Synonym replacement
- Random insertion
- Random swap
- Random deletion

### Configuration

- Synonym resource: NLTK WordNet
- Augmentation strength (alpha): 0.05
- Augmentation multiplier: 1
- Random seeds: 0, 1, 2
- Approximately balanced operation assignment within each class
- One operation type per review
- Negation protection
- Retry mechanism for unchanged outputs

### Implementation

`src/eda.py`

### Output

`data/aug/eda_{size}_{seed}.csv`

### Validation Results

- Total augmented reviews: 4,500
- Average normalized word-level edit rate: 4.28%
- Missing values: 0
- Duplicate IDs within splits: 0
- Duplicate texts within splits: 0
- Label mismatches: 0
- Unchanged reviews: 0
- Exact test text overlap: 0

The original EDA datasets remain unchanged.

## 4. Strong EDA

Strong EDA investigates whether increased lexical diversity and additional word-selection constraints improve downstream classification performance.

### Configuration

- Augmentation strength (alpha): 0.20
- Augmentation multiplier: 1
- Random seeds: 0, 1, 2
- Multiple operation types per review
- Shared edit budget across operations
- Stopword protection
- Negation protection
- Selected sentiment-bearing word protection
- Part-of-speech-aware synonym selection
- WordNet lemma frequency filtering
- Restricted synonym insertion
- Local same-POS word swaps
- Deletion restricted to eligible adjectives and adverbs
- Retry mechanism for unchanged and duplicate outputs

The edit budget is calculated using the number of alphabetic words and capped by the number of eligible words.

### Operation Budget Allocation

| Operation | Target Allocation |
|---|---:|
| Synonym replacement | 40% |
| Random insertion | 20% |
| Random swap | 20% |
| Random deletion | 20% |

Actual operation usage depends on word eligibility and available synonyms.

### Implementation

`src/eda_strong.py`

`src/validate_eda_strong.py`

### Output

`data/aug/eda_strong_{size}_{seed}.csv`

### Validation Results

| Dataset | Rows | Original EDA Edit Rate (%) | Strong EDA Edit Rate (%) |
|---|---:|---:|---:|
| 500_0 | 500 | 4.28 | 11.51 |
| 500_1 | 500 | 4.29 | 11.67 |
| 500_2 | 500 | 4.30 | 11.40 |
| 1000_0 | 1000 | 4.25 | 11.48 |
| 1000_1 | 1000 | 4.26 | 11.49 |
| 1000_2 | 1000 | 4.31 | 11.34 |

Overall results:

- Total augmented reviews: 4,500
- Average original EDA edit rate: 4.28%
- Average strong EDA edit rate: 11.46%
- Relative increase in lexical edit rate: approximately 2.68 times
- Reviews with higher edit rates than original EDA: 98.53%
- Average normalized word count retention: 96.81%
- Maximum observed lexical edit rate: 20%
- Reviews below 70% word count retention: 0
- Missing values: 0
- Duplicate IDs within splits: 0
- Duplicate texts within splits: 0
- Label mismatches: 0
- Unchanged reviews: 0
- Normalized test text overlap: 0
- Generation runtime: approximately 199.93 seconds

### Operation Usage

| Operation | Reviews Using Operation |
|---|---:|
| Synonym replacement | 4,499 |
| Random insertion | 2,484 |
| Random swap | 3,864 |
| Random deletion | 4,491 |

| Operation Types per Review | Number of Reviews |
|---|---:|
| 1 | 9 |
| 2 | 411 |
| 3 | 1,813 |
| 4 | 2,267 |

Approximately 99.80% of reviews contain multiple operation types.

The strong EDA variant changes augmentation strength and word-selection constraints simultaneously. Therefore, it is a combined experimental variant rather than an isolated alpha-only ablation.

Higher lexical diversity does not guarantee improved semantic quality or classification performance.

## 5. Back-Translation

Back-translation generates paraphrases by translating English reviews into French and subsequently translating them back into English.

### Models

- Helsinki-NLP/opus-mt-en-fr
- Helsinki-NLP/opus-mt-fr-en

### Configuration

- Translation framework: Hugging Face Transformers
- Model architecture: MarianMT
- Translation direction: English to French to English
- Beam size: 4
- Sampling: Disabled
- Maximum translation sequence length: 512 tokens
- Input chunk size: Approximately 100 tokens
- Translation batch size: 16
- Checkpoint interval: 50 reviews
- Augmentation multiplier: 1

Long reviews are divided into smaller chunks to reduce truncation risk. Adaptive retry mechanisms and repetition-controlled decoding are used for problematic translations.

### Implementation

`src/back_translation.py`

`notebooks/back_translation.ipynb`

### Output

`data/aug/bt_{size}_{seed}.csv`

### Validation Results

- Total augmented reviews: 4,500
- Missing values: 0
- Duplicate IDs within splits: 0
- Duplicate texts within splits: 0
- Label mismatches: 0
- Unchanged reviews: 0
- Exact test text overlap: 0
- Average word count retention: Approximately 95.20%
- Reviews below 70% word count retention: 34

### Low-Retention Quality Flags

Reviews with word count retention below 70% are flagged as potential information-loss cases.

| Dataset | Flagged Reviews |
|---|---:|
| bt_500_0 | 3 |
| bt_500_1 | 5 |
| bt_500_2 | 5 |
| bt_1000_0 | 4 |
| bt_1000_1 | 9 |
| bt_1000_2 | 8 |
| Total | 34 |

- Flagged proportion: Approximately 0.76%
- Flagged negative reviews: 12
- Flagged positive reviews: 22
- Minimum retention: 54.17%
- Average retention among flagged reviews: 65.71%

The selected approach is to retain and flag these reviews rather than replace them with original text. This preserves the augmentation ratio and avoids introducing duplicate original reviews.

The original back-translation datasets remain unchanged.

Quality flags are stored in:

`results/bt_quality_flags.csv`

Implementation:

`src/flag_bt_quality.py`

Low retention is a screening indicator and does not independently establish semantic failure.

## 6. Contextual Augmentation

Contextual augmentation uses a pretrained masked language model to substitute words based on their surrounding context.

Unlike WordNet-based EDA, this method selects replacement words using contextual language representations.

### Configuration

- Library: nlpaug 1.1.11
- Model: bert-base-uncased
- Transformers version: 4.57.1
- Operation: Contextual word substitution
- Augmentation probability: 0.03
- Minimum substitutions per chunk: 1
- Maximum substitutions per chunk: 5
- Primary chunk size: 200 tokens
- Adaptive fallback chunk sizes: 100 and 50 tokens
- Protected vocabulary: 322 words
- Checkpoint interval: 50 reviews
- Augmentation multiplier: 1

English stopwords and negation terms are protected to reduce sentiment distortion. Additional filtering is applied to reduce substitutions involving numbers, punctuation and capitalized words.

### Quality Controls

- Empty augmented outputs are rejected.
- Outputs containing unknown tokens are rejected.
- Outputs without lexical changes are rejected.
- Normalized word count retention must remain between 85% and 125%.
- Problematic chunks are retried.
- Original chunks may be retained when valid substitutions cannot be generated.
- Each accepted review must contain at least one lexical change.

Word-level Levenshtein edit distance is used to measure lexical changes.

### Implementation

`src/contextual_augmentation.py`

`notebooks/contextual_augmentation.ipynb`

### Output

`data/aug/nlpaug_{size}_{seed}.csv`

### Validation Results

| Dataset | Rows | Average Change (%) | Maximum Change (%) |
|---|---:|---:|---:|
| nlpaug_500_0 | 500 | 3.68 | 9.86 |
| nlpaug_500_1 | 500 | 3.68 | 8.79 |
| nlpaug_500_2 | 500 | 3.66 | 6.38 |
| nlpaug_1000_0 | 1000 | 3.69 | 9.86 |
| nlpaug_1000_1 | 1000 | 3.74 | 8.79 |
| nlpaug_1000_2 | 1000 | 3.67 | 8.43 |

Overall results:

- Total augmented reviews: 4,500
- Average lexical change rate: Approximately 3.69%
- Average normalized word count retention: Approximately 100%
- Missing values: 0
- Duplicate IDs within splits: 0
- Duplicate texts within splits: 0
- Label mismatches: 0
- Unknown tokens: 0
- Unchanged reviews: 0
- Exact test text overlap: 0
- Reviews exceeding 10% lexical changes: 0
- Word count retention violations: 0

## 7. Cleaned Contextual Augmentation

The original contextual augmentation outputs contain formatting artifacts associated with the uncased BERT model and tokenization.

A deterministic postprocessing procedure is applied to improve readability while preserving the existing normalized lexical sequences.

### Cleanup Operations

- Restore capitalization using aligned original and augmented tokens.
- Restore capitalization of matching names, acronyms and titles.
- Capitalize sentence beginnings and standalone first-person pronouns.
- Recombine separated contraction components.
- Remove unnecessary spaces around punctuation.
- Normalize spacing around brackets and quotation marks.
- Recombine separated hyphens.
- Normalize repeated whitespace.

The cleanup procedure does not regenerate contextual substitutions or attempt to correct semantic errors.

### Lexical Preservation

Normalized word sequences are compared before and after cleanup.

If a cleanup operation changes the normalized word sequence, the original augmented text is retained.

### Implementation

`src/clean_nlpaug.py`

`src/validate_nlpaug_clean.py`

### Output

`data/aug/nlpaug_clean_{size}_{seed}.csv`

Cleaned datasets receive distinct augmented review IDs while preserving source IDs and sentiment labels.

### Validation Results

| Dataset | Rows | Formatting Modified | Lexical Mismatches |
|---|---:|---:|---:|
| nlpaug_clean_500_0 | 500 | 500 | 0 |
| nlpaug_clean_500_1 | 500 | 500 | 0 |
| nlpaug_clean_500_2 | 500 | 500 | 0 |
| nlpaug_clean_1000_0 | 1000 | 1000 | 0 |
| nlpaug_clean_1000_1 | 1000 | 1000 | 0 |
| nlpaug_clean_1000_2 | 1000 | 1000 | 0 |
| Total | 4500 | 4500 | 0 |

Overall results:

- Formatting modification coverage: 100%
- Lexical mismatch fallbacks: 0
- Missing values: 0
- Duplicate IDs within splits: 0
- Duplicate normalized texts within splits: 0
- Empty texts: 0
- Label mismatches: 0
- Unchanged normalized reviews relative to original training text: 0
- Normalized original text overlap: 0
- Normalized test text overlap: 0
- Cleanup runtime: Approximately 9.65 seconds

The original contextual augmentation datasets remain unchanged.

Capitalization restoration and detokenization are heuristic. Some malformed contractions, incorrect substitutions and punctuation artifacts may remain.

## 8. Dataset Structure

All augmented datasets follow the same schema:

| Column | Description |
|---|---|
| id | Unique augmented review identifier |
| text | Augmented review text |
| label | Original binary sentiment label |
| source_id | Identifier of the original training review |

Label definitions:

- 0: Negative sentiment
- 1: Positive sentiment

Each augmented dataset contains only augmented reviews. Original reviews are stored separately in `data/splits/`.

For augmented training experiments, combine the corresponding original dataset with one augmentation variant.

For example:

- Original training split: `data/splits/500_0.csv`
- Augmented split: `data/aug/eda_strong_500_0.csv`
- Combined training size: 1,000 reviews

Original and cleaned contextual augmentation should be evaluated as separate experimental variants rather than combined into the same training dataset.

The fixed test dataset must not be augmented.

## 9. Overall Dataset Summary

| Variant | Files | Negative | Positive | Total |
|---|---:|---:|---:|---:|
| Original EDA | 6 | 2250 | 2250 | 4500 |
| Strong EDA | 6 | 2250 | 2250 | 4500 |
| Back-translation | 6 | 2250 | 2250 | 4500 |
| Contextual augmentation | 6 | 2250 | 2250 | 4500 |
| Cleaned contextual augmentation | 6 | 2250 | 2250 | 4500 |
| Total | 30 | 11250 | 11250 | 22500 |

These counts represent stored records across experimental splits and variants, not necessarily distinct original reviews or unique lexical augmentations.

## 10. Supporting Analysis Files

The following files are available in `results/`:

| File | Description |
|---|---|
| aug_examples_eda.csv | 20 original EDA examples covering four operations |
| eda_strong_validation_summary.csv | Strong EDA validation and edit-rate metrics |
| aug_examples_eda_strong.csv | 20 strong EDA examples |
| aug_examples_eda_strong_review.csv | Strong EDA examples with preliminary quality notes |
| aug_examples_bt.csv | 24 original back-translation examples |
| bt_validation_summary.csv | Back-translation validation metrics |
| bt_low_retention.csv | 34 low-retention back-translation examples |
| bt_quality_flags.csv | Quality flags and retention decisions |
| aug_examples_bt_review.csv | 20 back-translation error analysis examples |
| aug_examples_nlpaug.csv | 24 original contextual augmentation examples |
| nlpaug_validation_summary.csv | Original contextual validation metrics |
| nlpaug_high_changes.csv | 18 contextual examples with relatively high lexical changes |
| nlpaug_cleanup_summary.csv | Formatting cleanup statistics |
| nlpaug_clean_validation_summary.csv | Cleaned contextual validation metrics |
| aug_examples_nlpaug_clean.csv | 20 examples with original, augmented and cleaned text |

### Recommended Error Analysis Files

| Method | File | Examples |
|---|---|---:|
| Original EDA | aug_examples_eda.csv | 20 |
| Strong EDA | aug_examples_eda_strong_review.csv | 20 |
| Back-translation | aug_examples_bt_review.csv | 20 |
| Cleaned contextual augmentation | aug_examples_nlpaug_clean.csv | 20 |

The selected examples include random samples, high-edit cases, low-retention cases and identified quality issues.

These files support qualitative analysis of:

- Semantic drift
- Grammatical distortion
- Incorrect synonym selection
- Named entity substitution
- Potential sentiment distortion
- Information loss
- Tokenization and formatting artifacts

Preliminary quality notes are AI-assisted observations and require independent human verification. Selected failure examples are not representative estimates of overall failure rates.

## 11. Reproduction Instructions

Install project dependencies:

```bash
pip install -r requirements.txt
```

Download the required NLTK resources:

```bash
python -m nltk.downloader punkt punkt_tab wordnet omw-1.4 stopwords averaged_perceptron_tagger_eng
```

Generate original EDA datasets:

```bash
python src/eda.py
```

Generate and validate strong EDA datasets:

```bash
python src/eda_strong.py
python src/validate_eda_strong.py
python src/prepare_eda_examples.py
```

Generate back-translation datasets:

```bash
python src/back_translation.py
```

Prepare back-translation quality flags and review examples:

```bash
python src/flag_bt_quality.py
python src/prepare_bt_examples.py
```

Generate contextual augmentation datasets:

```bash
python src/contextual_augmentation.py
```

Generate a specific contextual augmentation split:

```bash
python src/contextual_augmentation.py --size 500 --seed 0
```

Generate and validate cleaned contextual augmentation datasets:

```bash
python src/clean_nlpaug.py
python src/validate_nlpaug_clean.py
```

GPU acceleration is recommended for back-translation and contextual augmentation.

Strong EDA generation, contextual cleanup and their validation procedures have been executed successfully on a CPU environment.

The model-based scripts support checkpoint recovery. Existing completed output files should be preserved unless regeneration is explicitly intended.

The standalone model-based generation scripts have passed syntax checks but have not been independently executed end-to-end after conversion from Colab.

## 12. Downstream Experimental Evaluation

The following experimental conditions are available for TF-IDF logistic regression and DistilBERT:

- Original training data only
- Original training data plus original EDA
- Original training data plus strong EDA
- Original training data plus back-translation
- Original training data plus contextual augmentation
- Original training data plus cleaned contextual augmentation

All experiments should use the corresponding training size, seed and fixed test dataset.

The additional strong EDA and cleaned contextual augmentation variants require downstream model training and evaluation.

Existing back-translation results remain applicable if the original training and evaluation configuration is unchanged because the quality-flagging procedure does not modify the datasets.

## 13. Limitations

- Augmentation can introduce semantic drift, grammatical errors and changes to named entities.
- Stopword, negation and sentiment-word protection reduce but do not eliminate sentiment distortion.
- POS matching and WordNet frequency filtering do not guarantee correct contextual synonym selection.
- Strong EDA may introduce additional grammatical noise and information loss.
- Strong EDA changes both augmentation strength and quality controls, preventing isolated attribution of performance differences to alpha.
- Original sentiment labels are inherited rather than independently assigned to each augmented review.
- Word count retention and lexical edit distance do not guarantee semantic equivalence.
- Low-retention back-translation reviews remain included in training.
- Contextual cleanup improves formatting but does not correct semantic substitutions.
- Some malformed contractions and punctuation artifacts remain after cleanup.
- Capitalization restoration is limited by token alignment and may not correctly capitalize newly substituted named entities.
- The effect of formatting restoration may depend on downstream tokenizer and preprocessing configurations.
- Preliminary qualitative inspection was AI-assisted and does not constitute independent human annotation.
- Quality notes associated with repeated source IDs require verification against individual split-specific outputs.
- Exact and normalized text overlap checks do not rule out near-duplicate or semantic overlap.
- Adaptive fallback procedures were refined during initial dataset generation. Consequently, the final model-based scripts may not exactly reproduce every previously generated record.
- Contextual augmentation may preserve problematic chunks while augmenting other portions of a review.
- Transformers 4.57.1 is used for nlpaug compatibility. Back-translation has not been independently retested with this pinned version.
- Exact dependency versions from the original back-translation GPU environment were not fully recovered.
- Augmentation strengths and the 1:1 augmentation ratio are experimental design choices rather than empirically optimized parameters.
- The effect of the additional variants on classification performance has not yet been established.

## 14. Conclusion

Three augmentation techniques and two additional experimental variants have been prepared, resulting in 30 augmented dataset files containing 22,500 stored records.

Strong EDA increases the average normalized lexical edit rate from approximately 4.28% to 11.46%.

Back-translation quality flagging identifies 34 potential information-loss cases without modifying the existing training datasets.

Contextual augmentation cleanup modifies the formatting of all 4,500 reviews while preserving their normalized lexical sequences.

All additional datasets satisfy the reported structural validation checks and preserve the original class distributions.

The original augmentation datasets remain unchanged.

The datasets and supporting quality analysis files are prepared for downstream classification experiments and independent qualitative evaluation.

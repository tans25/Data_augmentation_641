# Data Augmentation Methodology

## 1. Overview

This component investigates three text augmentation techniques for binary sentiment classification:

- Easy Data Augmentation (EDA)
- Back-translation
- Contextual word substitution using BERT and nlpaug

Augmentation is performed exclusively on the provided training splits. The fixed test dataset remains unchanged.

Each original training review produces one augmented review, maintaining the original class distribution.

## 2. Dataset Configuration

Two training dataset sizes and three random seeds are used:

| Training Size | Seeds | Augmented Reviews per Technique |
|---|---|---:|
| 500 | 0, 1, 2 | 1,500 |
| 1000 | 0, 1, 2 | 3,000 |
| Total | | 4,500 |

Across the three augmentation techniques, 13,500 augmented reviews are generated.

Each technique produces 2,250 positive and 2,250 negative reviews across the six splits.

## 3. Easy Data Augmentation (EDA)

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
- Negation protection
- Retry mechanism for unchanged outputs

A modified EDA implementation is used to limit excessive changes and reduce potential sentiment distortion.

### Implementation

`src/eda.py`

### Output

`data/aug/eda_{size}_{seed}.csv`

### Validation Results

- Total augmented reviews: 4,500
- Missing values: 0
- Duplicate IDs within splits: 0
- Duplicate texts within splits: 0
- Label mismatches: 0
- Unchanged reviews: 0
- Exact test text overlap: 0

## 4. Back-Translation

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

Low-retention reviews are retained and provided separately for qualitative inspection.

## 5. Contextual Augmentation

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

## 6. Dataset Structure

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

Each augmented dataset contains only newly generated reviews. Original reviews are stored separately in `data/splits/`.

For augmented training experiments, combine the corresponding original and augmented datasets.

For example:

- Original training split: `data/splits/500_0.csv`
- Augmented split: `data/aug/nlpaug_500_0.csv`
- Combined training size: 1,000 reviews

The fixed test dataset must not be augmented.

## 7. Overall Dataset Summary

| Technique | Files | Negative | Positive | Total |
|---|---:|---:|---:|---:|
| EDA | 6 | 2250 | 2250 | 4500 |
| Back-translation | 6 | 2250 | 2250 | 4500 |
| Contextual augmentation | 6 | 2250 | 2250 | 4500 |
| Total | 18 | 6750 | 6750 | 13500 |

These counts represent generated records across experimental splits, not necessarily distinct original reviews across all splits.

## 8. Supporting Analysis Files

The following files are available in `results/`:

| File | Description |
|---|---|
| aug_examples_eda.csv | 20 EDA examples covering the four operations |
| aug_examples_bt.csv | 24 balanced back-translation examples |
| bt_validation_summary.csv | Validation metrics for six back-translation datasets |
| bt_low_retention.csv | 34 low-retention back-translation examples |
| aug_examples_nlpaug.csv | 24 balanced contextual augmentation examples |
| nlpaug_validation_summary.csv | Validation metrics for six contextual datasets |
| nlpaug_high_changes.csv | 18 contextual examples with relatively high lexical changes |

These files support subsequent qualitative analysis of semantic drift, grammatical changes and potential sentiment distortion.

## 9. Reproduction Instructions

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Generate EDA datasets:

```bash
python src/eda.py
```

Generate back-translation datasets:

```bash
python src/back_translation.py
```

Generate contextual augmentation datasets:

```bash
python src/contextual_augmentation.py
```

Generate a specific contextual augmentation split:

```bash
python src/contextual_augmentation.py --size 500 --seed 0
```

GPU acceleration is recommended for back-translation and contextual augmentation.

The model-based scripts support checkpoint recovery. Existing completed output files should be preserved unless regeneration is explicitly intended.

The standalone model-based scripts have passed syntax checks but have not been independently executed end-to-end after conversion from Colab.

## 10. Limitations

- Augmentation can introduce semantic drift, grammatical errors and changes to named entities.
- Negation protection reduces but does not eliminate the possibility of sentiment distortion.
- Original sentiment labels are inherited rather than independently assigned to each augmented review.
- Word count retention and lexical edit distance do not guarantee semantic equivalence.
- Preliminary qualitative inspection was AI-assisted and does not constitute independent human annotation.
- Exact-match overlap checks do not rule out near-duplicate or semantic overlap.
- Adaptive fallback procedures were refined during dataset generation. Consequently, the final scripts may not exactly reproduce every previously generated record.
- Contextual augmentation may preserve problematic chunks while augmenting other portions of a review.
- The uncased BERT model may alter capitalization and punctuation formatting.
- Transformers 4.57.1 is used for nlpaug compatibility. Back-translation has not been independently retested with this pinned version.
- Exact dependency versions from the original back-translation GPU environment were not fully recovered.
- Augmentation strengths and the 1:1 augmentation ratio are experimental design choices rather than empirically optimized parameters.
- The effect of augmentation on classification performance must be established through downstream model evaluation.

## 11. Conclusion

All three augmentation techniques have been implemented, and 18 augmented datasets containing 13,500 generated reviews have been produced.

The generated datasets satisfy the reported structural validation checks and preserve the original class distributions.

The datasets are prepared for downstream TF-IDF logistic regression and DistilBERT experiments, subject to further qualitative and model-performance evaluation.

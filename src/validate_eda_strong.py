import pandas as pd
from pathlib import Path
from rapidfuzz.distance import Levenshtein
from eda_strong import normalize_words


test = pd.read_csv("data/test.csv")

test_texts = {
    tuple(normalize_words(text))
    for text in test["text"]
}

summary = []
all_examples = []

for size in [500, 1000]:
    for seed in [0, 1, 2]:

        original = pd.read_csv(
            f"data/splits/{size}_{seed}.csv"
        )

        weak = pd.read_csv(
            f"data/aug/eda_{size}_{seed}.csv"
        )

        strong = pd.read_csv(
            f"data/aug/eda_strong_{size}_{seed}.csv"
        )

        assert list(strong.columns) == [
            "id", "text", "label", "source_id"
        ]

        assert len(strong) == len(original) == size
        assert strong.isna().sum().sum() == 0
        assert strong["id"].is_unique
        assert strong["source_id"].is_unique
        assert set(strong["source_id"]) == set(original["id"])

        assert (
            strong["label"].value_counts().to_dict()
            == original["label"].value_counts().to_dict()
        )

        merged = strong.merge(
            original[["id", "text", "label"]],
            left_on="source_id",
            right_on="id",
            suffixes=("_strong", "_original"),
            validate="one_to_one"
        )

        merged = merged.merge(
            weak[["source_id", "text"]].rename(
                columns={"text": "text_weak"}
            ),
            on="source_id",
            validate="one_to_one"
        )

        label_mismatches = (
            merged["label_strong"]
            != merged["label_original"]
        ).sum()

        original_tokens = merged["text_original"].apply(
            normalize_words
        )

        weak_tokens = merged["text_weak"].apply(
            normalize_words
        )

        strong_tokens = merged["text_strong"].apply(
            normalize_words
        )

        original_set = {
            tuple(tokens) for tokens in original_tokens
        }

        strong_normalized = strong_tokens.apply(tuple)

        duplicates = strong_normalized.duplicated().sum()

        unchanged = sum(
            a == b
            for a, b in zip(original_tokens, strong_tokens)
        )

        original_overlap = sum(
            tokens in original_set
            for tokens in strong_normalized
        )

        test_overlap = sum(
            tokens in test_texts
            for tokens in strong_normalized
        )

        empty = sum(
            len(tokens) == 0
            for tokens in strong_tokens
        )

        merged["weak_edit_rate"] = [
            100 * Levenshtein.distance(a, b) / max(len(a), 1)
            for a, b in zip(original_tokens, weak_tokens)
        ]

        merged["strong_edit_rate"] = [
            100 * Levenshtein.distance(a, b) / max(len(a), 1)
            for a, b in zip(original_tokens, strong_tokens)
        ]

        merged["retention_ratio"] = [
            len(b) / max(len(a), 1)
            for a, b in zip(original_tokens, strong_tokens)
        ]

        stronger_count = (
            merged["strong_edit_rate"]
            > merged["weak_edit_rate"]
        ).sum()

        weak_mean = merged["weak_edit_rate"].mean()
        strong_mean = merged["strong_edit_rate"].mean()

        result = {
            "dataset": f"eda_strong_{size}_{seed}",
            "expected_rows": size,
            "actual_rows": len(strong),
            "label_0": int((strong["label"] == 0).sum()),
            "label_1": int((strong["label"] == 1).sum()),
            "missing_values": int(strong.isna().sum().sum()),
            "duplicate_ids": int(strong["id"].duplicated().sum()),
            "duplicate_texts": int(duplicates),
            "matched_source_ids": len(merged),
            "label_mismatches": int(label_mismatches),
            "unchanged": int(unchanged),
            "original_overlap": int(original_overlap),
            "test_overlap": int(test_overlap),
            "empty_texts": int(empty),
            "weak_avg_edit_rate": weak_mean,
            "strong_avg_edit_rate": strong_mean,
            "stronger_review_count": int(stronger_count),
            "stronger_review_percentage": 100 * stronger_count / size,
            "avg_retention_ratio": merged["retention_ratio"].mean(),
            "min_retention_ratio": merged["retention_ratio"].min(),
            "max_retention_ratio": merged["retention_ratio"].max(),
            "low_retention_count": int(
                (merged["retention_ratio"] < 0.70).sum()
            ),
            "max_edit_rate": merged["strong_edit_rate"].max()
        }

        summary.append(result)

        merged["size"] = size
        merged["seed"] = seed
        merged["technique"] = "eda_strong"

        all_examples.append(merged)

        print(f"\nDataset: eda_strong_{size}_{seed}")

        for key, value in result.items():
            if isinstance(value, float):
                value = round(value, 4)

            print(f"{key}: {value}")

        assert label_mismatches == 0
        assert duplicates == 0
        assert unchanged == 0
        assert original_overlap == 0
        assert test_overlap == 0
        assert empty == 0

        print("Structural validation: PASSED")


summary_df = pd.DataFrame(summary)
examples = pd.concat(all_examples, ignore_index=True)

Path("results").mkdir(exist_ok=True)

summary_df.to_csv(
    "results/eda_strong_validation_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("OVERALL STRONG EDA SUMMARY")
print("=" * 70)

print("Total rows:", len(examples))

print(
    "Original EDA average edit rate:",
    round(examples["weak_edit_rate"].mean(), 4),
    "%"
)

print(
    "Strong EDA average edit rate:",
    round(examples["strong_edit_rate"].mean(), 4),
    "%"
)

print(
    "Relative augmentation strength:",
    round(
        examples["strong_edit_rate"].mean()
        / examples["weak_edit_rate"].mean(),
        4
    ),
    "x"
)

print(
    "Reviews stronger than original EDA:",
    round(
        100 * (
            examples["strong_edit_rate"]
            > examples["weak_edit_rate"]
        ).mean(),
        4
    ),
    "%"
)

print(
    "Average word retention:",
    round(examples["retention_ratio"].mean(), 4)
)

print(
    "Low retention reviews:",
    int((examples["retention_ratio"] < 0.70).sum())
)

print(
    "Maximum edit rate:",
    round(examples["strong_edit_rate"].max(), 4),
    "%"
)

print("\nSaved: results/eda_strong_validation_summary.csv")
print("All six datasets passed structural validation")

random_examples = pd.concat([
    examples[examples["label_strong"] == label].sample(
        n=5, random_state=42
    )
    for label in [0, 1]
]).copy()

random_examples["selection_reason"] = "random_sample"

remaining = examples.drop(random_examples.index)

high_edit_examples = (
    remaining.sort_values(
        "strong_edit_rate", ascending=False
    )
    .groupby(["size", "seed"])
    .head(1)
    .copy()
)

high_edit_examples["selection_reason"] = "high_edit_rate"

remaining = remaining.drop(high_edit_examples.index)

low_retention_examples = remaining.nsmallest(
    4, "retention_ratio"
).copy()

low_retention_examples["selection_reason"] = "low_retention"

selected = pd.concat([
    random_examples,
    high_edit_examples,
    low_retention_examples
], ignore_index=True)

selected = selected.rename(columns={
    "label_strong": "label",
    "text_strong": "text_aug"
})

selected[[
    "source_id",
    "label",
    "technique",
    "size",
    "seed",
    "selection_reason",
    "text_original",
    "text_weak",
    "text_aug",
    "weak_edit_rate",
    "strong_edit_rate",
    "retention_ratio"
]].to_csv(
    "results/aug_examples_eda_strong.csv",
    index=False
)

print("\nSaved: results/aug_examples_eda_strong.csv")
print("Total examples:", len(selected))
print(selected["selection_reason"].value_counts())

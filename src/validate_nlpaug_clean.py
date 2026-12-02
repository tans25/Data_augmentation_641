import re
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def normalize(text):
    return " ".join(re.findall(r"\w+", text.lower()))


test = pd.read_csv(ROOT / "data/test.csv")
test_texts = set(test["text"].map(normalize))

summary = []

for size in [500, 1000]:
    for seed in [0, 1, 2]:

        original = pd.read_csv(
            ROOT / f"data/splits/{size}_{seed}.csv"
        )

        augmented = pd.read_csv(
            ROOT / f"data/aug/nlpaug_{size}_{seed}.csv"
        )

        cleaned = pd.read_csv(
            ROOT / f"data/aug/nlpaug_clean_{size}_{seed}.csv"
        )

        assert list(cleaned.columns) == [
            "id", "text", "label", "source_id"
        ]

        assert len(cleaned) == size
        assert not cleaned.isna().any().any()
        assert cleaned["id"].is_unique
        assert cleaned["source_id"].is_unique

        assert set(cleaned["source_id"]) == set(original["id"])
        assert set(cleaned["source_id"]) == set(augmented["source_id"])

        assert cleaned["label"].value_counts().to_dict() == {
            0: size // 2,
            1: size // 2
        }

        merged = cleaned.merge(
            augmented,
            on="source_id",
            suffixes=("_clean", "_aug"),
            validate="one_to_one"
        )

        merged = merged.merge(
            original[["id", "text", "label"]].rename(
                columns={
                    "id": "source_id",
                    "text": "text_original",
                    "label": "label_original"
                }
            ),
            on="source_id",
            validate="one_to_one"
        )

        clean_norm = merged["text_clean"].map(normalize)
        aug_norm = merged["text_aug"].map(normalize)
        original_norm = merged["text_original"].map(normalize)

        metrics = {
            "dataset": f"nlpaug_clean_{size}_{seed}",
            "rows": len(cleaned),
            "missing_values": int(cleaned.isna().sum().sum()),
            "duplicate_ids": int(cleaned["id"].duplicated().sum()),
            "duplicate_texts": int(clean_norm.duplicated().sum()),
            "empty_texts": int(clean_norm.eq("").sum()),
            "label_mismatches": int(
                (
                    (merged["label_clean"] != merged["label_aug"]) |
                    (merged["label_clean"] != merged["label_original"])
                ).sum()
            ),
            "lexical_mismatches": int(
                (clean_norm != aug_norm).sum()
            ),
            "unchanged_from_original": int(
                (clean_norm == original_norm).sum()
            ),
            "original_overlap": int(
                clean_norm.isin(set(original_norm)).sum()
            ),
            "test_overlap": int(
                clean_norm.isin(test_texts).sum()
            ),
            "formatting_modified": int(
                (merged["text_clean"] != merged["text_aug"]).sum()
            )
        }

        summary.append(metrics)

        print(f"\nDataset: {size}_{seed}")

        for key, value in metrics.items():
            print(f"{key}: {value}")

        for key, value in metrics.items():
            if key not in [
                "dataset", "rows", "formatting_modified"
            ]:
                assert value == 0, f"Validation failed: {key}"

        print("VALIDATION PASSED")

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    ROOT / "results/nlpaug_clean_validation_summary.csv",
    index=False
)

print("\nOVERALL VALIDATION SUMMARY")
print(summary_df.to_string(index=False))

print("\nTotal validated rows:", summary_df["rows"].sum())
print("ALL SIX DATASETS PASSED")

examples = []

failure_notes = {
    "train_11276": "Named entity/context substitution and malformed contraction",
    "train_4444": "Local sentiment reversal: good to poor",
    "train_2382": "Geographic substitution: UK to China",
    "train_1924": "Incorrect contraction and grammatical agreement",
    "train_9006": "Incorrect contraction and semantic drift",
    "train_18405": "Semantic drift and incorrect contraction context",
    "train_14171": "Named entity substitution: Susan Minot to Henry Minot",
    "train_23806": "Malformed apostrophe and semantic substitution",
    "train_24775": "Named entity substitution: Jason Lee to Bruce Lee",
    "train_19785": "Semantic drift and factual distortion"
}

for size in [500, 1000]:
    for seed in [0, 1, 2]:

        original = pd.read_csv(
            ROOT / f"data/splits/{size}_{seed}.csv"
        )

        augmented = pd.read_csv(
            ROOT / f"data/aug/nlpaug_{size}_{seed}.csv"
        )

        cleaned = pd.read_csv(
            ROOT / f"data/aug/nlpaug_clean_{size}_{seed}.csv"
        )

        merged = cleaned.merge(
            augmented[["source_id", "text"]],
            on="source_id",
            suffixes=("_clean", "_before")
        )

        merged = merged.merge(
            original[["id", "text"]].rename(
                columns={
                    "id": "source_id",
                    "text": "text_original"
                }
            ),
            on="source_id"
        )

        merged["size"] = size
        merged["seed"] = seed
        merged["technique"] = "nlpaug_clean"

        examples.append(merged)

all_examples = pd.concat(
    examples,
    ignore_index=True
)

failures = all_examples[
    (all_examples["size"] == 500) &
    (all_examples["seed"] == 0) &
    (all_examples["source_id"].isin(failure_notes))
].copy()

failures["selection_reason"] = "known_failure"
failures["quality_note"] = failures["source_id"].map(
    failure_notes
)

remaining = all_examples[
    ~all_examples["source_id"].isin(failure_notes)
].drop_duplicates(subset=["source_id"])

random_examples = pd.concat([
    remaining[remaining["label"] == label].sample(
        5, random_state=42
    )
    for label in [0, 1]
]).copy()

random_examples["selection_reason"] = "random_sample"
random_examples["quality_note"] = "Pending human review"

selected = pd.concat(
    [failures, random_examples],
    ignore_index=True
)

selected = selected.rename(
    columns={"text_clean": "text_aug"}
)

selected = selected[[
    "source_id",
    "label",
    "technique",
    "size",
    "seed",
    "selection_reason",
    "quality_note",
    "text_original",
    "text_before",
    "text_aug"
]]

assert len(selected) == 20

selected.to_csv(
    ROOT / "results/aug_examples_nlpaug_clean.csv",
    index=False
)

print("\nEXAMPLES SAVED")
print("Total examples:", len(selected))
print(selected["selection_reason"].value_counts())
print(selected["label"].value_counts())

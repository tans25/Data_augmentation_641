import pandas as pd

existing = pd.read_csv("results/aug_examples_bt.csv")
flagged = pd.read_csv("results/bt_quality_flags.csv")

keys = ["source_id", "size", "seed"]

failures = pd.concat([
    flagged[flagged["label"] == label]
    .nsmallest(5, "retention_ratio")
    for label in [0, 1]
]).copy()

failures["selection_reason"] = "low_retention"
failures["quality_note"] = "Potential information loss"

remaining = existing.merge(
    flagged[keys],
    on=keys,
    how="left",
    indicator=True
)

remaining = remaining[
    remaining["_merge"] == "left_only"
].drop(columns="_merge")

remaining = remaining[
    remaining["retention_ratio"] >= 0.70
].drop_duplicates(subset=keys)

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

selected = selected[[
    "source_id",
    "label",
    "technique",
    "size",
    "seed",
    "selection_reason",
    "quality_note",
    "text_original",
    "text_aug",
    "retention_ratio"
]]

assert len(selected) == 20
assert not selected.duplicated(subset=keys).any()
assert selected["label"].value_counts().to_dict() == {
    0: 10,
    1: 10
}

selected.to_csv(
    "results/aug_examples_bt_review.csv",
    index=False
)

print("EXAMPLES SAVED")
print("Total examples:", len(selected))

print("\nSelection distribution:")
print(selected["selection_reason"].value_counts())

print("\nLabel distribution:")
print(selected["label"].value_counts())

print("\nRetention statistics:")
print(
    selected.groupby("selection_reason")[
        "retention_ratio"
    ].agg(["min", "mean", "max"])
)

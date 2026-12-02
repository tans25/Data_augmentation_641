import pandas as pd

df = pd.read_csv("results/aug_examples_eda_strong.csv")

quality_notes = {
    "train_9088": "Reasonable synonym replacement but grammatical noise",
    "train_4962": "Loss of sentiment-bearing information",
    "train_4505": "Deletion of meaningful descriptive information",
    "train_20066": "Reasonable synonym replacement: movie to film",
    "train_24237": "Loss of positive sentiment expression",
    "train_15961": "Deletion of contextual information",
    "train_2121": "Potential local sentiment distortion",
    "train_23323": "Reasonable synonym replacement: moment to instant",
    "train_243": "Incorrect WordNet synonym selection",
    "train_3402": "Word swap introduces grammatical distortion",
    "train_22937": "Meaningful word deletion and grammatical distortion",
    "train_13434": "Deletion leaves empty parentheses",
    "train_6655": "Word swap changes semantic relationships",
    "train_17168": "Grammatical distortion",
    "train_20254": "Deletion of positive sentiment modifier"
}

df["quality_note"] = df["source_id"].map(
    quality_notes
).fillna("Pending human review")

df["review_status"] = df["quality_note"].apply(
    lambda x: "pending_human_review"
    if x == "Pending human review"
    else "preliminary_ai_review"
)

assert len(df) == 20

assert not df.duplicated(
    subset=["source_id", "size", "seed"]
).any()

df.to_csv(
    "results/aug_examples_eda_strong_review.csv",
    index=False
)

print("EXAMPLES SAVED")
print("Total examples:", len(df))

print("\nSelection distribution:")
print(df["selection_reason"].value_counts())

print("\nReview status:")
print(df["review_status"].value_counts())

print("\nAverage weak EDA edit rate:")
print(df["weak_edit_rate"].mean())

print("\nAverage strong EDA edit rate:")
print(df["strong_edit_rate"].mean())

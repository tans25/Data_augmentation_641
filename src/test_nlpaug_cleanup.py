import pandas as pd
from clean_nlpaug import clean_text

original = pd.read_csv("data/splits/500_0.csv")
augmented = pd.read_csv("data/aug/nlpaug_500_0.csv")

merged = augmented.merge(
    original[["id", "text"]],
    left_on="source_id",
    right_on="id",
    suffixes=("_aug", "_original")
)

sample = pd.concat([
    merged[merged["label"] == label].sample(
        5, random_state=42
    )
    for label in [0, 1]
])

for row in sample.itertuples(index=False):
    print("Source ID:", row.source_id)
    print("Label:", row.label)

    print("\nOriginal:")
    print(row.text_original)

    print("\nContextual augmentation:")
    print(row.text_aug)

    cleaned = clean_text(
        row.text_original,
        row.text_aug
    )

    print("\nCleaned augmentation:")
    print(cleaned)

    print("\n" + "=" * 100 + "\n")

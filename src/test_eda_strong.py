import random
import pandas as pd
from eda_strong import augment_text, normalize_words

original = pd.read_csv("data/splits/500_0.csv")
weak = pd.read_csv("data/aug/eda_500_0.csv")

sample = pd.concat([
    original[original["label"] == 0].sample(5, random_state=42),
    original[original["label"] == 1].sample(5, random_state=42)
])

rng = random.Random(42)

for row in sample.itertuples(index=False):
    weak_text = weak.loc[
        weak["source_id"] == row.id, "text"
    ].iloc[0]

    strong_text, methods = augment_text(
        row.text, rng, alpha=0.20
    )

    print("Source ID:", row.id)
    print("Label:", row.label)
    print("Operations applied:", methods)

    print("\nOriginal:")
    print(row.text)

    print("\nWeak EDA:")
    print(weak_text)

    print("\nStrong EDA:")
    print(strong_text)

    print("\n" + "=" * 100 + "\n")

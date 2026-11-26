# src/make_splits.py
import os
import re
import pandas as pd
from datasets import load_dataset

TEST_SEED = 42
TEST_PER_CLASS = 2500          
SIZES = [500, 1000]
SEEDS = [0, 1, 2]

os.makedirs("data/splits", exist_ok=True)
os.makedirs("data/aug", exist_ok=True)
os.makedirs("results", exist_ok=True)


def clean_text(text: str) -> str:
    """Strip HTML tags like <br /> and normalize whitespace."""
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def to_df(split, prefix: str) -> pd.DataFrame:
    df = split.to_pandas()                      # columns: text, label
    df["id"] = [f"{prefix}_{i}" for i in range(len(df))]
    df["text"] = df["text"].map(clean_text)
    return df[["id", "text", "label"]]


def balanced_sample(df: pd.DataFrame, n_per_class: int, seed: int) -> pd.DataFrame:
    parts = [df[df.label == c].sample(n=n_per_class, random_state=seed) for c in (0, 1)]
    # shuffle so labels are not grouped
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


ds = load_dataset("stanfordnlp/imdb")           # official 25k train / 25k test
train_df = to_df(ds["train"], "train")
test_df = to_df(ds["test"], "test")

# De-duping test set 
train_df = train_df.drop_duplicates(subset="text").reset_index(drop=True)
test_df = test_df.drop_duplicates(subset="text").reset_index(drop=True)
n_before = len(test_df)
test_df = test_df[~test_df.text.isin(set(train_df.text))].reset_index(drop=True)
print(f"removed {n_before - len(test_df)} test reviews that also appear in train")

# Fixed test set: sampled from the official TEST split only
test_sub = balanced_sample(test_df, TEST_PER_CLASS, TEST_SEED)
test_sub.to_csv("data/test.csv", index=False)

# Training subsets: sampled from the official TRAIN split only
for size in SIZES:
    for seed in SEEDS:
        sub = balanced_sample(train_df, size // 2, seed)
        sub.to_csv(f"data/splits/{size}_{seed}.csv", index=False)
        print(f"saved {size}_{seed}: {len(sub)} rows, labels {sub.label.value_counts().to_dict()}")

# Sanity checks
train_texts = set(train_df.text)
assert not (set(test_sub.text) & set(pd.concat(
    [pd.read_csv(f"data/splits/{s}_{d}.csv") for s in SIZES for d in SEEDS]).text)), \
    "Duplicate review text found in both train and test"
print(f"test set: {len(test_sub)} rows, labels {test_sub.label.value_counts().to_dict()}")
print("OK")
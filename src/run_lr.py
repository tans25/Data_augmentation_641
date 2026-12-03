# src/run_lr.py
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
SIZES, SEEDS = [500, 1000], [0, 1, 2]
NO_AUG_FILE = ("none", "dup")   # methods that don't read a file from data/aug/


def run_lr(size, seed, method="none"):
    train = pd.read_csv(DATA / "splits" / f"{size}_{seed}.csv")
    if method == "dup":
        # control: original data duplicated, no augmentation
        train = pd.concat([train, train], ignore_index=True)
    elif method != "none":
        aug = pd.read_csv(DATA / "aug" / f"{method}_{size}_{seed}.csv").dropna(subset=["text"])
        train = pd.concat([train, aug[["id", "text", "label"]]], ignore_index=True)
    test = pd.read_csv(DATA / "test.csv")

    model = make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=1.0, max_iter=1000, random_state=seed),
    )
    model.fit(train.text, train.label)
    prob = model.predict_proba(test.text)[:, 1]
    out = pd.DataFrame({"id": test.id, "y_true": test.label,
                        "y_pred": (prob >= 0.5).astype(int), "prob": prob})
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / f"lr_{method}_{size}_{seed}.csv", index=False)
    return out


def evaluate(df):
    p, r, f1, _ = precision_recall_fscore_support(df.y_true, df.y_pred, average="macro")
    return {"acc": accuracy_score(df.y_true, df.y_pred), "precision": p,
            "recall": r, "f1": f1, "auc": roc_auc_score(df.y_true, df.prob)}


if __name__ == "__main__":
    # method name = everything before "_{size}_{seed}", so names like eda_strong work
    aug_methods = sorted({"_".join(p.stem.split("_")[:-2])
                          for p in (DATA / "aug").glob("*_*_*.csv")})
    methods = ["none", "dup"] + aug_methods

    rows = []
    for method in methods:
        for size in SIZES:
            for seed in SEEDS:
                aug_file = DATA / "aug" / f"{method}_{size}_{seed}.csv"
                if method not in NO_AUG_FILE and not aug_file.exists():
                    print("missing", aug_file.name)
                    continue
                rows.append({"method": method, "size": size, "seed": seed,
                             **evaluate(run_lr(size, seed, method))})

    res = pd.DataFrame(rows)
    summary = res.groupby(["size", "method"])[["acc", "f1", "auc"]].agg(["mean", "std"]).round(4)
    print(summary)
    RESULTS.mkdir(exist_ok=True)
    summary.to_csv(RESULTS / "lr_summary_mean_std.csv")
    res.to_csv(RESULTS / "lr_summary.csv", index=False)
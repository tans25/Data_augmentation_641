import pandas as pd
test = pd.read_csv("data/test.csv")
for method in ["eda_strong", "nlpaug_clean"]:
    for size in (500, 1000):
        for seed in (0, 1, 2):
            orig = pd.read_csv(f"data/splits/{size}_{seed}.csv")
            aug = pd.read_csv(f"data/aug/{method}_{size}_{seed}.csv")
            merged = aug.merge(orig[["id", "label"]], left_on="source_id", right_on="id",
                               suffixes=("", "_src"))
            ok = (len(aug) == len(orig) and aug.text.notna().all()
                  and len(merged) == len(aug)
                  and (merged.label == merged.label_src).all()
                  and not set(aug.text) & set(test.text))
            print(method, size, seed, len(orig), len(aug), "OK" if ok else "CHECK")

# src/rq2_stats.py
"""RQ2 significance checks: does each augmentation beat (a) no augmentation and
(b) the duplication control, for DistilBERT and for TF-IDF + LR?

For every model x size x method, compared against a reference condition (none, dup):
  delta_pp      mean accuracy difference over the 3 seeds, in percentage points
  ci_lo/ci_hi   95% paired bootstrap CI (2,000 resamples of the 5,000 test reviews,
                same resample applied to all seeds; reflects test-set sampling, not seed variance)
  seed_deltas   the difference for seed 0 / 1 / 2
  seeds_up      seeds on which the method beat the reference
  mcnemar_sig   seeds on which an exact McNemar test gives p < 0.05

Output: results/rq2_stats.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
METHODS = ["none", "dup", "eda", "eda_strong", "bt", "nlpaug", "nlpaug_clean"]
SIZES, SEEDS, B = [500, 1000], [0, 1, 2], 2000


def correct(model, method, size):
    """seeds x test-items boolean matrix of correct predictions, rows aligned by id."""
    rows = []
    for seed in SEEDS:
        df = pd.read_csv(RESULTS / f"{model}_{method}_{size}_{seed}.csv").sort_values("id")
        rows.append((df.y_pred == df.y_true).to_numpy())
    return np.stack(rows)


def main():
    rng = np.random.default_rng(0)
    out = []
    for model in ["distilbert", "lr"]:
        for size in SIZES:
            C = {m: correct(model, m, size) for m in METHODS}
            idx = rng.integers(0, C["none"].shape[1], (B, C["none"].shape[1]))
            for method in METHODS[1:]:
                for ref in ["none", "dup"]:
                    if method == ref:
                        continue
                    d = C[method].astype(float) - C[ref].astype(float)
                    per_seed = d.mean(axis=1) * 100
                    boot = np.array([d[:, i].mean() for i in idx]) * 100
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    sig = 0
                    for k in range(len(SEEDS)):
                        b = int((C[method][k] & ~C[ref][k]).sum())
                        c = int((~C[method][k] & C[ref][k]).sum())
                        sig += binomtest(b, b + c, 0.5).pvalue < 0.05 if b + c else 0
                    out.append({"model": model, "size": size, "method": method, "ref": ref,
                                "delta_pp": round(per_seed.mean(), 2),
                                "ci_lo": round(lo, 2), "ci_hi": round(hi, 2),
                                "seed_deltas": " / ".join(f"{x:+.2f}" for x in per_seed),
                                "seeds_up": int((per_seed > 0).sum()),
                                "mcnemar_sig": int(sig)})
    res = pd.DataFrame(out)
    res.to_csv(RESULTS / "rq2_stats.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()

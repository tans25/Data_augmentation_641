"""Summarize saved IMDb predictions for Part D, without training models."""

import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_lr import DATA, RESULTS, evaluate

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODELS = {"lr": "TF-IDF + Logistic Regression", "distilbert": "DistilBERT"}
METHODS = {
    "none": "Baseline", "dup": "Duplicate", "eda": "EDA",
    "eda_strong": "Strong EDA", "bt": "Back-translation",
    "nlpaug": "NLPaug", "nlpaug_clean": "Clean NLPaug",
}
RUN_FILE = re.compile(r"(lr|distilbert)_(.+)_(\d+)_(\d+)\.csv")
PAPER_DOI = "https://doi.org/10.1007/s44163-025-00813-9"
# Paper F1 retains the authors' definition. BERT means use the reported seed rows.
PAPER = {
    "lr": ("Logistic Regression", "Table 5, 10-fold CV", {
        "none": (.8540, .8564), "eda": (.9058, .9064),
        "bt": (.9134, .9140), "nlpaug": (.9135, .9142),
    }),
    "distilbert": ("BERT-base", "Table 7, mean across three seeds", {
        "none": (np.mean([.898, .886, .886]), np.mean([.898, .883, .889])),
        "nlpaug": (np.mean([.975, .963, .974]), np.mean([.975, .964, .974])),
    }),
}


def load_runs(test):
    runs = {}
    for path in sorted(RESULTS.glob("*.csv")):
        match = RUN_FILE.fullmatch(path.name)
        if not match:
            continue
        model, method, size, seed = match.groups()
        frame = pd.read_csv(path).set_index("id", verify_integrity=True)
        if len(frame) != len(test) or not test.index.isin(frame.index).all():
            raise ValueError(f"{path.name}: prediction IDs differ from the fixed test set")
        frame = frame.loc[test.index]
        if not np.array_equal(frame.y_true, test.label):
            raise ValueError(f"{path.name}: saved labels differ from the fixed test set")
        if not frame.y_pred.isin([0, 1]).all() or not frame.prob.between(0, 1).all():
            raise ValueError(f"{path.name}: invalid binary predictions or probabilities")
        runs[(model, int(size), method, int(seed))] = frame
    if not runs:
        raise ValueError(f"No prediction files found in {RESULTS}")
    return runs


def bootstrap_metrics(outcomes, draws):
    """Resample test IDs together across every model, method and training seed."""
    num_runs, num_reviews = outcomes.shape
    membership = (outcomes.T[:, :, None] == np.arange(4)).reshape(num_reviews, -1)
    membership = membership.astype(np.float32)
    counts = np.empty((draws, num_runs, 4), dtype=np.float32)
    rng = np.random.default_rng(641)
    with threadpool_limits(limits=2, user_api="blas"):
        for start in range(0, draws, 128):
            size = min(128, draws - start)
            samples = rng.integers(0, num_reviews, size=(size, num_reviews))
            weights = np.stack([np.bincount(row, minlength=num_reviews) for row in samples])
            counts[start:start + size] = (weights.astype(np.float32) @ membership).reshape(size, num_runs, 4)
    tn, fp, fn, tp = counts.astype(np.float64).transpose(2, 0, 1)
    errors = fp + fn
    # Both labels are included in macro F1, assigning zero when a denominator is zero.
    neg_f1 = (2 * tn) / np.maximum(2 * tn + errors, 1)
    pos_f1 = (2 * tp) / np.maximum(2 * tp + errors, 1)
    return {"acc": (tn + tp) / num_reviews, "f1": (neg_f1 + pos_f1) / 2}


def paired_tables(metrics, boot, runs, test):
    comparisons, transitions = [], []
    keys = ["model", "size", "method"]
    groups = metrics.rename_axis("run_index").reset_index().groupby(keys)
    for (model, size, method), group in groups:
        for reference in ("none", "dup"):
            ref_key = (model, size, reference)
            if method == "none" or method == reference or ref_key not in groups.groups:
                continue
            target = group.set_index("seed")
            ref = groups.get_group(ref_key).set_index("seed")
            seeds = target.index.intersection(ref.index)
            if seeds.empty:
                continue
            target, ref = target.loc[seeds], ref.loc[seeds]
            fields = {"model": model, "size": size, "method": method, "reference": reference}
            row = {**fields, "n_paired_seeds": len(seeds)}
            for metric, draws in boot.items():
                differences = draws[:, target.run_index] - draws[:, ref.run_index]
                lo, hi = np.percentile(differences.mean(axis=1), [2.5, 97.5]) * 100
                row.update({f"{metric}_delta_pp": (target[metric] - ref[metric]).mean() * 100,
                            f"{metric}_ci_low_pp": lo, f"{metric}_ci_high_pp": hi})
            comparisons.append(row)
            for seed in seeds:
                ref_correct = runs[(*ref_key, seed)].y_pred.eq(test.label)
                correct = runs[(model, size, method, seed)].y_pred.eq(test.label)
                for label, items in test.groupby("label"):
                    before, after = ref_correct.loc[items.index], correct.loc[items.index]
                    fixed = int((~before & after).sum())
                    broken = int((before & ~after).sum())
                    transitions.append({**fields, "seed": seed, "true_label": label,
                                        "error_type": "false_positive" if label == 0 else "false_negative",
                                        "fixed": fixed, "broken": broken,
                                        "net_errors_added": broken - fixed,
                                        "both_wrong": int((~before & ~after).sum()),
                                        "both_correct": int((before & after).sum())})
    keys.append("reference")
    comparison_columns = [*keys, "n_paired_seeds"] + [
        f"{metric}_{field}_pp" for metric in boot for field in ("delta", "ci_low", "ci_high")
    ]
    transition_columns = [*keys, "seed", "true_label", "error_type", "fixed", "broken",
                          "net_errors_added", "both_wrong", "both_correct"]
    return pd.DataFrame(comparisons, columns=comparison_columns), pd.DataFrame(transitions, columns=transition_columns)


def paper_comparison(summary):
    rows = []
    methods = ("none", "eda", "bt", "nlpaug")
    for (model, size), group in summary.groupby(["model", "size"]):
        local = group.set_index("method")
        paper_model, paper_source, paper = PAPER[model]
        local_baseline = local["acc_mean"].get("none", np.nan)
        for method in methods:
            paper_acc, paper_f1 = paper.get(method, (np.nan, np.nan))
            project_acc = local["acc_mean"].get(method, np.nan)
            rows.append({"project_model": MODELS[model], "training_size": size,
                         "method": method,
                         "project_acc_pct": project_acc * 100,
                         "project_acc_sd_pp": local["acc_std"].get(method, np.nan) * 100,
                         "project_macro_f1_pct": local["f1_mean"].get(method, np.nan) * 100,
                         "project_macro_f1_sd_pp": local["f1_std"].get(method, np.nan) * 100,
                         "project_acc_delta_pp": (project_acc - local_baseline) * 100,
                         "project_acc_relative_change_pct": (project_acc / local_baseline - 1) * 100,
                         "paper_model": paper_model, "paper_acc_pct": paper_acc * 100,
                         "paper_f1_pct": paper_f1 * 100,
                         "paper_acc_delta_pp": (paper_acc - paper["none"][0]) * 100,
                         "paper_acc_relative_change_pct": (paper_acc / paper["none"][0] - 1) * 100,
                         "paper_reference": paper_source if method in paper else "Condition unreported",
                         "paper_url": PAPER_DOI})
    return pd.DataFrame(rows)


def plot_metrics(summary, output, metric, title, draws):
    groups = list(summary.groupby(["model", "size"], sort=True))
    fig, axes = plt.subplots((len(groups) + 1) // 2, 2, squeeze=False,
                             figsize=(12.5, 3.7 * ((len(groups) + 1) // 2)), layout="constrained")
    fig.suptitle(f"{title} on the fixed IMDb test set\nMean across seeds and {draws:,}-draw test bootstrap 95% CI")
    for ax, ((model, size), group) in zip(axes.flat, groups):
        methods = [m for m in METHODS if m in set(group.method)]
        methods += sorted(set(group.method) - set(methods))
        group = group.set_index("method").loc[methods]
        means = group[f"{metric}_mean"] * 100
        lo, hi = (group[f"{metric}_ci_{endpoint}"] * 100 for endpoint in ("low", "high"))
        colors = {"none": "#697887", "dup": "#945727"}
        x = np.arange(len(group))
        ax.bar(x, means, color=[colors.get(m, "#277b83") for m in methods], width=.66)
        ax.errorbar(x, (lo + hi) / 2, yerr=(hi - lo) / 2, fmt="none", color="#222222", capsize=3)
        for center, value in zip(x, means):
            ax.text(center, value - 6, f"{value:.1f}", ha="center", color="white", fontsize=9)
        ax.set(ylim=(0, 100), ylabel=f"{title} (%)", title=f"{MODELS[model]} · {size:,} training reviews")
        ax.set_xticks(x, [METHODS.get(m, m) for m in methods], rotation=18, ha="right", fontsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_confusions(confusions, output):
    groups = list(confusions.groupby(["model", "size"], sort=True))
    present = set(confusions.method)
    methods = [m for m in METHODS if m in present] + sorted(present - set(METHODS))
    fig, axes = plt.subplots(len(groups), len(methods), squeeze=False,
                             figsize=(2.05 * len(methods), 2.05 * len(groups) + .6), layout="constrained")
    fig.suptitle("Confusion matrices · mean review counts across seeds", fontsize=15)
    fig.supxlabel("Predicted sentiment")
    fig.supylabel("True sentiment")
    class_labels = ["Neg", "Pos"]
    for row, ((model, size), group) in enumerate(groups):
        means = group.groupby("method")[["tn", "fp", "fn", "tp"]].mean()
        for col, method in enumerate(methods):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(METHODS.get(method, method), fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{'TF-IDF + LR' if model == 'lr' else 'DistilBERT'}, {size:,}", fontsize=9)
            ax.set_xticks([0, 1], class_labels if row == len(groups) - 1 else [])
            ax.set_yticks([0, 1], class_labels if col == 0 else [])
            ax.tick_params(length=0, labelsize=8)
            if method not in means.index:
                ax.set_axis_off()
                continue
            matrix = means.loc[method].to_numpy().reshape(2, 2)
            rates = matrix / matrix.sum(axis=1, keepdims=True)
            ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
            for (y, x), value in np.ndenumerate(matrix):
                ax.text(x, y, f"{value:,.0f}", ha="center", va="center", fontsize=9,
                        color="white" if rates[y, x] > .55 else "#182632")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=2000, help="Number of bootstrap resamples")
    parser.add_argument("--output", type=Path, default=RESULTS / "part_d")
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("--draws must be at least 2")
    test = pd.read_csv(DATA / "test.csv").set_index("id", verify_integrity=True)
    if set(test.label) != {0, 1}:
        raise ValueError("The test set must contain both binary labels")
    runs = load_runs(test)
    labels = test.label.to_numpy(dtype=np.int8)
    outcomes = 2 * labels + np.stack([frame.y_pred.to_numpy(dtype=np.int8) for frame in runs.values()])
    boot = bootstrap_metrics(outcomes, args.draws)
    keys = ["model", "size", "method", "seed"]
    run_metrics = pd.DataFrame([evaluate(frame) for frame in runs.values()])
    index = pd.DataFrame(runs.keys(), columns=keys)
    metrics = pd.concat([index, run_metrics], axis=1)
    confusions = index.assign(n_test=len(test), **{
        name: (outcomes == code).sum(axis=1) for code, name in enumerate(["tn", "fp", "fn", "tp"])
    })
    rows = []
    for (model, size, method), group in metrics.groupby(keys[:-1]):
        row = {"model": model, "size": size, "method": method, "n_seeds": len(group),
               "n_test": len(test), "bootstrap_draws": args.draws}
        for metric in run_metrics:
            row.update({f"{metric}_mean": group[metric].mean(), f"{metric}_std": group[metric].std()})
        for metric, draws in boot.items():
            lo, hi = np.percentile(draws[:, group.index].mean(axis=1), [2.5, 97.5])
            row.update({f"{metric}_ci_low": lo, f"{metric}_ci_high": hi})
        rows.append(row)
    summary = pd.DataFrame(rows)
    comparisons, transitions = paired_tables(metrics, boot, runs, test)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "seed_metrics": metrics, "metrics_summary": summary, "paired_deltas": comparisons,
        "confusion_by_seed": confusions, "error_transitions": transitions,
        "rq3_comparison": paper_comparison(summary),
    }.items():
        frame.to_csv(output / f"{name}.csv", index=False, float_format="%.8f")
    plot_metrics(summary, output / "accuracy_by_method.png", "acc", "Accuracy", args.draws)
    plot_metrics(summary, output / "macro_f1_by_method.png", "f1", "Macro F1", args.draws)
    plot_confusions(confusions, output / "confusion_matrices.png")
    print(f"Analyzed {len(runs)} runs on {len(test):,} test reviews. Outputs: {output}")


if __name__ == "__main__":
    main()

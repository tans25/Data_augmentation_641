# src/run_distilbert.py
"""Step C (RQ2): fine-tune DistilBERT on each training split, with and without augmentation.

Same contract as src/run_lr.py:
  training data = data/splits/{size}_{seed}.csv (+ data/aug/{method}_{size}_{seed}.csv)
  predictions   = results/distilbert_{method}_{size}_{seed}.csv  (id, y_true, y_pred, prob)

Fixed hyperparameters (set once, never tuned on the test set): see CONFIG below.
No validation split and no early stopping: every run trains for exactly CONFIG["epochs"].

Usage (Colab, GPU runtime):
  python src/run_distilbert.py                          # every method x size x seed, skips finished runs
  python src/run_distilbert.py --methods none eda       # a subset of methods
  python src/run_distilbert.py --sizes 500 --seeds 0    # a single split
  python src/run_distilbert.py --summarize              # only rebuild the summary tables
"""
import argparse
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
SIZES, SEEDS = [500, 1000], [0, 1, 2]
NO_AUG_FILE = ("none", "dup")   # methods that don't read a file from data/aug/
RUN_LOG = RESULTS / "distilbert_runs.csv"

CONFIG = {
    "model_name": "distilbert-base-uncased",
    "max_length": 256,        # head truncation; median test review is ~171 words, ~40% exceed 256 tokens
    "batch_size": 16,
    "eval_batch_size": 64,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,      # linear warmup then linear decay
    "epochs": 3,
    "max_grad_norm": 1.0,
    "fp16": True,             # mixed precision, only used when a CUDA GPU is present
}


def all_methods():
    # method name = everything before "_{size}_{seed}", so names like eda_strong work
    aug = sorted({"_".join(p.stem.split("_")[:-2]) for p in (DATA / "aug").glob("*_*_*.csv")})
    return ["none", "dup"] + aug


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_train(size, seed, method):
    train = pd.read_csv(DATA / "splits" / f"{size}_{seed}.csv")
    if method == "dup":
        # control: original data duplicated, no augmentation (same size as augmented runs)
        train = pd.concat([train, train], ignore_index=True)
    elif method != "none":
        aug = pd.read_csv(DATA / "aug" / f"{method}_{size}_{seed}.csv").dropna(subset=["text"])
        train = pd.concat([train, aug[["id", "text", "label"]]], ignore_index=True)
    return train


def evaluate(df):
    p, r, f1, _ = precision_recall_fscore_support(df.y_true, df.y_pred, average="macro")
    return {"acc": accuracy_score(df.y_true, df.y_pred), "precision": p,
            "recall": r, "f1": f1, "auc": roc_auc_score(df.y_true, df.prob)}


def _batches(enc, labels, idx, batch_size, tokenizer, device):
    import torch
    for start in range(0, len(idx), batch_size):
        b = idx[start:start + batch_size]
        feats = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]}
                 for i in b]
        batch = tokenizer.pad(feats, return_tensors="pt")   # dynamic padding per batch
        batch = {k: v.to(device) for k, v in batch.items()}
        if labels is not None:
            batch["labels"] = torch.tensor(labels[b], dtype=torch.long, device=device)
        yield b, batch


def predict(model, tokenizer, texts, cfg, device):
    import torch
    enc = tokenizer(list(texts), truncation=True, max_length=cfg["max_length"])
    # sort by length so each batch pads to a similar length (much faster), then restore order
    order = np.argsort([len(x) for x in enc["input_ids"]])
    probs = np.zeros(len(texts), dtype=np.float64)
    use_amp = cfg["fp16"] and device.type == "cuda"
    model.eval()
    with torch.no_grad():
        for b, batch in _batches(enc, None, order, cfg["eval_batch_size"], tokenizer, device):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            probs[b] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    return probs


def train_model(train, seed, cfg, device, tokenizer, model_loader):
    import torch
    from transformers import get_linear_schedule_with_warmup

    set_seed(seed)
    model = model_loader().to(device)
    enc = tokenizer(train.text.tolist(), truncation=True, max_length=cfg["max_length"])
    labels = train.label.to_numpy()

    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": cfg["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"])
    steps_per_epoch = int(np.ceil(len(train) / cfg["batch_size"]))
    total_steps = steps_per_epoch * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(cfg["warmup_ratio"] * total_steps), total_steps)
    use_amp = cfg["fp16"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(seed)

    losses = []
    model.train()
    for epoch in range(cfg["epochs"]):
        perm = rng.permutation(len(train))
        epoch_loss = 0.0
        for _, batch in _batches(enc, labels, perm, cfg["batch_size"], tokenizer, device):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            epoch_loss += loss.item()
        losses.append(epoch_loss / steps_per_epoch)
        print(f"    epoch {epoch + 1}/{cfg['epochs']}  train loss {losses[-1]:.4f}", flush=True)
    return model, losses


def run_distilbert(size, seed, method="none", cfg=CONFIG, tokenizer=None, model_loader=None,
                   test=None):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(cfg["model_name"])
    # we pad pre-tokenized batches on purpose (dynamic padding); silence the speed hint
    getattr(tokenizer, "deprecation_warnings", {})["Asking-to-pad-a-fast-tokenizer"] = True
    model_loader = model_loader or (lambda: AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], num_labels=2))
    train = load_train(size, seed, method)
    test = test if test is not None else pd.read_csv(DATA / "test.csv")

    t0 = time.time()
    model, losses = train_model(train, seed, cfg, device, tokenizer, model_loader)
    train_sec = time.time() - t0
    t1 = time.time()
    prob = predict(model, tokenizer, test.text, cfg, device)
    pred_sec = time.time() - t1

    out = pd.DataFrame({"id": test.id, "y_true": test.label,
                        "y_pred": (prob >= 0.5).astype(int), "prob": prob})
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / f"distilbert_{method}_{size}_{seed}.csv", index=False)

    log = {"model": "distilbert", "method": method, "size": size, "seed": seed,
           "n_train": len(train), "n_test": len(test), **evaluate(out),
           "train_sec": round(train_sec, 1), "predict_sec": round(pred_sec, 1),
           "final_train_loss": round(losses[-1], 4),
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "fp16": bool(cfg["fp16"] and device.type == "cuda"),
           "torch": torch.__version__, "python": platform.python_version(),
           "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
           "config": json.dumps(cfg, sort_keys=True)}
    pd.DataFrame([log]).to_csv(RUN_LOG, mode="a", header=not RUN_LOG.exists(), index=False)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out, log


def summarize():
    """Rebuild the summary tables from every prediction file present in results/."""
    rows = []
    for method in all_methods():
        for size in SIZES:
            for seed in SEEDS:
                f = RESULTS / f"distilbert_{method}_{size}_{seed}.csv"
                if f.exists():
                    rows.append({"method": method, "size": size, "seed": seed,
                                 **evaluate(pd.read_csv(f))})
    if not rows:
        print("no DistilBERT prediction files yet")
        return None
    res = pd.DataFrame(rows)
    summary = res.groupby(["size", "method"])[["acc", "f1", "auc"]].agg(["mean", "std"]).round(4)
    summary[("n_seeds", "")] = res.groupby(["size", "method"]).size()
    res.to_csv(RESULTS / "distilbert_summary.csv", index=False)
    summary.to_csv(RESULTS / "distilbert_summary_mean_std.csv")
    print(summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=None,
                    help="default: none, dup and every method found in data/aug/")
    ap.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--overwrite", action="store_true", help="rerun finished runs")
    ap.add_argument("--summarize", action="store_true", help="only rebuild summary tables")
    args = ap.parse_args()

    if not args.summarize:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])
        test = pd.read_csv(DATA / "test.csv")
        jobs = [(m, s, sd) for m in (args.methods or all_methods())
                for s in args.sizes for sd in args.seeds]
        for i, (method, size, seed) in enumerate(jobs, 1):
            out_file = RESULTS / f"distilbert_{method}_{size}_{seed}.csv"
            aug_file = DATA / "aug" / f"{method}_{size}_{seed}.csv"
            tag = f"[{i}/{len(jobs)}] {method} size={size} seed={seed}"
            if method not in NO_AUG_FILE and not aug_file.exists():
                print(tag, "- missing", aug_file.name)
                continue
            if out_file.exists() and not args.overwrite:
                print(tag, "- done already, skipping")
                continue
            print(tag, flush=True)
            _, log = run_distilbert(size, seed, method, tokenizer=tokenizer, test=test)
            print(f"    acc {log['acc']:.4f}  f1 {log['f1']:.4f}  auc {log['auc']:.4f}  "
                  f"train {log['train_sec']}s  predict {log['predict_sec']}s", flush=True)
    summarize()


if __name__ == "__main__":
    main()

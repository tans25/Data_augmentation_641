import argparse
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import nlpaug.augmenter.word as naw

from transformers import AutoTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


ROOT = Path(__file__).resolve().parents[1]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "bert-base-uncased"

NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor",
    "none", "nothing", "nobody", "nowhere",
    "cannot", "hardly", "barely", "scarcely",
    "without", "n't"
}

PROTECTED_WORDS = sorted(
    set(ENGLISH_STOP_WORDS) | NEGATION_WORDS
)

tokenizer = None
augmenter = None


def initialize_model():
    global tokenizer, augmenter

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    augmenter = naw.ContextualWordEmbsAug(
        model_path=MODEL_NAME,
        action="substitute",
        aug_p=0.03,
        aug_min=1,
        aug_max=5,
        stopwords=PROTECTED_WORDS,
        stopwords_regex=r"^(?:[A-Z].*|\d+|[^a-zA-Z]+)$",
        device=DEVICE,
        force_reload=True
    )

    print("Device:", DEVICE)
    print("Protected words:", len(PROTECTED_WORDS))


def normalize_words(text):
    return re.findall(r"\w+", text.lower())


def count_word_changes(original, augmented):
    a = normalize_words(original)
    b = normalize_words(augmented)

    previous = list(range(len(b) + 1))

    for i, word_a in enumerate(a, 1):
        current = [i]

        for j, word_b in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (word_a != word_b)
            ))

        previous = current

    return previous[-1]


def split_review(text, max_tokens=200):
    words = text.split()
    chunks = []
    current = []

    for word in words:
        candidate = " ".join(current + [word])

        token_count = len(tokenizer.encode(
            candidate,
            add_special_tokens=True,
            truncation=False
        ))

        if token_count > max_tokens:
            if not current:
                raise ValueError(
                    "Individual word exceeds token limit"
                )

            chunks.append(" ".join(current))
            current = [word]

        else:
            current.append(word)

    if current:
        chunks.append(" ".join(current))

    for chunk in chunks:
        if len(tokenizer.encode(
            chunk,
            add_special_tokens=True
        )) > max_tokens:
            raise ValueError("Chunk exceeds token limit")

    return chunks


def contextual_augment(text):
    for chunk_limit in [200, 100, 50]:
        chunks = split_review(
            text,
            max_tokens=chunk_limit
        )

        augmented_chunks = []

        for chunk in chunks:
            accepted = False

            for attempt in range(3):
                result = augmenter.augment(
                    chunk,
                    n=1
                )[0]

                if not result.strip():
                    continue

                if "[unk]" in result.lower():
                    continue

                if count_word_changes(chunk, result) == 0:
                    continue

                augmented_chunks.append(result)
                accepted = True
                break

            if not accepted:
                augmented_chunks.append(chunk)

        augmented = " ".join(augmented_chunks)

        if count_word_changes(text, augmented) > 0:
            return augmented

        print("Retrying with smaller chunks")

    raise ValueError(
        "No valid lexical substitutions obtained"
    )


def safe_contextual_augment(text, max_retries=5):
    for attempt in range(max_retries):
        try:
            augmented = contextual_augment(text)

            if not augmented.strip():
                continue

            if "[unk]" in augmented.lower():
                continue

            changes = count_word_changes(
                text,
                augmented
            )

            if changes == 0:
                continue

            retention = (
                len(normalize_words(augmented)) /
                len(normalize_words(text))
            )

            if not 0.85 <= retention <= 1.25:
                continue

            return augmented

        except ValueError as e:
            print("Retry:", attempt + 1, "-", str(e))

    raise ValueError(
        f"Augmentation failed after {max_retries} attempts"
    )


def generate_contextual_dataset(
    size,
    seed,
    review_batch_size=50
):
    input_path = (
        ROOT / "data" / "splits" /
        f"{size}_{seed}.csv"
    )

    output_dir = ROOT / "data" / "aug"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / f"nlpaug_{size}_{seed}.csv"
    )

    df = pd.read_csv(input_path)

    if output_path.exists():
        completed = pd.read_csv(output_path)
        records = completed.to_dict("records")
        completed_ids = set(completed["source_id"])

    else:
        records = []
        completed_ids = set()

    remaining = df[
        ~df["id"].isin(completed_ids)
    ]

    print("Dataset:", f"{size}_{seed}")
    print("Already completed:", len(completed_ids))
    print("Remaining:", len(remaining))

    start = time.perf_counter()

    for _, row in remaining.iterrows():
        row_seed = (
            seed * 100000 +
            int(row["id"].split("_")[-1])
        )

        random.seed(row_seed)
        np.random.seed(row_seed)
        torch.manual_seed(row_seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(row_seed)

        augmented = safe_contextual_augment(
            row["text"]
        )

        records.append({
            "id": f"nlpaug_{size}_{seed}_{row['id']}_0",
            "text": augmented,
            "label": row["label"],
            "source_id": row["id"]
        })

        if (
            len(records) % review_batch_size == 0
            or len(records) == len(df)
        ):
            temp_path = output_path.with_suffix(".tmp")

            pd.DataFrame(records).to_csv(
                temp_path,
                index=False
            )

            temp_path.replace(output_path)

            print(
                f"Progress: {len(records)}/{len(df)}"
            )

    result = pd.DataFrame(records)

    elapsed = time.perf_counter() - start

    print("Saved:", output_path)
    print("Runtime:", round(elapsed, 2), "seconds")
    print("Dataset shape:", result.shape)

    print(
        "Class distribution:",
        result["label"].value_counts().to_dict()
    )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--size",
        type=int,
        choices=[500, 1000]
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=[0, 1, 2]
    )

    parser.add_argument(
        "--review-batch-size",
        type=int,
        default=50
    )

    args = parser.parse_args()

    if (args.size is None) != (args.seed is None):
        parser.error(
            "--size and --seed must be supplied together"
        )

    if args.review_batch_size <= 0:
        parser.error(
            "--review-batch-size must be positive"
        )

    initialize_model()

    if args.size is not None:
        datasets = [(args.size, args.seed)]

    else:
        datasets = [
            (500, 0),
            (500, 1),
            (500, 2),
            (1000, 0),
            (1000, 1),
            (1000, 2)
        ]

    for size, seed in datasets:
        generate_contextual_dataset(
            size,
            seed,
            args.review_batch_size
        )

        print("=" * 80)


if __name__ == "__main__":
    main()

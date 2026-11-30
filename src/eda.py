import random
from functools import lru_cache
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

PROTECTED_WORDS = {
    "not", "no", "never", "neither", "nor",
    "n't", "cannot", "without", "hardly",
    "barely", "none", "nothing", "nobody"
}

detokenizer = TreebankWordDetokenizer()


@lru_cache(maxsize=50000)
def get_synonyms(word):
    synonyms = set()

    for synset in wordnet.synsets(word.lower()):
        for lemma in synset.lemmas():
            synonym = lemma.name().replace("_", " ").lower()

            if synonym != word.lower() and synonym.isalpha():
                if synonym not in PROTECTED_WORDS:
                    synonyms.add(synonym)

    return sorted(synonyms)


def eligible_word(word):
    return (
        word.isalpha()
        and len(word) > 2
        and word.lower() not in PROTECTED_WORDS
    )


def synonym_replacement(words, n, rng):
    new_words = words.copy()

    candidates = [
        i for i, word in enumerate(words)
        if eligible_word(word)
    ]

    rng.shuffle(candidates)
    replaced = 0

    for i in candidates:
        synonyms = get_synonyms(words[i])

        if synonyms:
            replacement = rng.choice(synonyms)

            if words[i][0].isupper():
                replacement = replacement.capitalize()

            new_words[i] = replacement
            replaced += 1

        if replaced >= n:
            break

    return new_words


def random_insertion(words, n, rng):
    new_words = words.copy()

    for _ in range(n):
        candidates = [
            word for word in new_words
            if eligible_word(word) and get_synonyms(word)
        ]

        if not candidates:
            break

        word = rng.choice(candidates)
        synonym = rng.choice(get_synonyms(word))
        position = rng.randint(0, len(new_words))

        new_words.insert(position, synonym)

    return new_words


def random_swap(words, n, rng):
    new_words = words.copy()

    candidates = [
        i for i, word in enumerate(new_words)
        if eligible_word(word)
    ]

    if len(candidates) < 2:
        return new_words

    for _ in range(n):
        i, j = rng.sample(candidates, 2)
        new_words[i], new_words[j] = new_words[j], new_words[i]

    return new_words


def random_deletion(words, p, rng):
    if len(words) <= 1:
        return words.copy()

    new_words = [
        word for word in words
        if not eligible_word(word) or rng.random() > p
    ]

    if not any(word.isalpha() for word in new_words):
        return words.copy()

    return new_words


def augment_text(text, method, rng, alpha=0.05):
    words = word_tokenize(text)

    eligible_count = sum(
        eligible_word(word) for word in words
    )

    if eligible_count == 0:
        return text

    n = max(1, int(alpha * eligible_count))

    if method == "sr":
        augmented = synonym_replacement(words, n, rng)

    elif method == "ri":
        augmented = random_insertion(words, n, rng)

    elif method == "rs":
        augmented = random_swap(words, n, rng)

    elif method == "rd":
        augmented = random_deletion(words, alpha, rng)

    else:
        raise ValueError(f"Unknown method: {method}")

    return detokenizer.detokenize(augmented)


def augment_dataset(df, size, seed, multiplier=1, alpha=0.05):
    rng = random.Random(seed)
    methods = ["sr", "ri", "rs", "rd"]
    rows = []

    for label in sorted(df["label"].unique()):
        subset = df[df["label"] == label]

        assignments = [
            methods[i % len(methods)]
            for i in range(len(subset) * multiplier)
        ]

        rng.shuffle(assignments)
        index = 0

        for row in subset.itertuples(index=False):
            for copy in range(multiplier):
                method = assignments[index]
                index += 1

                augmented = row.text

                for _ in range(10):
                    augmented = augment_text(
                        row.text, method, rng, alpha
                    )

                    if augmented != row.text:
                        break

                rows.append({
                    "id": f"eda_{size}_{seed}_{row.id}_{copy}",
                    "text": augmented,
                    "label": row.label,
                    "source_id": row.id,
                    "technique": method
                })

    return rows


if __name__ == "__main__":
    import argparse
    import time
    import pandas as pd
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--multiplier", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    if args.multiplier < 1 or not 0 < args.alpha <= 1:
        parser.error("Invalid multiplier or alpha")

    output_dir = Path("data/aug")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_examples = []
    start_time = time.perf_counter()

    for size in [500, 1000]:
        for seed in [0, 1, 2]:
            split_start = time.perf_counter()

            df = pd.read_csv(
                f"data/splits/{size}_{seed}.csv"
            )

            aug = pd.DataFrame(
                augment_dataset(
                    df, size, seed,
                    args.multiplier, args.alpha
                )
            )

            output_path = output_dir / f"eda_{size}_{seed}.csv"

            aug[["id", "text", "label", "source_id"]].to_csv(
                output_path, index=False
            )

            examples = aug.merge(
                df[["id", "text"]],
                left_on="source_id",
                right_on="id",
                suffixes=("_aug", "_original")
            )

            examples["size"] = size
            examples["seed"] = seed
            all_examples.append(examples)

            print(f"\nSaved: {output_path}")
            print("Rows:", len(aug))
            print("Labels:", aug["label"].value_counts().to_dict())
            print("Techniques:", aug["technique"].value_counts().to_dict())
            print("Runtime:", round(time.perf_counter() - split_start, 2), "seconds")

    examples = pd.concat(all_examples, ignore_index=True)

    sample = pd.concat([
        group.sample(n=5, random_state=42)
        for _, group in examples.groupby("technique")
    ], ignore_index=True)

    Path("results").mkdir(exist_ok=True)

    sample[[
        "source_id", "label", "technique",
        "size", "seed", "text_original", "text_aug"
    ]].to_csv("results/aug_examples_eda.csv", index=False)

    print("\nSaved 20 before-and-after examples")
    print("Total runtime:", round(time.perf_counter() - start_time, 2), "seconds")
    print("EDA generation complete")

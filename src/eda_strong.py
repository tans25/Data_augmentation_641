import random
import re
from functools import lru_cache

from nltk import pos_tag
from nltk.corpus import wordnet, stopwords
from nltk.tokenize import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer


ALPHA = 0.20

PROTECTED_WORDS = set(stopwords.words("english")) | {
    "not", "no", "never", "neither", "nor",
    "n't", "cannot", "without", "hardly",
    "barely", "none", "nothing", "nobody",
    "nowhere", "scarcely",
    "good", "bad", "great", "terrible", "excellent",
    "awful", "amazing", "horrible", "wonderful",
    "boring", "love", "hate", "hated", "loved",
    "best", "worst", "poor", "perfect", "stupid",
    "disappointing", "disappointed", "enjoy",
    "enjoyed", "liked", "disliked", "fantastic",
    "brilliant", "recommend", "favorite",
    "favourite", "waste", "masterpiece",
    "entertaining", "annoying", "beautiful",
    "ugly", "interesting", "dull"
}

POS_MAP = {
    "N": wordnet.NOUN,
    "V": wordnet.VERB,
    "J": wordnet.ADJ,
    "R": wordnet.ADV
}

detokenizer = TreebankWordDetokenizer()


def eligible_word(word, tag):
    return (
        word.isalpha()
        and len(word) > 2
        and word.islower()
        and word.lower() not in PROTECTED_WORDS
        and tag[:1] in POS_MAP
        and tag not in {"NNP", "NNPS"}
    )


@lru_cache(maxsize=50000)
def get_synonyms(word, tag):
    wn_pos = POS_MAP.get(tag[:1])

    if wn_pos is None:
        return []

    if tag not in {"NN", "VB", "JJ", "RB"}:
        return []

    candidates = {}

    for synset in wordnet.synsets(
        word.lower(), pos=wn_pos
    )[:1]:

        for lemma in synset.lemmas():
            synonym = lemma.name().lower()

            if (
                synonym != word.lower()
                and synonym.isalpha()
                and synonym not in PROTECTED_WORDS
                and lemma.count() >= 2
                and wordnet.morphy(synonym, wn_pos)
                != wordnet.morphy(word, wn_pos)
            ):
                candidates[synonym] = max(
                    candidates.get(synonym, 0),
                    lemma.count()
                )

    ranked = sorted(
        candidates,
        key=lambda x: (-candidates[x], x)
    )

    return ranked[:3]


def synonym_replacement(words, n, rng):
    result = words.copy()
    tagged = pos_tag(result)

    candidates = [
        i for i, (word, tag) in enumerate(tagged)
        if eligible_word(word, tag)
        and get_synonyms(word, tag)
    ]

    rng.shuffle(candidates)

    for i in candidates[:n]:
        word, tag = tagged[i]

        result[i] = rng.choice(
            get_synonyms(word, tag)
        )

    return result


def random_insertion(words, n, rng):
    result = words.copy()
    tagged = pos_tag(words)

    candidates = [
        (i, word, tag)
        for i, (word, tag) in enumerate(tagged)
        if eligible_word(word, tag)
        and get_synonyms(word, tag)
        and tag == "JJ"
        and i + 1 < len(tagged)
        and tagged[i + 1][1].startswith("NN")
    ]

    rng.shuffle(candidates)

    insertions = []

    for i, word, tag in candidates[:n]:
        synonym = rng.choice(
            get_synonyms(word, tag)
        )

        insertions.append((i + 1, synonym))

    for position, synonym in sorted(
        insertions, reverse=True
    ):
        result[position:position] = [",", synonym]

    return result


def random_swap(words, n, rng):
    result = words.copy()
    tagged = pos_tag(result)

    candidates = {
        i for i, (word, tag) in enumerate(tagged)
        if eligible_word(word, tag)
    }

    pairs = [
        (i, j)
        for i in sorted(candidates)
        for j in range(i + 1, min(i + 6, len(words)))
        if j in candidates
        and tagged[i][1] == tagged[j][1]
        and words[i].lower() != words[j].lower()
        and not any(
            not token.isalpha()
            or token.lower() in PROTECTED_WORDS
            for token in words[i + 1:j]
        )
    ]

    rng.shuffle(pairs)

    used = set()
    swapped = 0

    for i, j in pairs:
        if swapped >= n:
            break

        if i in used or j in used:
            continue

        result[i], result[j] = (
            result[j], result[i]
        )

        used.update([i, j])
        swapped += 1

    return result


def random_deletion(words, n, rng):
    tagged = pos_tag(words)

    candidates = [
        i for i, (word, tag) in enumerate(tagged)
        if eligible_word(word, tag)
        and tag in {"JJ", "RB"}
    ]

    rng.shuffle(candidates)

    removed = set(candidates[:n])

    return [
        word for i, word in enumerate(words)
        if i not in removed
    ]


def normalize_words(text):
    return re.findall(r"\w+", text.lower())


def augment_text(text, rng, alpha=ALPHA):
    words = word_tokenize(text)
    tagged = pos_tag(words)

    eligible_count = sum(
        eligible_word(word, tag)
        for word, tag in tagged
    )

    if eligible_count == 0:
        return text, []

    word_count = sum(
        word.isalpha() for word in words
    )

    budget = min(
        eligible_count,
        max(1, round(alpha * word_count))
    )

    weights = {
        "sr": 0.40,
        "ri": 0.20,
        "rs": 0.20,
        "rd": 0.20
    }

    allocations = {
        method: int(budget * weight)
        for method, weight in weights.items()
    }

    remaining = budget - sum(allocations.values())

    ranked = sorted(
        weights,
        key=lambda method: (
            budget * weights[method]
            - allocations[method]
        ),
        reverse=True
    )

    for method in ranked[:remaining]:
        allocations[method] += 1

    methods = [
        ("sr", synonym_replacement, 1),
        ("ri", random_insertion, 1),
        ("rs", random_swap, 2),
        ("rd", random_deletion, 1)
    ]

    rng.shuffle(methods)

    result = words.copy()
    applied = []
    unused_budget = 0

    for name, operation, cost in methods:
        allocation = allocations[name]
        n = allocation // cost

        if n == 0:
            unused_budget += allocation
            continue

        updated = operation(result, n, rng)

        if updated != result:
            applied.append(name)
            result = updated
            unused_budget += allocation % cost
        else:
            unused_budget += allocation

    if unused_budget > 0:
        updated = synonym_replacement(
            result, unused_budget, rng
        )

        if updated != result:
            result = updated

            if "sr" not in applied:
                applied.append("sr")

    augmented = detokenizer.detokenize(result)

    if normalize_words(augmented) == normalize_words(text):
        return text, []

    return augmented, applied


if __name__ == "__main__":
    import time
    import pandas as pd
    from pathlib import Path
    from collections import Counter

    output_dir = Path("data/aug")
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()
    total_rows = 0

    for size in [500, 1000]:
        for seed in [0, 1, 2]:
            split_start = time.perf_counter()
            rng = random.Random(seed)

            df = pd.read_csv(
                f"data/splits/{size}_{seed}.csv"
            )

            rows = []
            operation_counts = Counter()
            method_counts = Counter()

            original_texts = {
                tuple(normalize_words(text))
                for text in df["text"]
            }

            seen = set()

            print(f"\nGenerating: eda_strong_{size}_{seed}")
            print("Expected rows:", len(df), flush=True)

            for index, row in enumerate(
                df.itertuples(index=False), start=1
            ):
                for attempt in range(30):
                    augmented, methods = augment_text(
                        row.text, rng, ALPHA
                    )

                    normalized = tuple(
                        normalize_words(augmented)
                    )

                    if (
                        normalized
                        and normalized not in original_texts
                        and normalized not in seen
                    ):
                        break
                else:
                    raise RuntimeError(
                        f"Could not augment {row.id}"
                    )

                seen.add(normalized)

                rows.append({
                    "id": f"eda_strong_{size}_{seed}_{row.id}_0",
                    "text": augmented,
                    "label": row.label,
                    "source_id": row.id
                })

                operation_counts.update(methods)
                method_counts[len(methods)] += 1

                if index % 100 == 0 or index == len(df):
                    print(
                        f"Progress: {index}/{len(df)}",
                        flush=True
                    )

            aug = pd.DataFrame(rows)

            output_path = (
                output_dir /
                f"eda_strong_{size}_{seed}.csv"
            )

            aug.to_csv(output_path, index=False)

            total_rows += len(aug)

            print("\nSaved:", output_path)
            print("Rows:", len(aug))
            print("Labels:", aug["label"].value_counts().to_dict())
            print("Operation counts:", dict(operation_counts))
            print("Methods per review:", dict(sorted(method_counts.items())))
            print(
                "Runtime:",
                round(time.perf_counter() - split_start, 2),
                "seconds"
            )

    print("\nTotal augmented rows:", total_rows)
    print(
        "Total runtime:",
        round(time.perf_counter() - start_time, 2),
        "seconds"
    )
    print("Strong EDA generation complete")

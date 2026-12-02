import re
from difflib import SequenceMatcher


def restore_capitalization(original, augmented):
    pattern = r"\w+|[^\w\s]"

    original_tokens = re.findall(pattern, original)
    matches = list(re.finditer(pattern, augmented))

    augmented_tokens = [m.group() for m in matches]

    matcher = SequenceMatcher(
        None,
        [t.lower() for t in original_tokens],
        [t.lower() for t in augmented_tokens],
        autojunk=False
    )

    replacements = {}

    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            original_index = block.a + offset
            augmented_index = block.b + offset

            replacements[augmented_index] = (
                original_tokens[original_index]
            )

    result = augmented

    for index in reversed(range(len(matches))):
        if index in replacements:
            match = matches[index]

            result = (
                result[:match.start()]
                + replacements[index]
                + result[match.end():]
            )

    return result


def detokenize(text):
    text = re.sub(
        r"\b(\w+)\s*'\s*(s|m|re|ve|ll|d|t)\b",
        r"\1'\2",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r"\s+([.,!?;:%])", r"\1", text)

    text = re.sub(r"([(\[{])\s+", r"\1", text)
    text = re.sub(r"\s+([)\]}])", r"\1", text)

    text = re.sub(
        r'"\s+([^"]*?)\s+"',
        r'"\1"',
        text
    )

    text = re.sub(
        r"(?<!\w)'\s+([^']*?)\s+'(?!\w)",
        r"'\1'",
        text
    )

    text = re.sub(r"-\s+-\s+-", "---", text)
    text = re.sub(r"-\s+-", "--", text)

    text = re.sub(
        r"(?<=\w)\s+-\s+(?=\w)",
        "-",
        text
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def capitalize_sentences(text):
    text = re.sub(r"\bi\b", "I", text)

    text = re.sub(
        r'(^|[.!?]\s+)(["\']?)([a-z])',
        lambda m: (
            m.group(1)
            + m.group(2)
            + m.group(3).upper()
        ),
        text
    )

    return text


def clean_text(original, augmented):
    cleaned = restore_capitalization(
        original,
        augmented
    )

    cleaned = detokenize(cleaned)
    cleaned = capitalize_sentences(cleaned)

    return cleaned


if __name__ == "__main__":
    import pandas as pd
    import time
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]

    summary = []
    start = time.perf_counter()

    for size in [500, 1000]:
        for seed in [0, 1, 2]:

            original = pd.read_csv(
                root / "data" / "splits" /
                f"{size}_{seed}.csv"
            )

            augmented = pd.read_csv(
                root / "data" / "aug" /
                f"nlpaug_{size}_{seed}.csv"
            )

            original_lookup = original.set_index(
                "id"
            )["text"].to_dict()

            cleaned = augmented.copy()

            cleaned_texts = []
            modified_count = 0
            lexical_mismatches = 0

            print(f"\nProcessing: {size}_{seed}")

            for row in augmented.itertuples(index=False):

                original_text = original_lookup[row.source_id]

                result = clean_text(
                    original_text,
                    row.text
                )

                before_words = re.findall(
                    r"\w+", row.text.lower()
                )

                after_words = re.findall(
                    r"\w+", result.lower()
                )

                if before_words != after_words:
                    lexical_mismatches += 1
                    result = row.text

                if result != row.text:
                    modified_count += 1

                cleaned_texts.append(result)

                if len(cleaned_texts) % 100 == 0:
                    print(
                        f"Progress: {len(cleaned_texts)}/{size}"
                    )

            cleaned["text"] = cleaned_texts

            cleaned["id"] = cleaned["id"].str.replace(
                r"^nlpaug_",
                "nlpaug_clean_",
                regex=True
            )

            output_path = (
                root / "data" / "aug" /
                f"nlpaug_clean_{size}_{seed}.csv"
            )

            cleaned.to_csv(
                output_path,
                index=False
            )

            summary.append({
                "dataset": f"nlpaug_clean_{size}_{seed}",
                "total_rows": len(cleaned),
                "modified_rows": modified_count,
                "unmodified_rows": len(cleaned) - modified_count,
                "lexical_mismatch_fallbacks": lexical_mismatches
            })

            print("Modified reviews:", modified_count)
            print("Lexical mismatch fallbacks:", lexical_mismatches)
            print("Saved:", output_path.name)

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        root / "results" / "nlpaug_cleanup_summary.csv",
        index=False
    )

    print("\nOVERALL CLEANUP SUMMARY")
    print(summary_df.to_string(index=False))

    print("\nTotal reviews:", summary_df["total_rows"].sum())
    print("Total modified:", summary_df["modified_rows"].sum())
    print(
        "Total lexical mismatch fallbacks:",
        summary_df["lexical_mismatch_fallbacks"].sum()
    )

    print("Runtime:", round(time.perf_counter() - start, 2))
    print("Original nlpaug datasets unchanged")

import argparse
import re
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import MarianMTModel, MarianTokenizer


ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
OUTPUT_DIR = ROOT / "data" / "aug"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EN_FR_NAME = "Helsinki-NLP/opus-mt-en-fr"
FR_EN_NAME = "Helsinki-NLP/opus-mt-fr-en"


def load_models():
    global en_fr_tokenizer, fr_en_tokenizer
    global en_fr_model, fr_en_model

    en_fr_tokenizer = MarianTokenizer.from_pretrained(EN_FR_NAME)
    fr_en_tokenizer = MarianTokenizer.from_pretrained(FR_EN_NAME)

    en_fr_model = MarianMTModel.from_pretrained(EN_FR_NAME).to(DEVICE)
    fr_en_model = MarianMTModel.from_pretrained(FR_EN_NAME).to(DEVICE)

    en_fr_model.eval()
    fr_en_model.eval()

    print("Device:", DEVICE)
    print("Translation models loaded")


def split_text(text, max_tokens=100):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks = []
    current = ""

    for sentence in sentences:
        candidate = f"{current} {sentence}".strip()

        if len(en_fr_tokenizer.encode(candidate)) <= max_tokens:
            current = candidate
        else:
            if current:
                chunks.append(current)

            tokens = en_fr_tokenizer.encode(
                sentence,
                add_special_tokens=False
            )

            if len(tokens) > max_tokens - 2:
                for i in range(0, len(tokens), max_tokens - 2):
                    chunks.append(
                        en_fr_tokenizer.decode(
                            tokens[i:i + max_tokens - 2],
                            skip_special_tokens=True
                        )
                    )

                current = ""
            else:
                current = sentence

    if current:
        chunks.append(current)

    return chunks


def generate_translation(texts, tokenizer, model, fallback=False):
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=False
    ).to(DEVICE)

    if inputs["input_ids"].shape[1] > 512:
        raise ValueError("Input token limit exceeded")

    generation_args = {
        "max_length": 512,
        "num_beams": 4,
        "do_sample": False
    }

    if fallback:
        generation_args.update({
            "no_repeat_ngram_size": 3,
            "repetition_penalty": 1.2
        })

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            **generation_args
        )

    for output in outputs:
        length = (output != tokenizer.pad_token_id).sum().item()

        if length >= 511:
            raise ValueError("Possible output truncation detected")

    translations = tokenizer.batch_decode(
        outputs,
        skip_special_tokens=True
    )

    if any(not text.strip() for text in translations):
        raise ValueError("Empty translation detected")

    return translations


def translate_batch(texts, tokenizer, model):
    try:
        return generate_translation(
            texts, tokenizer, model
        )

    except ValueError as e:
        if str(e) != "Possible output truncation detected":
            raise

        if len(texts) > 1:
            midpoint = len(texts) // 2

            return (
                translate_batch(texts[:midpoint], tokenizer, model)
                + translate_batch(texts[midpoint:], tokenizer, model)
            )

        print("Using repetition-controlled fallback", flush=True)

        return generate_translation(
            texts,
            tokenizer,
            model,
            fallback=True
        )


def back_translate_reviews(texts, batch_size=16):
    all_chunks = []
    chunk_counts = []

    for text in texts:
        chunks = split_text(text)
        chunk_counts.append(len(chunks))
        all_chunks.extend(chunks)

    translated_chunks = []

    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i + batch_size]

        french = translate_batch(
            batch,
            en_fr_tokenizer,
            en_fr_model
        )

        for text in french:
            if len(fr_en_tokenizer.encode(text)) > 512:
                raise ValueError("French token limit exceeded")

        english = translate_batch(
            french,
            fr_en_tokenizer,
            fr_en_model
        )

        translated_chunks.extend(english)

    results = []
    start = 0

    for count in chunk_counts:
        results.append(
            " ".join(translated_chunks[start:start + count])
        )
        start += count

    return results


def generate_bt_dataset(size, seed, review_batch_size=50, batch_size=16):
    df = pd.read_csv(SPLIT_DIR / f"{size}_{seed}.csv")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"bt_{size}_{seed}.csv"

    columns = ["id", "text", "label", "source_id"]

    if output_path.exists():
        augmented = pd.read_csv(output_path)
    else:
        augmented = pd.DataFrame(columns=columns)

    completed_ids = set(augmented["source_id"])
    remaining = df[~df["id"].isin(completed_ids)]

    print(f"Dataset: {size}_{seed}")
    print(f"Already completed: {len(augmented)}")
    print(f"Remaining: {len(remaining)}")

    if remaining.empty:
        print("Dataset already completed")
        return augmented

    start = time.perf_counter()

    for i in range(0, len(remaining), review_batch_size):
        batch = remaining.iloc[i:i + review_batch_size]

        translations = back_translate_reviews(
            batch["text"].tolist(),
            batch_size=batch_size
        )

        new_rows = pd.DataFrame({
            "id": [
                f"bt_{size}_{seed}_{source_id}_0"
                for source_id in batch["id"]
            ],
            "text": translations,
            "label": batch["label"].tolist(),
            "source_id": batch["id"].tolist()
        })

        augmented = pd.concat(
            [augmented, new_rows],
            ignore_index=True
        )

        temp_path = output_path.with_suffix(".tmp")
        augmented.to_csv(temp_path, index=False)
        temp_path.replace(output_path)

        print(
            f"Completed: {len(augmented)}/{len(df)}",
            flush=True
        )

    elapsed = time.perf_counter() - start

    print("Saved:", output_path)
    print("Runtime:", round(elapsed, 2), "seconds")

    return augmented


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--size",
        type=int,
        choices=[500, 1000],
        default=None
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=[0, 1, 2],
        default=None
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--review-batch-size",
        type=int,
        default=50
    )

    args = parser.parse_args()

    sizes = [args.size] if args.size is not None else [500, 1000]
    seeds = [args.seed] if args.seed is not None else [0, 1, 2]

    load_models()

    for size in sizes:
        for seed in seeds:
            generate_bt_dataset(
                size=size,
                seed=seed,
                review_batch_size=args.review_batch_size,
                batch_size=args.batch_size
            )

            print("=" * 70)


if __name__ == "__main__":
    main()

"""Tokenize and numericalize all captions using the saved vocabulary."""

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from vocab import tokenize

ROOT = Path(__file__).resolve().parents[2]
CAPTIONS_PATH = ROOT / "data" / "raw" / "captions.txt"
VOCAB_PATH = ROOT / "data" / "processed" / "vocab.json"
OUTPUT_PATH = ROOT / "data" / "processed" / "captions.json"

MAX_LEN = 25  # excludes <start>/<end>, applied to the raw token sequence


def main() -> None:
    df = pd.read_csv(CAPTIONS_PATH)
    with open(VOCAB_PATH) as f:
        vocab = json.load(f)
    word_to_idx = vocab["word_to_idx"]

    start_id = word_to_idx["<start>"]
    end_id = word_to_idx["<end>"]
    unk_id = word_to_idx["<unk>"]

    processed = defaultdict(list)
    num_truncated = 0

    for image, caption in zip(df["image"], df["caption"]):
        tokens = tokenize(caption)
        if len(tokens) > MAX_LEN:
            tokens = tokens[:MAX_LEN]
            num_truncated += 1
        ids = [start_id] + [word_to_idx.get(t, unk_id) for t in tokens] + [end_id]
        processed[image].append(ids)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(processed, f)

    total_captions = sum(len(v) for v in processed.values())
    print(f"Images processed: {len(processed)}")
    print(f"Total captions processed: {total_captions}")
    print(f"Captions truncated to {MAX_LEN} tokens: {num_truncated}")
    print(f"Saved processed captions to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

"""Build a vocabulary from the training-set captions only, to avoid leakage."""

import json
import re
import string
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CAPTIONS_PATH = ROOT / "data" / "raw" / "captions.txt"
SPLITS_PATH = ROOT / "data" / "processed" / "splits.json"
OUTPUT_PATH = ROOT / "data" / "processed" / "vocab.json"

MIN_FREQ = 5
SPECIAL_TOKENS = ["<pad>", "<start>", "<end>", "<unk>"]

_PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]")


def tokenize(caption: str) -> list[str]:
    caption = caption.lower()
    caption = _PUNCT_RE.sub("", caption)
    return caption.split()


def main() -> None:
    df = pd.read_csv(CAPTIONS_PATH)
    with open(SPLITS_PATH) as f:
        splits = json.load(f)

    train_images = set(splits["train"])
    train_captions = df.loc[df["image"].isin(train_images), "caption"]

    counter = Counter()
    for caption in train_captions:
        counter.update(tokenize(caption))

    kept_words = sorted(w for w, c in counter.items() if c >= MIN_FREQ)

    idx_to_word = list(SPECIAL_TOKENS) + kept_words
    word_to_idx = {w: i for i, w in enumerate(idx_to_word)}

    vocab = {"word_to_idx": word_to_idx, "idx_to_word": idx_to_word}

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(vocab, f, indent=2)

    print(f"Training captions used: {len(train_captions)}")
    print(f"Unique raw tokens (train set): {len(counter)}")
    print(f"Words kept (freq >= {MIN_FREQ}): {len(kept_words)}")
    print(f"Final vocabulary size (incl. special tokens): {len(idx_to_word)}")
    print(f"Saved vocab to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

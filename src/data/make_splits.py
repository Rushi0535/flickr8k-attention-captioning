"""Create a reproducible train/val/test split over Flickr8k images."""

import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CAPTIONS_PATH = ROOT / "data" / "raw" / "captions.txt"
OUTPUT_PATH = ROOT / "data" / "processed" / "splits.json"

SEED = 42
TRAIN_FRAC = 0.85
VAL_FRAC = 0.05
TEST_FRAC = 0.10


def main() -> None:
    df = pd.read_csv(CAPTIONS_PATH)
    images = sorted(df["image"].unique().tolist())

    rng = random.Random(SEED)
    rng.shuffle(images)

    n = len(images)
    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)

    train = images[:n_train]
    val = images[n_train : n_train + n_val]
    test = images[n_train + n_val :]

    splits = {"train": train, "val": val, "test": test}

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(splits, f, indent=2)

    print(f"Total images: {n}")
    print(f"Train: {len(train)} ({len(train) / n:.1%})")
    print(f"Val:   {len(val)} ({len(val) / n:.1%})")
    print(f"Test:  {len(test)} ({len(test) / n:.1%})")
    print(f"Saved splits to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

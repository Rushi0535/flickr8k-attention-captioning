"""Exploratory data analysis for the Flickr8k captions file."""

import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CAPTIONS_PATH = ROOT / "data" / "raw" / "captions.txt"
FIGURE_PATH = ROOT / "reports" / "figures" / "caption_length_distribution.png"


def load_captions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def main() -> None:
    df = load_captions(CAPTIONS_PATH)

    num_unique_images = df["image"].nunique()
    captions_per_image = df.groupby("image").size()

    word_counts = df["caption"].str.split().apply(len)
    vocab = set()
    for caption in df["caption"]:
        vocab.update(word.lower() for word in caption.split())

    print(f"Total caption rows: {len(df)}")
    print(f"Number of unique images: {num_unique_images}")
    print(
        "Captions per image - min: "
        f"{captions_per_image.min()}, max: {captions_per_image.max()}, "
        f"mean: {captions_per_image.mean():.2f}"
    )
    print(
        "Caption length (words) - min: "
        f"{word_counts.min()}, max: {word_counts.max()}, "
        f"mean: {word_counts.mean():.2f}"
    )
    print(f"Vocabulary size (unique words): {len(vocab)}")

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.hist(word_counts, bins=range(word_counts.min(), word_counts.max() + 2))
    plt.xlabel("Caption length (words)")
    plt.ylabel("Number of captions")
    plt.title("Caption Length Distribution")
    plt.tight_layout()
    plt.savefig(FIGURE_PATH)
    plt.close()
    print(f"Saved histogram to {FIGURE_PATH}")

    print("\nSample captions (5 random images):")
    sample_images = random.sample(sorted(df["image"].unique()), 5)
    for image in sample_images:
        print(f"\n{image}")
        for caption in df.loc[df["image"] == image, "caption"]:
            print(f"  - {caption}")


if __name__ == "__main__":
    main()

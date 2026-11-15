"""Sanity check: build a train DataLoader and inspect one batch."""

import json
from pathlib import Path

from torch.utils.data import DataLoader

from dataset import Flickr8kDataset, make_collate_fn

ROOT = Path(__file__).resolve().parents[2]
VOCAB_PATH = ROOT / "data" / "processed" / "vocab.json"


def main() -> None:
    with open(VOCAB_PATH) as f:
        vocab = json.load(f)
    idx_to_word = vocab["idx_to_word"]

    dataset = Flickr8kDataset("train")
    collate_fn = make_collate_fn()
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)

    image_features, captions, lengths = next(iter(loader))

    print(f"Dataset size (train): {len(dataset)}")
    print(f"Image features batch shape: {tuple(image_features.shape)}")
    print(f"Padded captions batch shape: {tuple(captions.shape)}")
    print(f"Lengths: {lengths.tolist()}")

    decoded = [idx_to_word[idx] for idx in captions[0].tolist()]
    print(f"\nDecoded caption[0] (length {lengths[0].item()}):")
    print(" ".join(decoded))


if __name__ == "__main__":
    main()

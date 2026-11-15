"""Sanity check: run one batch through the baseline model and confirm output shape."""

import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data"))

from dataset import Flickr8kDataset, make_collate_fn  # noqa: E402
from baseline import BaselineCaptioningModel  # noqa: E402

VOCAB_PATH = ROOT / "data" / "processed" / "vocab.json"


def main() -> None:
    with open(VOCAB_PATH) as f:
        vocab = json.load(f)
    vocab_size = len(vocab["idx_to_word"])

    dataset = Flickr8kDataset("train")
    collate_fn = make_collate_fn()
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)

    image_features, captions, lengths = next(iter(loader))

    model = BaselineCaptioningModel(vocab_size=vocab_size)
    model.eval()

    logits = model(image_features, captions)

    batch_size, seq_len_in = captions.shape
    expected_seq_len = seq_len_in + 1  # +1 for the image-vector timestep

    print(f"Vocab size: {vocab_size}")
    print(f"Input captions shape: {tuple(captions.shape)}")
    print(f"Output logits shape: {tuple(logits.shape)}")
    print(f"Expected shape: ({batch_size}, {expected_seq_len}, {vocab_size})")
    assert logits.shape == (batch_size, expected_seq_len, vocab_size), "Shape mismatch!"
    print("Forward pass OK: shapes match.")


if __name__ == "__main__":
    main()

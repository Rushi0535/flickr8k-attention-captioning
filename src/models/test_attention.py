"""Sanity check: teacher-forced forward pass and greedy generation for the attention model."""

import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data"))

from dataset import Flickr8kDataset, make_collate_fn  # noqa: E402
from attention import AttentionCaptioningModel  # noqa: E402

VOCAB_PATH = ROOT / "data" / "processed" / "vocab.json"


def main() -> None:
    with open(VOCAB_PATH) as f:
        vocab = json.load(f)
    vocab_size = len(vocab["idx_to_word"])

    dataset = Flickr8kDataset("train")
    collate_fn = make_collate_fn()
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)

    image_features, captions, lengths = next(iter(loader))

    model = AttentionCaptioningModel(vocab_size=vocab_size)
    model.eval()

    logits, alphas = model(image_features, captions)

    batch_size, seq_len = captions.shape
    expected_logits_shape = (batch_size, seq_len - 1, vocab_size)
    expected_alphas_shape = (batch_size, seq_len - 1, 49)

    print("=== Teacher-forced forward pass ===")
    print(f"Vocab size: {vocab_size}")
    print(f"Input captions shape: {tuple(captions.shape)}")
    print(f"Output logits shape: {tuple(logits.shape)} (expected {expected_logits_shape})")
    print(f"Attention weights shape: {tuple(alphas.shape)} (expected {expected_alphas_shape})")
    assert logits.shape == expected_logits_shape, "Logits shape mismatch!"
    assert alphas.shape == expected_alphas_shape, "Attention shape mismatch!"
    print("Forward pass OK: shapes match.")

    print("\n=== Greedy generation sanity check ===")
    val_dataset = Flickr8kDataset("val")
    image_feature, _, filename = val_dataset[0]
    predicted_ids, attention_grids = model.generate(image_feature, vocab, max_len=25)

    print(f"Image: {filename}")
    print(f"Predicted token ids ({len(predicted_ids)}): {predicted_ids}")
    print(f"Number of attention grids: {len(attention_grids)}")
    print(f"Each attention grid shape: {attention_grids[0].shape}")
    assert len(attention_grids) == len(predicted_ids), "Mismatch between tokens and attention grids!"
    print("Generation OK: token list and attention grid list match in length.")


if __name__ == "__main__":
    main()

"""Train the attention-based CNN+LSTM captioning model."""

import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "src" / "models"))

from dataset import Flickr8kDataset, make_collate_fn  # noqa: E402
from attention import AttentionCaptioningModel  # noqa: E402

VOCAB_PATH = ROOT / "data" / "processed" / "vocab.json"
CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
LOG_DIR = ROOT / "outputs" / "logs"
LOG_PATH = LOG_DIR / "attention_training_log.csv"

BATCH_SIZE = 64
NUM_EPOCHS = 20
LR = 3e-4

# Same 5 validation images used in the baseline qualitative check, for a direct comparison.
QUALITATIVE_FILENAMES = [
    "486712504_36be449055.jpg",
    "3737539561_d1dc161040.jpg",
    "1260816604_570fc35836.jpg",
    "3560977956_e08d2cd531.jpg",
    "3676460610_8c52e8a355.jpg",
]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, optimizer, device, pad_id, train: bool) -> float:
    model.train(train)
    total_loss = 0.0
    total_tokens = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            image_features, captions = batch[0], batch[1]
            image_features = image_features.to(device)
            captions = captions.to(device)

            logits, _ = model(image_features, captions)  # (batch, L-1, vocab)
            targets = captions[:, 1:]  # (batch, L-1)
            vocab_size = logits.size(-1)
            loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            num_tokens = (targets != pad_id).sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    return total_loss / total_tokens


def decode(ids, idx_to_word, start_id, end_id, pad_id) -> str:
    words = []
    for i in ids:
        if i in (start_id, pad_id):
            continue
        if i == end_id:
            break
        words.append(idx_to_word[i])
    return " ".join(words)


def qualitative_check(model, val_dataset, vocab, device) -> None:
    idx_to_word = vocab["idx_to_word"]
    word_to_idx = vocab["word_to_idx"]
    start_id = word_to_idx["<start>"]
    end_id = word_to_idx["<end>"]
    pad_id = word_to_idx["<pad>"]

    model.eval()
    filename_to_idx = {fn: i for i, fn in enumerate(val_dataset.image_filenames)}

    print("\n=== Qualitative check (same 5 val images as baseline, best checkpoint) ===")
    for filename in QUALITATIVE_FILENAMES:
        idx = filename_to_idx[filename]
        image_feature, _, _ = val_dataset[idx]
        references = val_dataset.captions[filename]

        predicted_ids, _ = model.generate(image_feature, vocab, max_len=25)
        generated_text = decode(predicted_ids, idx_to_word, start_id, end_id, pad_id)

        print(f"\nImage: {filename}")
        print("References:")
        for ref in references:
            print(f"  - {decode(ref, idx_to_word, start_id, end_id, pad_id)}")
        print(f"Generated: {generated_text}")


def main() -> None:
    device = get_device()
    print(f"Using device: {device}")

    with open(VOCAB_PATH) as f:
        vocab = json.load(f)
    pad_id = vocab["word_to_idx"]["<pad>"]
    vocab_size = len(vocab["idx_to_word"])

    collate_fn = make_collate_fn()
    train_dataset = Flickr8kDataset("train")
    val_dataset = Flickr8kDataset("val")
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )

    model = AttentionCaptioningModel(vocab_size=vocab_size).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    rows = []

    for epoch in range(1, NUM_EPOCHS + 1):
        start = time.time()
        train_loss = run_epoch(
            model, train_loader, criterion, optimizer, device, pad_id, train=True
        )
        val_loss = run_epoch(
            model, val_loader, criterion, optimizer, device, pad_id, train=False
        )
        elapsed = time.time() - start

        print(
            f"Epoch {epoch:2d}/{NUM_EPOCHS} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | time={elapsed:.1f}s"
        )

        rows.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "time_sec": elapsed}
        )

        torch.save(model.state_dict(), CHECKPOINT_DIR / "attention_last.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CHECKPOINT_DIR / "attention_best.pt")
            print(f"  New best val loss: {best_val_loss:.4f} -> saved attention_best.pt")

    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "time_sec"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved training log to {LOG_PATH}")

    model.load_state_dict(torch.load(CHECKPOINT_DIR / "attention_best.pt", map_location=device))
    qualitative_check(model, val_dataset, vocab, device)


if __name__ == "__main__":
    main()

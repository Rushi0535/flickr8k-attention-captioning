"""Formal BLEU/CIDEr evaluation of the baseline and attention models on the test split."""

import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data"))
sys.path.insert(0, str(ROOT / "src" / "models"))

from dataset import Flickr8kDataset  # noqa: E402
from vocab import tokenize  # noqa: E402
from baseline import BaselineCaptioningModel  # noqa: E402
from attention import AttentionCaptioningModel  # noqa: E402

SPLITS_PATH = ROOT / "data" / "processed" / "splits.json"
RAW_CAPTIONS_PATH = ROOT / "data" / "raw" / "captions.txt"
VOCAB_PATH = ROOT / "data" / "processed" / "vocab.json"
CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
REPORTS_DIR = ROOT / "reports"
METRICS_PATH = REPORTS_DIR / "results_metrics.json"
TABLE_PATH = REPORTS_DIR / "results_table.md"
CAPTIONS_OUT_PATH = REPORTS_DIR / "generated_captions.json"

MAX_LEN = 25


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_reference_captions(test_images: list) -> dict:
    """Build cleaned (lowercased, punctuation-stripped) reference captions, no vocab/<unk>."""
    df = pd.read_csv(RAW_CAPTIONS_PATH)
    test_set = set(test_images)
    df = df[df["image"].isin(test_set)]

    references = {}
    for image, caption in zip(df["image"], df["caption"]):
        tokens = tokenize(caption)
        references.setdefault(image, []).append(" ".join(tokens))
    return references


def decode_ids(ids, idx_to_word, start_id, end_id, pad_id) -> str:
    words = []
    for i in ids:
        if i in (start_id, pad_id):
            continue
        if i == end_id:
            break
        words.append(idx_to_word[i])
    return " ".join(words)


def generate_all_captions(model, dataset, vocab) -> dict:
    idx_to_word = vocab["idx_to_word"]
    word_to_idx = vocab["word_to_idx"]
    start_id = word_to_idx["<start>"]
    end_id = word_to_idx["<end>"]
    pad_id = word_to_idx["<pad>"]

    model.eval()
    captions = {}
    for idx in range(len(dataset)):
        image_feature, _, filename = dataset[idx]
        result = model.generate(image_feature, vocab, max_len=MAX_LEN)
        predicted_ids = result[0] if isinstance(result, tuple) else result
        captions[filename] = decode_ids(predicted_ids, idx_to_word, start_id, end_id, pad_id)
    return captions


def score(references: dict, hypotheses: dict) -> dict:
    # pycocoevalcap expects {image_id: [caption, ...]}
    gts = {k: v for k, v in references.items()}
    res = {k: [v] for k, v in hypotheses.items()}

    bleu_scorer = Bleu(4)
    bleu_scores, _ = bleu_scorer.compute_score(gts, res)

    cider_scorer = Cider()
    cider_score, _ = cider_scorer.compute_score(gts, res)

    return {
        "BLEU-1": bleu_scores[0],
        "BLEU-2": bleu_scores[1],
        "BLEU-3": bleu_scores[2],
        "BLEU-4": bleu_scores[3],
        "CIDEr": cider_score,
    }


def main() -> None:
    device = get_device()
    print(f"Using device: {device}")

    with open(SPLITS_PATH) as f:
        splits = json.load(f)
    test_images = splits["test"]
    print(f"Test images: {len(test_images)}")

    with open(VOCAB_PATH) as f:
        vocab = json.load(f)
    vocab_size = len(vocab["idx_to_word"])

    references = load_reference_captions(test_images)
    print(f"Reference images: {len(references)}")

    test_dataset = Flickr8kDataset("test")

    start = time.time()
    baseline_model = BaselineCaptioningModel(vocab_size=vocab_size).to(device)
    baseline_model.load_state_dict(
        torch.load(CHECKPOINT_DIR / "baseline_best.pt", map_location=device)
    )
    baseline_captions = generate_all_captions(baseline_model, test_dataset, vocab)
    print(f"Baseline captions generated: {len(baseline_captions)} ({time.time() - start:.1f}s)")

    start = time.time()
    attention_model = AttentionCaptioningModel(vocab_size=vocab_size).to(device)
    attention_model.load_state_dict(
        torch.load(CHECKPOINT_DIR / "attention_best.pt", map_location=device)
    )
    attention_captions = generate_all_captions(attention_model, test_dataset, vocab)
    print(f"Attention captions generated: {len(attention_captions)} ({time.time() - start:.1f}s)")

    baseline_scores = score(references, baseline_captions)
    attention_scores = score(references, attention_captions)

    print("\n=== Comparison (test set, n={}) ===".format(len(test_images)))
    header = f"{'Metric':<10} {'Baseline':>10} {'Attention':>10}"
    print(header)
    print("-" * len(header))
    for metric in ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "CIDEr"]:
        print(f"{metric:<10} {baseline_scores[metric]:>10.4f} {attention_scores[metric]:>10.4f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {"baseline": baseline_scores, "attention": attention_scores}
    with open(METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved metrics to {METRICS_PATH}")

    table_lines = [
        "| Metric | Baseline | Attention |",
        "|---|---|---|",
    ]
    for metric in ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "CIDEr"]:
        table_lines.append(
            f"| {metric} | {baseline_scores[metric]:.4f} | {attention_scores[metric]:.4f} |"
        )
    with open(TABLE_PATH, "w") as f:
        f.write("\n".join(table_lines) + "\n")
    print(f"Saved markdown table to {TABLE_PATH}")

    generated = {}
    for filename in test_images:
        generated[filename] = {
            "baseline": baseline_captions[filename],
            "attention": attention_captions[filename],
            "references": references[filename],
        }
    with open(CAPTIONS_OUT_PATH, "w") as f:
        json.dump(generated, f, indent=2)
    print(f"Saved generated captions to {CAPTIONS_OUT_PATH}")


if __name__ == "__main__":
    main()

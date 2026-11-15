"""Overlay per-word attention heatmaps for a handful of example images."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))

from attention import AttentionCaptioningModel  # noqa: E402

IMAGES_DIR = ROOT / "data" / "raw" / "Images"
FEATURES_PATH = ROOT / "data" / "processed" / "image_features.pt"
VOCAB_PATH = ROOT / "data" / "processed" / "vocab.json"
CHECKPOINT_PATH = ROOT / "outputs" / "checkpoints" / "attention_best.pt"
FIGURES_DIR = ROOT / "reports" / "figures"

# Same 5 images used in the baseline/attention qualitative checks (val split),
# "1260816604_570fc35836.jpg" is the degenerate-repetition case from the attention
# model's qualitative output. A 6th, distinct test-split image is added to round
# out to 6 (a case where the attention model emitted <unk>).
TARGET_FILENAMES = [
    "486712504_36be449055.jpg",
    "3737539561_d1dc161040.jpg",
    "1260816604_570fc35836.jpg",
    "3560977956_e08d2cd531.jpg",
    "3676460610_8c52e8a355.jpg",
    "3153067758_53f003b1df.jpg",
]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def decode_words_with_grids(predicted_ids, attention_grids, vocab):
    idx_to_word = vocab["idx_to_word"]
    end_id = vocab["word_to_idx"]["<end>"]
    words, grids = [], []
    for pid, grid in zip(predicted_ids, attention_grids):
        if pid == end_id:
            break
        words.append(idx_to_word[pid])
        grids.append(grid)
    return words, grids


def upsample_grid(grid: np.ndarray, size: tuple) -> np.ndarray:
    tensor = torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0)
    upsampled = F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)
    arr = upsampled.squeeze().numpy()
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    return arr


def plot_attention(filename: str, words: list, grids: list, image_path: Path, output_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    image_arr = np.array(image)

    num_words = max(1, len(words))
    ncols = min(5, num_words)
    nrows = (num_words + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows))
    axes = np.atleast_1d(axes).reshape(-1)

    for i, (word, grid) in enumerate(zip(words, grids)):
        heatmap = upsample_grid(grid, (height, width))
        ax = axes[i]
        ax.imshow(image_arr)
        ax.imshow(heatmap, cmap="jet", alpha=0.5)
        ax.set_title(word, fontsize=10)
        ax.axis("off")

    for j in range(len(words), len(axes)):
        axes[j].axis("off")

    fig.suptitle(filename)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def main() -> None:
    device = get_device()
    print(f"Using device: {device}")

    with open(VOCAB_PATH) as f:
        vocab = json.load(f)
    vocab_size = len(vocab["idx_to_word"])

    model = AttentionCaptioningModel(vocab_size=vocab_size).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    all_features = torch.load(FEATURES_PATH, map_location="cpu")

    assert len(set(TARGET_FILENAMES)) == 6, "Need 6 distinct images"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for filename in TARGET_FILENAMES:
        image_feature = all_features[filename]
        predicted_ids, attention_grids = model.generate(image_feature, vocab, max_len=25)
        words, grids = decode_words_with_grids(predicted_ids, attention_grids, vocab)

        output_path = FIGURES_DIR / f"attention_heatmap_{Path(filename).stem}.png"
        plot_attention(filename, words, grids, IMAGES_DIR / filename, output_path)
        print(f"Saved {output_path} ({len(words)} words: {' '.join(words)})")


if __name__ == "__main__":
    main()

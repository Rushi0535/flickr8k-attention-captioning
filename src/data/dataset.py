"""PyTorch Dataset for Flickr8k image features + tokenized captions."""

import json
import random
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
SPLITS_PATH = ROOT / "data" / "processed" / "splits.json"
FEATURES_PATH = ROOT / "data" / "processed" / "image_features.pt"
CAPTIONS_PATH = ROOT / "data" / "processed" / "captions.json"
VOCAB_PATH = ROOT / "data" / "processed" / "vocab.json"


class Flickr8kDataset(Dataset):
    def __init__(self, split: str):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        self.split = split

        with open(SPLITS_PATH) as f:
            splits = json.load(f)
        self.image_filenames = splits[split]

        self.features = torch.load(FEATURES_PATH, map_location="cpu")
        with open(CAPTIONS_PATH) as f:
            self.captions = json.load(f)

    def __len__(self) -> int:
        return len(self.image_filenames)

    def __getitem__(self, idx: int):
        filename = self.image_filenames[idx]
        image_feature = self.features[filename]
        caption_options = self.captions[filename]

        if self.split == "train":
            caption = random.choice(caption_options)
        else:
            # Deterministic for val/test; all 5 references stay available via
            # self.captions[filename] for evaluation.
            caption = caption_options[0]

        caption_tensor = torch.tensor(caption, dtype=torch.long)

        if self.split == "train":
            return image_feature, caption_tensor
        return image_feature, caption_tensor, filename


def make_collate_fn(vocab_path: Path = VOCAB_PATH):
    with open(vocab_path) as f:
        vocab = json.load(f)
    pad_id = vocab["word_to_idx"]["<pad>"]

    def collate_fn(batch):
        has_filename = len(batch[0]) == 3

        if has_filename:
            image_features, captions, filenames = zip(*batch)
        else:
            image_features, captions = zip(*batch)
            filenames = None

        image_batch = torch.stack(image_features, dim=0)
        lengths = torch.tensor([len(c) for c in captions], dtype=torch.long)
        padded_captions = pad_sequence(captions, batch_first=True, padding_value=pad_id)

        if filenames is not None:
            return image_batch, padded_captions, lengths, filenames
        return image_batch, padded_captions, lengths

    return collate_fn

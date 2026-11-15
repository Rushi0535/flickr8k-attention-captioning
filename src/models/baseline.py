"""Baseline CNN+LSTM captioning model (no attention)."""

import torch
import torch.nn as nn

EMBED_DIM = 256
HIDDEN_DIM = 512


class EncoderCNN(nn.Module):
    """Mean-pools the precomputed (2048, 7, 7) feature map and projects it to embed_dim."""

    def __init__(self, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.project = nn.Linear(2048, embed_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: (batch, 2048, 7, 7) -> (batch, 2048)
        pooled = features.mean(dim=[2, 3])
        return self.project(pooled)  # (batch, embed_dim)


class DecoderLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=1, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, image_vec: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        # image_vec: (batch, embed_dim), captions: (batch, seq_len)
        caption_embeds = self.embedding(captions)  # (batch, seq_len, embed_dim)
        inputs = torch.cat([image_vec.unsqueeze(1), caption_embeds], dim=1)
        lstm_out, _ = self.lstm(inputs)  # (batch, seq_len + 1, hidden_dim)
        return self.output(lstm_out)  # (batch, seq_len + 1, vocab_size)


class BaselineCaptioningModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.encoder = EncoderCNN(embed_dim)
        self.decoder = DecoderLSTM(vocab_size, embed_dim, hidden_dim)

    def forward(self, image_features: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        image_vec = self.encoder(image_features)
        return self.decoder(image_vec, captions)

    @torch.no_grad()
    def generate(self, image_feature: torch.Tensor, vocab: dict, max_len: int = 25) -> list:
        """Greedy-decode a caption for a single image feature map."""
        self.eval()
        device = next(self.parameters()).device

        if image_feature.dim() == 3:
            image_feature = image_feature.unsqueeze(0)
        image_feature = image_feature.to(device)

        start_id = vocab["word_to_idx"]["<start>"]
        end_id = vocab["word_to_idx"]["<end>"]

        image_vec = self.encoder(image_feature)  # (1, embed_dim)

        # First timestep: feed the image vector (mirrors training), discard its logits.
        lstm_input = image_vec.unsqueeze(1)  # (1, 1, embed_dim)
        _, hidden = self.decoder.lstm(lstm_input)

        current_token = torch.tensor([[start_id]], device=device)
        predicted_ids = []

        for _ in range(max_len):
            embed = self.decoder.embedding(current_token)  # (1, 1, embed_dim)
            output, hidden = self.decoder.lstm(embed, hidden)
            logits = self.decoder.output(output.squeeze(1))  # (1, vocab_size)
            predicted = logits.argmax(dim=-1)  # (1,)
            predicted_id = predicted.item()

            predicted_ids.append(predicted_id)
            if predicted_id == end_id:
                break

            current_token = predicted.unsqueeze(1)  # (1, 1)

        return predicted_ids

"""Attention-based CNN+LSTM captioning model (Bahdanau-style additive attention)."""

import torch
import torch.nn as nn

EMBED_DIM = 256
HIDDEN_DIM = 512
ATTENTION_DIM = 256
NUM_PIXELS = 49  # 7 x 7 spatial grid


class AdditiveAttention(nn.Module):
    """Bahdanau-style additive attention over spatial CNN features."""

    def __init__(self, feature_dim: int = 2048, hidden_dim: int = HIDDEN_DIM, attention_dim: int = ATTENTION_DIM):
        super().__init__()
        self.encoder_att = nn.Linear(feature_dim, attention_dim)
        self.decoder_att = nn.Linear(hidden_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)

    def forward(self, spatial_features: torch.Tensor, hidden: torch.Tensor):
        # spatial_features: (batch, 49, 2048), hidden: (batch, 512)
        att1 = self.encoder_att(spatial_features)  # (batch, 49, attention_dim)
        att2 = self.decoder_att(hidden).unsqueeze(1)  # (batch, 1, attention_dim)
        scores = self.full_att(torch.tanh(att1 + att2)).squeeze(2)  # (batch, 49)
        weights = torch.softmax(scores, dim=1)  # (batch, 49)
        context = (spatial_features * weights.unsqueeze(2)).sum(dim=1)  # (batch, 2048)
        return context, weights


class SpatialEncoderCNN(nn.Module):
    """Reshapes the precomputed (2048, 7, 7) feature map into spatial + mean-pooled views."""

    def forward(self, features: torch.Tensor):
        # features: (batch, 2048, 7, 7)
        batch_size, feature_dim = features.size(0), features.size(1)
        spatial = features.view(batch_size, feature_dim, -1).permute(0, 2, 1)  # (batch, 49, 2048)
        mean = features.mean(dim=[2, 3])  # (batch, 2048)
        return spatial, mean


class AttentionDecoderLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = HIDDEN_DIM,
        attention_dim: int = ATTENTION_DIM,
        feature_dim: int = 2048,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.attention = AdditiveAttention(feature_dim, hidden_dim, attention_dim)
        self.init_h = nn.Linear(feature_dim, hidden_dim)
        self.init_c = nn.Linear(feature_dim, hidden_dim)
        self.lstm_cell = nn.LSTMCell(embed_dim + feature_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def init_hidden_state(self, mean_features: torch.Tensor):
        h = torch.tanh(self.init_h(mean_features))
        c = torch.tanh(self.init_c(mean_features))
        return h, c

    def forward(self, spatial_features: torch.Tensor, mean_features: torch.Tensor, captions: torch.Tensor):
        batch_size, seq_len = captions.shape
        h, c = self.init_hidden_state(mean_features)
        embeddings = self.embedding(captions)  # (batch, seq_len, embed_dim)

        logits_list = []
        alpha_list = []
        for t in range(seq_len - 1):
            context, alpha = self.attention(spatial_features, h)
            lstm_input = torch.cat([embeddings[:, t, :], context], dim=1)
            h, c = self.lstm_cell(lstm_input, (h, c))
            logits_list.append(self.output(h))
            alpha_list.append(alpha)

        logits = torch.stack(logits_list, dim=1)  # (batch, seq_len - 1, vocab)
        alphas = torch.stack(alpha_list, dim=1)  # (batch, seq_len - 1, 49)
        return logits, alphas


class AttentionCaptioningModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = HIDDEN_DIM,
        attention_dim: int = ATTENTION_DIM,
    ):
        super().__init__()
        self.encoder = SpatialEncoderCNN()
        self.decoder = AttentionDecoderLSTM(vocab_size, embed_dim, hidden_dim, attention_dim)

    def forward(self, image_features: torch.Tensor, captions: torch.Tensor):
        spatial, mean = self.encoder(image_features)
        return self.decoder(spatial, mean, captions)

    @torch.no_grad()
    def generate(self, image_feature: torch.Tensor, vocab: dict, max_len: int = 25):
        """Greedy-decode a caption, returning token ids and per-step (7, 7) attention maps."""
        self.eval()
        device = next(self.parameters()).device

        if image_feature.dim() == 3:
            image_feature = image_feature.unsqueeze(0)
        image_feature = image_feature.to(device)

        spatial, mean = self.encoder(image_feature)  # (1, 49, 2048), (1, 2048)
        h, c = self.decoder.init_hidden_state(mean)

        start_id = vocab["word_to_idx"]["<start>"]
        end_id = vocab["word_to_idx"]["<end>"]

        current_token = torch.tensor([[start_id]], device=device)
        predicted_ids = []
        attention_grids = []

        for _ in range(max_len):
            embed = self.decoder.embedding(current_token).squeeze(1)  # (1, embed_dim)
            context, alpha = self.decoder.attention(spatial, h)  # (1, 2048), (1, 49)
            lstm_input = torch.cat([embed, context], dim=1)
            h, c = self.decoder.lstm_cell(lstm_input, (h, c))
            logits = self.decoder.output(h)  # (1, vocab_size)
            predicted = logits.argmax(dim=-1)  # (1,)
            predicted_id = predicted.item()

            attention_grids.append(alpha.squeeze(0).view(7, 7).cpu().numpy())
            predicted_ids.append(predicted_id)

            if predicted_id == end_id:
                break

            current_token = predicted.unsqueeze(1)

        return predicted_ids, attention_grids

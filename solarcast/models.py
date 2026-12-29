"""LSTM и Transformer. Вход (B, 48, F), выход (B, 24)."""
import math

import torch
from torch import nn

from .data import HORIZON


class LSTMForecaster(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -HORIZON:]).squeeze(-1)


class TransformerForecaster(nn.Module):
    """Кодировщик Transformer: каждый час – отдельный элемент последовательности."""

    def __init__(self, n_features: int, dim: int = 64, heads: int = 4, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(n_features, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
        self.head = nn.Linear(dim, 1)
        pos = torch.arange(2 * HORIZON)[:, None]
        freq = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(2 * HORIZON, dim)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.head(self.encoder(self.inp(x) + self.pe)[:, -HORIZON:]).squeeze(-1)


def build_model(cfg: dict, n_features: int) -> nn.Module:
    cfg = dict(cfg)
    kind = {"lstm": LSTMForecaster, "transformer": TransformerForecaster}
    return kind[cfg.pop("name")](n_features, **cfg)

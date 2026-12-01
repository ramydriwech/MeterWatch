from __future__ import annotations

import math
import warnings
from typing import Any, Mapping

warnings.filterwarnings(
    "ignore",
    message=r"enable_nested_tensor is True, but self\.use_nested_tensor is False.*",
    category=UserWarning,
)

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class LSTMTransformerAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        window_size: int,
        latent_dim: int = 64,
        lstm_units: tuple[int, int] = (128, 64),
        num_heads: int = 4,
        ff_dim: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        u0, u1 = lstm_units
        self.enc_lstm1 = nn.LSTM(input_dim, u0, batch_first=True)
        self.enc_ln1 = nn.LayerNorm(u0)
        self.pos_enc = PositionalEncoding(u0, max_len=window_size, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=u0,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        try:
            self.transformer = nn.TransformerEncoder(
                enc_layer, num_layers=n_layers, enable_nested_tensor=False
            )
        except TypeError:
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.enc_lstm2 = nn.LSTM(u0, u1, batch_first=True)
        self.latent = nn.Linear(u1, latent_dim)
        self.dec_proj = nn.Linear(latent_dim, u1)
        self.dec_lstm1 = nn.LSTM(u1, u1, batch_first=True)
        self.dec_lstm2 = nn.LSTM(u1, u0, batch_first=True)
        self.out_proj = nn.Linear(u0, input_dim)
        self.T = window_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.enc_lstm1(x)
        h = self.enc_ln1(h)
        h = self.pos_enc(h)
        h = self.transformer(h)
        h, _ = self.enc_lstm2(h)
        z = self.latent(h[:, -1, :])
        y = torch.relu(self.dec_proj(z))
        y = y.unsqueeze(1).repeat(1, self.T, 1)
        y, _ = self.dec_lstm1(y)
        y, _ = self.dec_lstm2(y)
        return self.out_proj(y)


def build_model(config: Mapping[str, Any]) -> LSTMTransformerAE:
    if config.get("architecture") != "lstm_transformer":
        raise ValueError("Only the trained lstm_transformer architecture is supported.")
    return LSTMTransformerAE(
        input_dim=int(config["input_dim"]),
        window_size=int(config["window_size"]),
        latent_dim=int(config["latent_dim"]),
        lstm_units=tuple(config["lstm_units"]),
        num_heads=int(config["num_heads"]),
        ff_dim=int(config["ff_dim"]),
        n_layers=int(config["n_transformer_layers"]),
        dropout=float(config["dropout_rate"]),
    )

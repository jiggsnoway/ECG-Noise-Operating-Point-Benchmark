"""1D Transformer encoder with convolutional patch embedding."""
from __future__ import annotations

import torch
import torch.nn as nn


class Transformer1d(nn.Module):
    def __init__(self, n_leads: int = 12, n_classes: int = 5, d_model: int = 160, n_layers: int = 6,
                 n_heads: int = 4, ff_mult: int = 4, patch: int = 10, seq_len: int = 1000,
                 dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Conv1d(n_leads, d_model, 7, padding=3), nn.GELU(),
            nn.Conv1d(d_model, d_model, patch, stride=patch),
        )
        n_tok = seq_len // patch
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_mult * d_model, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x).transpose(1, 2) + self.pos
        h = self.norm(self.encoder(h))
        return self.head(h.mean(1))

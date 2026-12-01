"""2-layer bidirectional LSTM on a stride-4 conv stem (L = 250)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .common import ConvStem


class BiLSTM(nn.Module):
    def __init__(self, n_leads: int = 12, n_classes: int = 5, d_stem: int = 128, hidden: int = 192,
                 layers: int = 2, dropout: float = 0.1, total_stride: int = 4):
        super().__init__()
        self.stem = ConvStem(n_leads, d_stem, total_stride)
        self.lstm = nn.LSTM(d_stem, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.head = nn.Linear(4 * hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).transpose(1, 2)          # (B, L, d)
        h, _ = self.lstm(h)                        # (B, L, 2H)
        feat = torch.cat([h.mean(1), h.amax(1)], dim=-1)
        return self.head(feat)

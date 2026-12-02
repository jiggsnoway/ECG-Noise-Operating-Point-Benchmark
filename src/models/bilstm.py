"""2-layer bidirectional LSTM on a stride-4 conv stem (L = 250).

The layers are stacked as single-layer cuDNN LSTMs with an explicit nn.Dropout between them. This
is architecturally the same as nn.LSTM(num_layers=2, dropout=p) (dropout on the outputs of every
layer except the last, identical parameter count), but it never creates cuDNN's RNN dropout state.
That state crashes the Python process at interpreter shutdown on Windows (exit 0xC0000409;
reproduced with experiments/probe_lstm_exit.py, PyTorch 2.11.0+cu128). See docs/decision_log.md D-28.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .common import ConvStem


class BiLSTM(nn.Module):
    def __init__(self, n_leads: int = 12, n_classes: int = 5, d_stem: int = 128, hidden: int = 192,
                 layers: int = 2, dropout: float = 0.1, total_stride: int = 4):
        super().__init__()
        self.stem = ConvStem(n_leads, d_stem, total_stride)
        self.lstms = nn.ModuleList([
            nn.LSTM(d_stem if i == 0 else 2 * hidden, hidden, num_layers=1, batch_first=True, bidirectional=True)
            for i in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(4 * hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).transpose(1, 2)          # (B, L, d)
        for i, lstm in enumerate(self.lstms):
            if i > 0:
                h = self.drop(h)
            h, _ = lstm(h)                         # (B, L, 2H)
        feat = torch.cat([h.mean(1), h.amax(1)], dim=-1)
        return self.head(feat)

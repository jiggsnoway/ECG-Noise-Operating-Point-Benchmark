"""Temporal Convolutional Network (Bai, Kolter, Koltun 2018 style): dilated causal residual blocks."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBlock(nn.Module):
    def __init__(self, c: int, kernel: int, dilation: int, dropout: float, causal: bool):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.causal = causal
        self.c1 = nn.utils.parametrizations.weight_norm(nn.Conv1d(c, c, kernel, dilation=dilation))
        self.c2 = nn.utils.parametrizations.weight_norm(nn.Conv1d(c, c, kernel, dilation=dilation))
        self.drop = nn.Dropout(dropout)

    def _pad(self, x):
        if self.causal:
            return F.pad(x, (self.pad, 0))
        return F.pad(x, (self.pad // 2, self.pad - self.pad // 2))

    def forward(self, x):
        h = self.drop(F.relu(self.c1(self._pad(x))))
        h = self.drop(F.relu(self.c2(self._pad(h))))
        return F.relu(x + h)


class TCN(nn.Module):
    def __init__(self, n_leads: int = 12, n_classes: int = 5, channels: int = 128, kernel: int = 7,
                 dilations=(1, 2, 4, 8, 16, 32), dropout: float = 0.1, causal: bool = True,
                 input_stride: int = 2):
        super().__init__()
        self.inp = nn.Conv1d(n_leads, channels, 7, stride=input_stride, padding=3)
        self.blocks = nn.Sequential(*[TemporalBlock(channels, kernel, d, dropout, causal) for d in dilations])
        self.head = nn.Linear(channels, n_classes)

    def receptive_field(self) -> int:
        return 1 + sum(2 * (b.pad) for b in self.blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.inp(x))
        return self.head(h.mean(-1))

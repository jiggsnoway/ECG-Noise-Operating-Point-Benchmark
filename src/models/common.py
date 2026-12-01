"""Shared building blocks."""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvStem(nn.Module):
    """Two strided conv layers: (B, 12, 1000) -> (B, d, 1000 / total_stride).

    total_stride=4 gives L=250, used by all sequence models (BiLSTM, Transformer patching aside,
    S4D, BiMamba) so that sequence length is not a hidden advantage for any of them.
    """

    def __init__(self, in_ch: int = 12, d: int = 128, total_stride: int = 4, kernel: int = 7):
        super().__init__()
        assert total_stride in (1, 2, 4)
        s1 = 2 if total_stride >= 2 else 1
        s2 = 2 if total_stride == 4 else 1
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, d, kernel, stride=s1, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(d), nn.GELU(),
            nn.Conv1d(d, d, kernel, stride=s2, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(d), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

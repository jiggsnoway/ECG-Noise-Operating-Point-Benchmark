"""Loss functions: BCE and the false-alarm-aware asymmetric focal loss (protocol section 4)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FalseAlarmAsymmetricLoss(nn.Module):
    """positives: -(1-p)^g_pos * log p ;  negatives: -(p_m)^g_neg * log(1 - p_m),  p_m = max(p - m, 0).

    g_neg > g_pos suppresses the loss of easy negatives (p near 0) far more than that of hard negatives
    (would-be false alarms), and the margin m discards very easy negatives entirely.
    Computed in fp32 from logits.
    """

    def __init__(self, gamma_pos: float = 0.0, gamma_neg: float = 2.0, margin: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.gp, self.gn, self.m, self.eps = gamma_pos, gamma_neg, margin, eps

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z = logits.float()
        p = torch.sigmoid(z)
        loss_pos = -F.logsigmoid(z) * (1 - p).pow(self.gp)
        p_m = (p - self.m).clamp_min(0) if self.m > 0 else p
        loss_neg = -torch.log((1 - p_m).clamp_min(self.eps)) * p_m.pow(self.gn)
        return (y * loss_pos + (1 - y) * loss_neg).mean()


def build_loss(name: str, params: dict | None = None) -> nn.Module:
    params = params or {}
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "fa_asymmetric":
        return FalseAlarmAsymmetricLoss(**params)
    raise ValueError(name)

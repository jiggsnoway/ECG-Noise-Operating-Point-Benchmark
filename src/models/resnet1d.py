"""1D-ResNet18 (He et al. 2016 basic-block layout adapted to 1D)."""
from __future__ import annotations

import torch
import torch.nn as nn


class BasicBlock1d(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, kernel: int):
        super().__init__()
        p = kernel // 2
        self.c1 = nn.Conv1d(cin, cout, kernel, stride, p, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, kernel, 1, p, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.act = nn.ReLU(inplace=True)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        idt = x if self.down is None else self.down(x)
        out = self.act(self.b1(self.c1(x)))
        out = self.b2(self.c2(out))
        return self.act(out + idt)


class ResNet1d18(nn.Module):
    def __init__(self, n_leads: int = 12, n_classes: int = 5, base: int = 40, kernel: int = 5,
                 dropout: float = 0.0):
        super().__init__()
        w = [base, base * 2, base * 4, base * 8]
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, w[0], 15, 2, 7, bias=False), nn.BatchNorm1d(w[0]), nn.ReLU(inplace=True),
            nn.MaxPool1d(3, 2, 1),
        )
        layers, cin = [], w[0]
        for i, c in enumerate(w):
            s = 1 if i == 0 else 2
            layers += [BasicBlock1d(cin, c, s, kernel), BasicBlock1d(c, c, 1, kernel)]
            cin = c
        self.layers = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(w[-1], n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layers(self.stem(x))
        return self.head(self.drop(h.mean(-1)))

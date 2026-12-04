"""Bidirectional S4D (diagonal structured state space; Gu et al. 2022, S4D-Lin initialisation).

Self-contained re-implementation of the diagonal SSM convolution kernel with ZOH discretisation,
FFT convolution, and a bidirectional variant (separate forward / backward kernels).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .common import ConvStem


class S4DKernel(nn.Module):
    def __init__(self, h: int, n: int = 64, dt_min: float = 1e-3, dt_max: float = 1e-1):
        super().__init__()
        log_dt = torch.rand(h) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)
        self.C = nn.Parameter(torch.view_as_real(torch.randn(h, n // 2, dtype=torch.cfloat) * 0.5 ** 0.5))
        self.log_A_real = nn.Parameter(torch.log(0.5 * torch.ones(h, n // 2)))
        self.register_buffer("A_imag", math.pi * torch.arange(n // 2).float().repeat(h, 1))

    def forward(self, L: int) -> torch.Tensor:
        dt = torch.exp(self.log_dt)
        C = torch.view_as_complex(self.C)
        A = -torch.exp(self.log_A_real) + 1j * self.A_imag
        dtA = A * dt[:, None]
        K = dtA[..., None] * torch.arange(L, device=A.device)
        C = C * (torch.exp(dtA) - 1.0) / A
        return 2 * torch.einsum("hn,hnl->hl", C, torch.exp(K)).real  # (H, L)


class BiS4DLayer(nn.Module):
    def __init__(self, d: int, n: int = 64, dropout: float = 0.1):
        super().__init__()
        self.k_fwd = S4DKernel(d, n)
        self.k_bwd = S4DKernel(d, n)
        self.D = nn.Parameter(torch.randn(d))
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.out = nn.Sequential(nn.Conv1d(d, 2 * d, 1), nn.GLU(dim=1))

    @staticmethod
    def _fftconv(u: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        L = u.shape[-1]
        uf = torch.fft.rfft(u, n=2 * L)
        kf = torch.fft.rfft(k, n=2 * L)
        return torch.fft.irfft(uf * kf, n=2 * L)[..., :L]

    @staticmethod
    def bidirectional_kernel(k_fwd: torch.Tensor, k_bwd: torch.Tensor, D: torch.Tensor, n: int) -> torch.Tensor:
        """Circular kernel of length n (n >= 2L - 1) whose circular convolution with u equals

            y[t] = sum_{s<=t} k_fwd[t-s] u[s] + sum_{s>=t} k_bwd[s-t] u[s] + D u[t],

        i.e. the causal forward SSM, the anti-causal backward SSM (flip-conv-flip) and the skip term.
        Lag 0 collects k_fwd[0] + k_bwd[0] + D; lags 1..L-1 hold k_fwd; lags -1..-(L-1) wrap to
        n-1..n-L+1 and hold k_bwd[1..L-1]; the rest is zero padding (no circular aliasing).
        """
        H, L = k_fwd.shape
        return torch.cat([k_fwd[:, :1] + k_bwd[:, :1] + D[:, None], k_fwd[:, 1:],
                          k_fwd.new_zeros(H, n - 2 * L + 1), k_bwd[:, 1:].flip(-1)], dim=-1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:  # (B, H, L)
        """Fused bidirectional FFT convolution (Phase 4A, D-48): one rfft of u, one rfft of the
        combined kernel and one irfft per layer, instead of two of each plus two flips. Exactly
        equivalent in real arithmetic to `forward_reference` (tests/test_phase4a_cloud_kit.py)."""
        L = u.shape[-1]
        n = 2 * L
        with torch.autocast(device_type=u.device.type, enabled=False):
            uf = u if u.dtype == torch.float64 else u.float()  # fp64 kept for equivalence tests
            k = self.bidirectional_kernel(self.k_fwd(L), self.k_bwd(L), self.D, n)
            y = torch.fft.irfft(torch.fft.rfft(uf, n=n) * torch.fft.rfft(k, n=n), n=n)[..., :L]
        y = self.drop(self.act(y.to(u.dtype)))
        return self.out(y)

    def forward_reference(self, u: torch.Tensor) -> torch.Tensor:
        """Phase 1 implementation (two FFT convolutions + flips), kept as the equivalence reference."""
        L = u.shape[-1]
        with torch.autocast(device_type=u.device.type, enabled=False):
            uf = u if u.dtype == torch.float64 else u.float()  # fp64 kept for equivalence tests
            y = self._fftconv(uf, self.k_fwd(L)) + self._fftconv(uf.flip(-1), self.k_bwd(L)).flip(-1)
            y = y + uf * self.D[:, None]
        y = self.drop(self.act(y.to(u.dtype)))
        return self.out(y)


class S4DClassifier(nn.Module):
    def __init__(self, n_leads: int = 12, n_classes: int = 5, d_model: int = 256, n_layers: int = 6,
                 d_state: int = 64, dropout: float = 0.1, total_stride: int = 4):
        super().__init__()
        self.stem = ConvStem(n_leads, d_model, total_stride)
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.layers = nn.ModuleList([BiS4DLayer(d_model, d_state, dropout) for _ in range(n_layers)])
        self.final = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)  # (B, H, L)
        for norm, layer in zip(self.norms, self.layers):
            z = norm(h.transpose(1, 2)).transpose(1, 2)
            h = h + layer(z)
        return self.head(self.final(h.mean(-1)))

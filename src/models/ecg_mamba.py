"""Bidirectional Mamba (selective SSM, Gu & Dao 2023) in pure PyTorch.

The official `mamba-ssm` CUDA kernels are Linux-only (docs/computational_feasibility.md), so the
selective scan here is computed with a numerically stable log-space parallel scan:

    h_t = a_t * h_{t-1} + b_t,   a_t = exp(delta_t * A) in (0, 1),  b_t = delta_t * B_t * x_t

    log h_t = A* _t + logcumsumexp_k<=t (log b_k - A*_k),   A*_t = sum_{k<=t} log a_k

b_t can be negative, so it is split into positive and negative parts and each part is scanned
separately (h = h_pos - h_neg). `selective_scan_ref` is a plain sequential loop used by tests to
check equivalence; official-kernel equivalence is checked later on Linux.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .common import ConvStem, RMSNorm

_TINY = 1e-30


def selective_scan_ref(x, delta, A, B, C, D):
    """Sequential reference. x, delta: (b, l, d); A: (d, n); B, C: (b, l, n); D: (d,). Returns (b, l, d)."""
    b, l, d = x.shape
    h = x.new_zeros(b, d, A.shape[1])
    ys = []
    for t in range(l):
        a_t = torch.exp(delta[:, t, :, None] * A)
        h = a_t * h + delta[:, t, :, None] * B[:, t, None, :] * x[:, t, :, None]
        ys.append((h * C[:, t, None, :]).sum(-1))
    return torch.stack(ys, 1) + x * D


def _scan_positive(log_a_cum: torch.Tensor, b_pos: torch.Tensor) -> torch.Tensor:
    """h_t for nonnegative b. log_a_cum, b_pos: (b, d, n, l)."""
    log_b = torch.log(b_pos.clamp_min(_TINY))
    return torch.exp(log_a_cum + torch.logcumsumexp(log_b - log_a_cum, dim=-1))


LOG_A_MIN = -5.0  # per-step decay clamp (a >= e^-5): keeps exp(-cumsum) < e^80 inside a 16-step chunk


def selective_scan_chunked(x, delta, A, B, C, D, chunk: int = 16):
    """Chunked scan: within a chunk h_t = P_t (h_0 + sum_k b_k / P_k), P_t = prod a; sequential across
    chunks. ~3x faster and more accurate than the log-space scan in Phase 1 micro-benchmarks.
    log a_t is clamped at LOG_A_MIN (state decays > 99.3% in one step there, so the effect is
    negligible) to rule out fp32 overflow of 1/P_k."""
    dt = x.dtype
    x, delta, B, C, A = x.float(), delta.float(), B.float(), C.float(), A.float()
    b, l, d = x.shape
    loga = (delta[..., None] * A).clamp_min(LOG_A_MIN)          # (b, l, d, n)
    bx = (delta * x)[..., None] * B[:, :, None, :]
    h = x.new_zeros(b, d, A.shape[1])
    ys = []
    for s in range(0, l, chunk):
        S = torch.cumsum(loga[:, s:s + chunk], 1)
        hs = torch.exp(S) * (h[:, None] + torch.cumsum(bx[:, s:s + chunk] * torch.exp(-S), 1))
        ys.append(torch.einsum("bldn,bln->bld", hs, C[:, s:s + chunk]))
        h = hs[:, -1]
    return (torch.cat(ys, 1) + x * D).to(dt)


def selective_scan_logspace(x, delta, A, B, C, D):
    """Same signature/semantics as selective_scan_ref, parallel over time. Computed in fp32."""
    dt = x.dtype
    x, delta, B, C = x.float(), delta.float(), B.float(), C.float()
    A = A.float()
    # (b, d, n, l)
    log_a = delta.transpose(1, 2)[:, :, None, :] * A[None, :, :, None]
    log_a_cum = torch.cumsum(log_a, dim=-1)
    bx = (delta * x).transpose(1, 2)[:, :, None, :] * B.transpose(1, 2)[:, None, :, :]
    h = _scan_positive(log_a_cum, F.relu(bx)) - _scan_positive(log_a_cum, F.relu(-bx))
    y = torch.einsum("bdnl,bnl->bld", h, C.transpose(1, 2))
    return (y + x * D).to(dt)


class MambaMixer(nn.Module):
    """One (unidirectional) Mamba mixer: in_proj -> causal depthwise conv -> SiLU -> selective SSM,
    gated by SiLU(z), out_proj."""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, d_conv: int = 4,
                 dt_rank: int | None = None, dt_min: float = 1e-3, dt_max: float = 1e-1):
        super().__init__()
        self.d_inner = expand * d_model
        self.dt_rank = dt_rank or math.ceil(d_model / 16)
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        # dt bias init so softplus(bias) ~ U[dt_min, dt_max] in log space (as in the reference code)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:  # (b, l, d_model)
        l = u.shape[1]
        xz = self.in_proj(u)
        x, z = xz.chunk(2, dim=-1)
        x = F.silu(self.conv(x.transpose(1, 2))[..., :l].transpose(1, 2))
        dbc = self.x_proj(x)
        dt_in, Bm, Cm = torch.split(dbc, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt_in).float())
        A = -torch.exp(self.A_log.float())
        # Exact log-space scan is the default; the chunked scan is faster but clamps log a >= -5.
        y = selective_scan_logspace(x, delta, A, Bm, Cm, self.D.float())
        return self.out_proj(y.to(u.dtype) * F.silu(z))


class BiMambaBlock(nn.Module):
    """Pre-norm residual block with forward and time-reversed mixers (outputs summed)."""

    def __init__(self, d_model: int, d_state: int, expand: int, dropout: float):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.fwd = MambaMixer(d_model, d_state, expand)
        self.bwd = MambaMixer(d_model, d_state, expand)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.norm(h)
        y = self.fwd(z) + self.bwd(z.flip(1)).flip(1)
        return h + self.drop(y)


class ECGBiMamba(nn.Module):
    def __init__(self, n_leads: int = 12, n_classes: int = 5, d_model: int = 160, n_layers: int = 4,
                 d_state: int = 16, expand: int = 2, dropout: float = 0.1, total_stride: int = 4,
                 grad_checkpoint: bool = True):
        super().__init__()
        self.stem = ConvStem(n_leads, d_model, total_stride)
        self.blocks = nn.ModuleList([BiMambaBlock(d_model, d_state, expand, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.grad_checkpoint = grad_checkpoint

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).transpose(1, 2)  # (b, 250, d)
        for blk in self.blocks:
            if self.grad_checkpoint and self.training:
                h = checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        return self.head(self.norm(h).mean(1))

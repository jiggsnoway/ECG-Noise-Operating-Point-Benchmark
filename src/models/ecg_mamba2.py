"""Bidirectional Mamba-2 (SSD, Dao & Gu 2024) in pure PyTorch.

Mamba-2 restricts the state matrix to a scalar per head (A_t = a_t * I). The scan can then be
computed as the chunked "state space dual" algorithm, which is mostly matrix multiplications
(the reference `ssd_minimal` algorithm from the paper's code, re-implemented here). In Phase 1
micro-benchmarks it was ~30x faster per mixer than the Mamba-1 log-space scan on the RTX 4050.

SSM backend (Phase 4A, D-52): `ssm_backend="pytorch"` (default; Windows/local, all Phase 1-3 code) runs the
pure-PyTorch `ssd_scan`. `ssm_backend="mamba_ssm"` swaps ONLY the scan kernel for the official Linux
Triton kernel `mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined`; every parameter, projection,
convolution, gate and norm stays ours, so the state_dict and parameter count are identical and the two
backends can be compared weight-for-weight (scripts/verify_mamba2_equivalence.py). `auto` picks
mamba_ssm only on Linux + CUDA when the kernel imports, else pytorch. An explicit `mamba_ssm` request
never falls back silently.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch.utils.checkpoint import checkpoint

from .common import ConvStem, RMSNorm


def _segsum(x: torch.Tensor) -> torch.Tensor:
    T = x.size(-1)
    x = repeat(x, "... d -> ... d e", e=T)
    m1 = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    xs = torch.cumsum(x.masked_fill(~m1, 0), dim=-2)
    m0 = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return xs.masked_fill(~m0, -torch.inf)


def ssd_scan(X, A, B, C, block_len: int):
    """X: (b, l, h, p) = x*dt; A: (b, l, h) = A*dt (<= 0); B, C: (b, l, n) shared by all heads
    (one group). Returns (b, l, h, p). Contractions are written pairwise to avoid large einsum
    intermediates."""
    X, A, B, C = [rearrange(t, "b (c l) ... -> b c l ...", l=block_len) for t in (X, A, B, C)]
    A = rearrange(A, "b c l h -> b h c l")
    A_cum = torch.cumsum(A, dim=-1)                                    # (b, h, c, l)
    # 1. intra-chunk outputs
    CB = torch.einsum("bcln,bcsn->bcls", C, B)                         # (b, c, l, s)
    M = CB[:, None] * torch.exp(_segsum(A))                            # (b, h, c, l, s)
    y_diag = torch.einsum("bhcls,bcshp->bclhp", M, X)
    # 2. chunk-final states
    decay_states = torch.exp(A_cum[..., -1:] - A_cum)                  # (b, h, c, l)
    Xd = X * rearrange(decay_states, "b h c l -> b c l h")[..., None]
    states = torch.einsum("bcln,bclhp->bchpn", B, Xd)
    # 3. inter-chunk recurrence
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunk = torch.exp(_segsum(F.pad(A_cum[..., -1], (1, 0))))   # (b, h, c+1, c+1)
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]
    # 4. state -> output
    y_off = torch.einsum("bcln,bchpn->bclhp", C, states)
    y_off = y_off * rearrange(torch.exp(A_cum), "b h c l -> b c l h")[..., None]
    return rearrange(y_diag + y_off, "b c l h p -> b (c l) h p")


SSM_BACKENDS = ("auto", "pytorch", "mamba_ssm")
_CHUNK_SCAN = None


def load_mamba_chunk_scan():
    """Return mamba_ssm's `mamba_chunk_scan_combined` (cached) or raise ImportError with the reason.

    A normal import is tried first. Installs built with MAMBA_SKIP_CUDA_BUILD=TRUE have no compiled
    selective-scan extension, which makes `import mamba_ssm` (package __init__) fail even though the pure
    Triton SSD kernels are present; in that case the Triton modules are loaded under stub parent packages.
    """
    global _CHUNK_SCAN
    if _CHUNK_SCAN is not None:
        return _CHUNK_SCAN
    try:
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    except Exception as first:  # noqa: BLE001 - report the original reason if the fallback also fails
        import importlib.util
        import types
        spec = importlib.util.find_spec("mamba_ssm") if "mamba_ssm" not in sys.modules else None
        if spec is None or not spec.submodule_search_locations:
            raise ImportError(f"mamba_ssm unavailable: {first!r}") from first
        pkg = Path(list(spec.submodule_search_locations)[0])
        for name, sub in (("mamba_ssm", pkg), ("mamba_ssm.ops", pkg / "ops"),
                          ("mamba_ssm.ops.triton", pkg / "ops" / "triton"), ("mamba_ssm.utils", pkg / "utils")):
            if name not in sys.modules:
                mod = types.ModuleType(name)
                mod.__path__ = [str(sub)]
                sys.modules[name] = mod
        try:
            from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
        except Exception as second:  # noqa: BLE001
            raise ImportError(f"mamba_ssm Triton SSD kernel unavailable: {first!r}; fallback: {second!r}") from second
    _CHUNK_SCAN = mamba_chunk_scan_combined
    return _CHUNK_SCAN


def resolve_ssm_backend(requested: str = "pytorch") -> str:
    req = (requested or "pytorch").lower()
    if req not in SSM_BACKENDS:
        raise ValueError(f"unknown ssm_backend {requested!r}; choose from {SSM_BACKENDS}")
    if req == "pytorch":
        return "pytorch"
    if req == "mamba_ssm":
        load_mamba_chunk_scan()  # raises: an explicit request never falls back silently
        return "mamba_ssm"
    if sys.platform.startswith("linux") and torch.cuda.is_available():
        try:
            load_mamba_chunk_scan()
            return "mamba_ssm"
        except ImportError:
            return "pytorch"
    return "pytorch"


def ssd_ref(X, A, B, C):
    """Sequential reference for tests. B, C: (b, l, n)."""
    b, l, h, p = X.shape
    s = X.new_zeros(b, h, p, B.shape[-1])
    ys = []
    for t in range(l):
        s = torch.exp(A[:, t])[..., None, None] * s + X[:, t, :, :, None] * B[:, t, None, None, :]
        ys.append(torch.einsum("bhpn,bn->bhp", s, C[:, t]))
    return torch.stack(ys, 1)


class Mamba2Mixer(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64, expand: int = 2, headdim: int = 32,
                 d_conv: int = 4, block_len: int = 50, dt_min: float = 1e-3, dt_max: float = 1e-1,
                 backend: str = "pytorch"):
        super().__init__()
        assert backend in ("pytorch", "mamba_ssm"), backend   # resolved by ECGBiMamba2
        self.backend = backend
        self.d_inner = expand * d_model
        assert self.d_inner % headdim == 0
        self.nheads = self.d_inner // headdim
        self.headdim, self.d_state, self.block_len = headdim, d_state, block_len
        conv_dim = self.d_inner + 2 * d_state  # x, B, C (single group shared by heads)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state + self.nheads, bias=False)
        self.conv = nn.Conv1d(conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv - 1)
        dt = torch.exp(torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nheads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:  # (b, l, d_model)
        b, l, _ = u.shape
        z, xBC, dt = torch.split(self.in_proj(u), [self.d_inner, self.d_inner + 2 * self.d_state, self.nheads], -1)
        xBC = F.silu(self.conv(xBC.transpose(1, 2))[..., :l].transpose(1, 2))
        x, Bm, Cm = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], -1)
        pad = (-l) % self.block_len
        with torch.autocast(device_type=u.device.type, enabled=False):
            dt = F.softplus(dt.float() + self.dt_bias)                     # (b, l, h)
            A = -torch.exp(self.A_log.float())                              # (h,)
            xh = rearrange(x.float(), "b l (h p) -> b l h p", p=self.headdim)
            Bh, Ch = Bm.float(), Cm.float()
            if self.backend == "mamba_ssm":
                # same recurrence: h_t = exp(dt_t A) h_{t-1} + dt_t B_t x_t, y_t = C_t h_t (one B/C group)
                y = load_mamba_chunk_scan()(xh.contiguous(), dt.contiguous(), A.contiguous(),
                                            Bh.unsqueeze(2).contiguous(), Ch.unsqueeze(2).contiguous(),
                                            chunk_size=self.block_len)
            else:
                Xs, As = xh * dt[..., None], A * dt
                if pad:
                    Xs, As, Bh, Ch = (F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) for t in (Xs, As, Bh, Ch))
                y = ssd_scan(Xs, As, Bh, Ch, self.block_len)[:, :l]
            y = y + xh * self.D[:, None]
            y = rearrange(y, "b l h p -> b l (h p)")
        y = self.norm(y.to(u.dtype) * F.silu(z))
        return self.out_proj(y)


class BiMamba2Block(nn.Module):
    def __init__(self, d_model: int, d_state: int, expand: int, headdim: int, dropout: float,
                 backend: str = "pytorch"):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.fwd = Mamba2Mixer(d_model, d_state, expand, headdim, backend=backend)
        self.bwd = Mamba2Mixer(d_model, d_state, expand, headdim, backend=backend)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        z = self.norm(h)
        return h + self.drop(self.fwd(z) + self.bwd(z.flip(1)).flip(1))


class ECGBiMamba2(nn.Module):
    def __init__(self, n_leads: int = 12, n_classes: int = 5, d_model: int = 160, n_layers: int = 4,
                 d_state: int = 64, expand: int = 2, headdim: int = 32, dropout: float = 0.1,
                 total_stride: int = 4, grad_checkpoint: bool = False, ssm_backend: str = "pytorch"):
        super().__init__()
        self.resolved_backend = resolve_ssm_backend(ssm_backend)
        self.stem = ConvStem(n_leads, d_model, total_stride)
        self.blocks = nn.ModuleList([BiMamba2Block(d_model, d_state, expand, headdim, dropout,
                                                   backend=self.resolved_backend)
                                     for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.grad_checkpoint = grad_checkpoint

    def forward(self, x):
        h = self.stem(x).transpose(1, 2)
        for blk in self.blocks:
            h = checkpoint(blk, h, use_reentrant=False) if (self.grad_checkpoint and self.training) else blk(h)
        return self.head(self.norm(h).mean(1))

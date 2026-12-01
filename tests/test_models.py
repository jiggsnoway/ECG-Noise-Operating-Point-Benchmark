"""Model shape / parameter-budget tests and pure-PyTorch selective-scan equivalence."""
from __future__ import annotations

import pytest
import torch

from src.models.common import count_params
from src.models.ecg_mamba import selective_scan_logspace, selective_scan_ref
from src.models.registry import MODELS, build_model


@pytest.mark.parametrize("name", list(MODELS))
def test_forward_shape_and_budget(name):
    m = build_model(name).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 12, 1000))
    assert out.shape == (2, 5)
    n = count_params(m)
    assert 0.5e6 <= n <= 5e6, f"{name}: {n} params outside budget"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_logspace_scan_matches_sequential(seed):
    g = torch.Generator().manual_seed(seed)
    b, l, d, n = 2, 64, 8, 4
    x = torch.randn(b, l, d, generator=g, dtype=torch.float64)
    delta = torch.nn.functional.softplus(torch.randn(b, l, d, generator=g, dtype=torch.float64))
    A = -torch.exp(torch.randn(d, n, generator=g, dtype=torch.float64))
    B = torch.randn(b, l, n, generator=g, dtype=torch.float64)
    C = torch.randn(b, l, n, generator=g, dtype=torch.float64)
    D = torch.randn(d, generator=g, dtype=torch.float64)
    y_ref = selective_scan_ref(x, delta, A, B, C, D)
    y = selective_scan_logspace(x.float(), delta.float(), A.float(), B.float(), C.float(), D.float())
    assert torch.allclose(y.double(), y_ref, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("seed", [0, 1])
def test_chunked_scan_matches_sequential(seed):
    from src.models.ecg_mamba import selective_scan_chunked
    g = torch.Generator().manual_seed(seed)
    b, l, d, n = 2, 70, 8, 4  # l not a multiple of the chunk size on purpose
    x = torch.randn(b, l, d, generator=g, dtype=torch.float64)
    delta = torch.nn.functional.softplus(torch.randn(b, l, d, generator=g, dtype=torch.float64) - 2)
    A = -torch.exp(torch.randn(d, n, generator=g, dtype=torch.float64))
    # exactness is only claimed where the clamp is inactive (log a >= LOG_A_MIN)
    from src.models.ecg_mamba import LOG_A_MIN
    delta = torch.minimum(delta, (LOG_A_MIN / A.min()).abs() * 0.99)
    B, C = torch.randn(b, l, n, generator=g, dtype=torch.float64), torch.randn(b, l, n, generator=g, dtype=torch.float64)
    D = torch.randn(d, generator=g, dtype=torch.float64)
    y_ref = selective_scan_ref(x, delta, A, B, C, D)
    y = selective_scan_chunked(*(t.float() for t in (x, delta, A, B, C, D)))
    assert torch.allclose(y.double(), y_ref, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("seed", [0, 1])
def test_ssd_scan_matches_sequential(seed):
    from src.models.ecg_mamba2 import ssd_ref, ssd_scan
    g = torch.Generator().manual_seed(seed)
    b, l, h, p, n = 2, 100, 3, 8, 16
    X = torch.randn(b, l, h, p, generator=g, dtype=torch.float64)
    A = -torch.nn.functional.softplus(torch.randn(b, l, h, generator=g, dtype=torch.float64))
    B = torch.randn(b, l, n, generator=g, dtype=torch.float64)
    C = torch.randn(b, l, n, generator=g, dtype=torch.float64)
    y_ref = ssd_ref(X, A, B, C)
    for blk in (25, 50):
        y = ssd_scan(X.float(), A.float(), B.float(), C.float(), blk)
        assert torch.allclose(y.double(), y_ref, atol=1e-4, rtol=1e-3)


def test_logspace_scan_gradients_match():
    g = torch.Generator().manual_seed(5)
    b, l, d, n = 2, 32, 4, 4
    mk = lambda *s: torch.randn(*s, generator=g)
    x, B, C, D = mk(b, l, d), mk(b, l, n), mk(b, l, n), mk(d)
    delta = torch.nn.functional.softplus(mk(b, l, d))
    A = -torch.exp(mk(d, n))
    xs = [t.clone().requires_grad_(True) for t in (x, delta, A, B, C, D)]
    xr = [t.clone().double().requires_grad_(True) for t in (x, delta, A, B, C, D)]
    selective_scan_logspace(*xs).sum().backward()
    selective_scan_ref(*xr).sum().backward()
    for a, r in zip(xs, xr):
        assert torch.allclose(a.grad.double(), r.grad, atol=1e-3, rtol=1e-2)

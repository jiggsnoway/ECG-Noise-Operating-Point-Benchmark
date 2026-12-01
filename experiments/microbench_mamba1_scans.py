import sys, time, torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import torch.nn.functional as F
from src.models.ecg_mamba import selective_scan_ref, selective_scan_logspace


def chunked(x, delta, A, B, C, D, chunk=16):
    # h_t = P_t * (h0 + cumsum(b_k / P_k)) within chunk; sequential across chunks
    b, l, d = x.shape
    n = A.shape[1]
    x, delta, B, C = x.float(), delta.float(), B.float(), C.float()
    loga = delta[..., None] * A  # (b,l,d,n)
    bx = (delta * x)[..., None] * B[:, :, None, :]
    h = x.new_zeros(b, d, n)
    ys = []
    for s in range(0, l, chunk):
        la = loga[:, s:s + chunk]
        S = torch.cumsum(la, 1)
        P = torch.exp(S)
        hs = P * (h[:, None] + torch.cumsum(bx[:, s:s + chunk] * torch.exp(-S), 1))
        ys.append(torch.einsum("bldn,bln->bld", hs, C[:, s:s + chunk]))
        h = hs[:, -1]
    return torch.cat(ys, 1) + x * D


def bench(fn, args, reps=3):
    for _ in range(1):
        out = fn(*args); out.sum().backward()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    for _ in range(reps):
        out = fn(*args); out.sum().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000, torch.cuda.max_memory_allocated() / 2**30


b, l, d, n = int(sys.argv[1]) if len(sys.argv) > 1 else 16, 250, 320, 16
g = torch.Generator(device="cuda").manual_seed(0)
mk = lambda *s: torch.randn(*s, device="cuda", generator=g)
x = mk(b, l, d).requires_grad_()
delta = F.softplus(mk(b, l, d) - 3).requires_grad_()
A = (-torch.exp(mk(d, n))).requires_grad_()
Bm, Cm, D = mk(b, l, n).requires_grad_(), mk(b, l, n).requires_grad_(), mk(d).requires_grad_()
args = (x, delta, A, Bm, Cm, D)
with torch.no_grad():
    yr = selective_scan_ref(*args)
    for name, fn in [("logspace", selective_scan_logspace), ("chunk16", chunked),
                     ("chunk32", lambda *a: chunked(*a, chunk=32))]:
        print(name, "max abs err vs ref", (fn(*args) - yr).abs().max().item())
for name, fn in [("ref_loop", selective_scan_ref), ("logspace", selective_scan_logspace),
                 ("chunk16", chunked), ("chunk32", lambda *a: chunked(*a, chunk=32))]:
    ms, mem = bench(fn, args)
    print(f"{name:9s} b={b}: {ms:8.1f} ms fwd+bwd per mixer, peak {mem:.2f} GB")

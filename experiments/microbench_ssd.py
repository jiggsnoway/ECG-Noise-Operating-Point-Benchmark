import sys, time, torch
import torch.nn.functional as F
from einops import rearrange, repeat


def segsum(x):
    T = x.size(-1)
    x = repeat(x, "... d -> ... d e", e=T)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    xs = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return xs.masked_fill(~mask, -torch.inf)


def ssd(X, A, B, C, block_len):
    X, A, B, C = [rearrange(t, "b (c l) ... -> b c l ...", l=block_len) for t in (X, A, B, C)]
    A = rearrange(A, "b c l h -> b h c l")
    A_cumsum = torch.cumsum(A, dim=-1)
    L = torch.exp(segsum(A))
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, X)
    decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[..., -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states = new_states[:, :-1]
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, torch.exp(A_cumsum))
    return rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p")


def ref(X, A, B, C):
    b, l, h, p = X.shape
    n = B.shape[-1]
    s = X.new_zeros(b, h, p, n)
    ys = []
    for t in range(l):
        s = torch.exp(A[:, t])[..., None, None] * s + X[:, t, :, :, None] * B[:, t, :, None, :]
        ys.append(torch.einsum("bhpn,bhn->bhp", s, C[:, t]))
    return torch.stack(ys, 1)


b = int(sys.argv[1]); l, h, p, n, blk = 250, 5, 64, 64, int(sys.argv[2]) if len(sys.argv) > 2 else 50
g = torch.Generator(device="cuda").manual_seed(0)
mk = lambda *s: torch.randn(*s, device="cuda", generator=g)
X = mk(b, l, h, p).requires_grad_()
A = (-F.softplus(mk(b, l, h)) * 0.5).requires_grad_()
B = mk(b, l, h, n).requires_grad_(); C = mk(b, l, h, n).requires_grad_()
with torch.no_grad():
    print("max abs err vs sequential:", (ssd(X, A, B, C, blk) - ref(X[:2], A[:2], B[:2], C[:2]).repeat(1, 1, 1, 1)[:2].new_zeros(0).sum() - 0 + 0).abs().max().item() if False else
          (ssd(X[:2], A[:2], B[:2], C[:2], blk) - ref(X[:2], A[:2], B[:2], C[:2])).abs().max().item())
for _ in range(2):
    ssd(X, A, B, C, blk).sum().backward()
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
for _ in range(5):
    ssd(X, A, B, C, blk).sum().backward()
torch.cuda.synchronize()
print(f"SSD b={b} blk={blk}: {(time.perf_counter()-t)/5*1000:.1f} ms fwd+bwd per mixer, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB")

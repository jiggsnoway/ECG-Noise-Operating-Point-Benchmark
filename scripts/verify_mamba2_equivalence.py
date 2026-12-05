"""Numerical equivalence of the BiMamba-2 SSM backends: pure-PyTorch SSD vs official mamba-ssm (Phase 4A, D-52).

Run on the cloud GPU BEFORE any BiMamba-2 training:

  python scripts/verify_mamba2_equivalence.py --out results/tables/mamba2_kernel_equivalence.json

Checks (all fp32 inside the scan, exactly as the model calls it; torch TF32 disabled so the PyTorch side is
true fp32):
  1. scan level - `ssd_scan` vs `mamba_chunk_scan_combined` on random inputs at the model's shapes
     (L=250, 10 heads x 32, d_state 64, chunk 50): forward output and gradients w.r.t. x, dt, A, B, C,
     each also against a float64 sequential reference (`ssd_ref`) to show which side is closer to the truth;
  2. model level - ECGBiMamba2 (base config) with identical weights under both backends: fp32 logits and
     every parameter gradient; also bf16-autocast logits (information only);
  3. speed - ms per forward+backward step at batch 64 for both backends.

Verdict (thresholds proposed in D-52, to be confirmed by the PI):
  strict    : scan output max |diff| <= 1e-5 and fp32 model logits max |diff| <= 1e-5;
  tolerance : scan output relative error <= 1e-3, fp32 model logits max |diff| <= 1e-3 and every
              parameter-gradient relative error <= 1e-2 (Triton may use TF32 tensor-core dots on SM >= 8.0,
              ~1e-3 relative - below the bf16 rounding (2^-8 = 3.9e-3) that every training run already has).
The cloud runner trains with mamba_ssm only if `tolerance` passes (or `strict`); otherwise pytorch.
Exit codes: 0 pass (tolerance or strict), 1 fail, 2 mamba_ssm unavailable, 3 no CUDA.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import ecg_mamba2 as M  # noqa: E402

STRICT_ABS = 1e-5
TOL_SCAN_REL = 1e-3
TOL_LOGIT_ABS = 1e-3
TOL_GRAD_REL = 1e-2


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / (b.abs().max() + 1e-30))


def _abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def scan_check(dev, b=4, l=250, h=10, p=32, n=64, block=50, seed=0) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(b, l, h, p, generator=g)
    dt = F.softplus(torch.randn(b, l, h, generator=g) - 2.0)
    A = -torch.exp(torch.rand(h, generator=g) * 2.77)          # A_log ~ log U(1, 16) as in the mixer init
    B = torch.randn(b, l, n, generator=g) / n ** 0.5
    C = torch.randn(b, l, n, generator=g) / n ** 0.5
    gy = torch.randn(b, l, h, p, generator=g)
    leaves = {"x": x, "dt": dt, "A": A, "B": B, "C": C}

    def run(fn, dtype):
        t = {k: v.to(dev, dtype).requires_grad_(True) for k, v in leaves.items()}
        y = fn(t)
        (y * gy.to(dev, dtype)).sum().backward()
        return y.detach().double().cpu(), {k: v.grad.detach().double().cpu() for k, v in t.items()}

    def torch_path(t):
        return M.ssd_scan(t["x"] * t["dt"][..., None], t["A"] * t["dt"], t["B"], t["C"], block)

    def official(t):
        return M.load_mamba_chunk_scan()(t["x"].contiguous(), t["dt"].contiguous(), t["A"].contiguous(),
                                         t["B"].unsqueeze(2).contiguous(), t["C"].unsqueeze(2).contiguous(),
                                         chunk_size=block)

    def truth(t):
        return M.ssd_ref(t["x"] * t["dt"][..., None], t["A"] * t["dt"], t["B"], t["C"])

    yt, gt = run(torch_path, torch.float32)
    yo, go = run(official, torch.float32)
    y64, g64 = run(truth, torch.float64)
    return {
        "shapes": {"b": b, "l": l, "heads": h, "headdim": p, "d_state": n, "chunk": block},
        "forward": {"max_abs": _abs(yo, yt), "rel": _rel(yo, yt),
                    "pytorch_vs_fp64_max_abs": _abs(yt, y64), "mamba_ssm_vs_fp64_max_abs": _abs(yo, y64)},
        "grads": {k: {"max_abs": _abs(go[k], gt[k]), "rel": _rel(go[k], gt[k]),
                      "pytorch_vs_fp64_rel": _rel(gt[k], g64[k]), "mamba_ssm_vs_fp64_rel": _rel(go[k], g64[k])}
                  for k in leaves},
    }


def model_check(dev, batch=8, seed=0) -> dict:
    torch.manual_seed(seed)
    ref = M.ECGBiMamba2(ssm_backend="pytorch").to(dev)
    off = M.ECGBiMamba2(ssm_backend="mamba_ssm").to(dev)
    off.load_state_dict(ref.state_dict())
    assert sum(p.numel() for p in ref.parameters()) == sum(p.numel() for p in off.parameters())
    x = torch.randn(batch, 12, 1000, device=dev)
    y = (torch.rand(batch, 5, device=dev) > 0.5).float()
    out = {}
    for amp in (False, True):
        res = {}
        for name, m in (("pytorch", ref), ("mamba_ssm", off)):
            m.eval()   # dropout off; BatchNorm uses running stats (identical) -> deterministic comparison
            m.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = m(x)
            F.binary_cross_entropy_with_logits(logits.float(), y).backward()
            res[name] = (logits.detach().float(), {k: p.grad.detach().clone() for k, p in m.named_parameters()})
        (lr, gr), (lo, go) = res["pytorch"], res["mamba_ssm"]
        grel = {k: _rel(go[k], gr[k]) for k in gr}
        out["bf16_autocast" if amp else "fp32"] = {
            "logits_max_abs": _abs(lo, lr), "logits_absmax": float(lr.abs().max()),
            "grad_max_rel": max(grel.values()), "grad_worst_param": max(grel, key=grel.get),
            "grad_max_abs": max(_abs(go[k], gr[k]) for k in gr)}
    out["n_params"] = sum(p.numel() for p in ref.parameters())
    return out


def speed_check(dev, batch=64, steps=10) -> dict:
    res = {}
    x = torch.randn(batch, 12, 1000, device=dev)
    y = (torch.rand(batch, 5, device=dev) > 0.5).float()
    for backend in ("pytorch", "mamba_ssm"):
        torch.manual_seed(0)
        m = M.ECGBiMamba2(ssm_backend=backend).to(dev).train()
        opt = torch.optim.AdamW(m.parameters(), 1e-3)

        def step():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.get_device_capability() >= (8, 0)):
                loss = F.binary_cross_entropy_with_logits(m(x).float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        for _ in range(3):
            step()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        for _ in range(steps):
            step()
        torch.cuda.synchronize()
        res[backend] = {"ms_per_step_b64": round((time.perf_counter() - t) / steps * 1e3, 1),
                        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
    return res


def verdict(scan: dict, model: dict) -> dict:
    fp32 = model["fp32"]
    strict = scan["forward"]["max_abs"] <= STRICT_ABS and fp32["logits_max_abs"] <= STRICT_ABS
    tol = (scan["forward"]["rel"] <= TOL_SCAN_REL and fp32["logits_max_abs"] <= TOL_LOGIT_ABS
           and fp32["grad_max_rel"] <= TOL_GRAD_REL)
    # tier_passed: explicit record of which approved tier passed (D-53); "relaxed" == the `tolerance` tier
    return {"strict": strict, "tolerance": tol or strict,
            "tier_passed": "strict" if strict else ("relaxed" if tol else "none"),
            "thresholds": {"strict_abs": STRICT_ABS, "scan_rel": TOL_SCAN_REL, "logit_abs": TOL_LOGIT_ABS,
                           "grad_rel": TOL_GRAD_REL}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "tables" / "mamba2_kernel_equivalence.json"))
    ap.add_argument("--no-speed", action="store_true")
    a = ap.parse_args(argv)
    rep: dict = {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform()}
    code = 0
    if not torch.cuda.is_available():
        rep["status"], code = "no_cuda", 3
    else:
        dev = torch.device("cuda")
        rep.update(gpu=torch.cuda.get_device_name(0), capability=".".join(map(str, torch.cuda.get_device_capability())),
                   cuda=torch.version.cuda)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            M.load_mamba_chunk_scan()
            import importlib.metadata as md
            for pkg in ("mamba_ssm", "mamba-ssm", "triton", "causal-conv1d"):
                try:
                    rep[f"version_{pkg}"] = md.version(pkg)
                except md.PackageNotFoundError:
                    pass
        except ImportError as e:
            rep["status"], rep["error"], code = "mamba_ssm_unavailable", str(e), 2
        if code == 0:
            try:
                rep["scan"] = scan_check(dev)
                rep["model"] = model_check(dev)
                rep["verdict"] = verdict(rep["scan"], rep["model"])
                torch.backends.cuda.matmul.allow_tf32 = False   # speed run below uses protocol defaults
                torch.backends.cudnn.allow_tf32 = True
                if not a.no_speed:
                    rep["speed"] = speed_check(dev)
                rep["status"] = "pass" if rep["verdict"]["tolerance"] else "fail"
                code = 0 if rep["verdict"]["tolerance"] else 1
            except Exception as e:  # noqa: BLE001 - e.g. Triton kernel unsupported on this GPU (T4 smem limits)
                rep["status"], rep["error"], code = "kernel_error", repr(e), 1
                rep["traceback"] = traceback.format_exc()[-4000:]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({k: rep.get(k) for k in ("status", "gpu", "capability", "verdict", "speed", "error")}, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())

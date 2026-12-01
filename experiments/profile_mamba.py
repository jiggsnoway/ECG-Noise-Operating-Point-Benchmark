"""Quick steady-state profile of a model's train step on synthetic input (no data loading).

Usage: python -m experiments.profile_mamba --model bimamba --batch 64 --steps 10 [--no-ckpt] [--d-state 16]
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from src.models.registry import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bimamba")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--no-ckpt", action="store_true")
    ap.add_argument("--kw", default="{}", help="JSON model kwargs")
    a = ap.parse_args()
    kw = json.loads(a.kw)
    if a.model == "bimamba":
        kw["grad_checkpoint"] = not a.no_ckpt
    m = build_model(a.model, **kw).cuda()
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    x = torch.randn(a.batch, 12, 1000, device="cuda")
    y = (torch.rand(a.batch, 5, device="cuda") > 0.7).float()
    lossf = torch.nn.BCEWithLogitsLoss()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(a.steps + 2):
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(x)
        loss = lossf(out.float(), y)
        opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
    st = sorted(times[2:])[len(times[2:]) // 2]
    print(json.dumps({"model": a.model, "batch": a.batch, "kw": kw,
                      "median_step_ms": round(1000 * st, 1),
                      "est_epoch_s_266_batches": round(st * 17084 / a.batch, 1),
                      "peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                      "peak_reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 3)}))


if __name__ == "__main__":
    main()

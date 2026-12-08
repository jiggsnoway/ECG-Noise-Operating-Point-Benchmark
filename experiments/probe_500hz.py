"""Phase 7A.3 500 Hz feasibility probe (D-61): synthetic training-step cost at L = 5000 (10 s x 500 Hz), no data.

For ResNet18-1D and BiMamba-2 (noise-aware tuned architecture from final_<model>_noise_aware_bce_s42/config.yaml,
BiMamba-2 pure-PyTorch SSD backend), times bf16-autocast forward + backward + AdamW step on random [B, 12, L] input
at L = 1000 (reference, = current protocol) and L = 5000, batch 64 (protocol batch) with fallback to 32/16 on OOM.
A configuration whose peak allocation exceeds the GPU's dedicated memory is flagged "spills": on Windows (WDDM) the
driver then pages into shared system RAM instead of raising OOM, so it runs but far slower; every batch is reported.
Reports median step seconds, peak VRAM, and a projected epoch time = steps/epoch x step time (GPU compute only;
the CPU-side noise synthesis / band-pass at 5x length is NOT included, so real epochs would be slower).
Also records whether PTB-XL records500/ exists on disk.
Output: results/tables/phase7_500hz_probe.{csv,md}
Usage: python -m experiments.probe_500hz
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TABLES = ROOT / "results" / "tables"
RUNS = ROOT / "results" / "runs"
PTBXL = ROOT / "data" / "raw" / "ptb-xl"


def build(model: str):
    import torch
    import yaml
    from src.models.registry import build_model
    cfg = yaml.safe_load((RUNS / f"final_{model}_noise_aware_bce_s42" / "config.yaml").read_text(encoding="utf-8"))
    kw = dict(cfg["models"].get(model, {}))
    if model == "bimamba2":
        kw["ssm_backend"] = "pytorch"
    net = build_model(model, **kw).cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    return net, opt, int(cfg["resolved"]["steps_per_epoch"])


def step_cost(model: str, L: int, batch: int, iters: int = 8, warmup: int = 3) -> dict:
    import torch
    net, opt, spe = build(model)
    x = torch.randn(batch, 12, L, device="cuda")
    y = (torch.rand(batch, 5, device="cuda") < 0.3).float()
    lossf = torch.nn.BCEWithLogitsLoss()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for i in range(warmup + iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = net(x)
        loss = lossf(out.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        if i >= warmup:
            ts.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**30
    del net, opt, x
    torch.cuda.empty_cache()
    s = float(np.median(ts))
    steps = spe * 64 // batch
    return {"model": model, "L": L, "batch": batch, "step_s": s, "peak_vram_gb": peak,
            "steps_per_epoch": steps, "projected_epoch_gpu_min": s * steps / 60, "status": "ok"}


def probe(model: str, L: int) -> list[dict]:
    """Batch 64, then 32, 16 while the previous one OOMs or spills past dedicated VRAM."""
    import torch
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    out = []
    for b in (64, 32, 16):
        try:
            r = step_cost(model, L, b)
            r["spills"] = bool(r["peak_vram_gb"] > total)
            r["status"] = "spills to shared RAM" if r["spills"] else "ok"
            out.append(r)
            if not r["spills"]:
                break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            out.append({"model": model, "L": L, "batch": b, "status": "OOM", "spills": True})
            print(f"  OOM {model} L={L} batch={b}", flush=True)
    return out


def main(argv=None) -> int:
    import torch
    from src.utils.seed import seed_everything
    seed_everything(0, False)
    rows = []
    for m in ("resnet1d18", "bimamba2"):
        for L in (1000, 5000):
            for r in probe(m, L):
                rows.append(r)
                print(r, flush=True)
    df = pd.DataFrame(rows)
    rec500 = (PTBXL / "records500").exists()
    df["records500_on_disk"] = rec500
    df["dedicated_vram_gb"] = torch.cuda.get_device_properties(0).total_memory / 2**30
    df.to_csv(TABLES / "phase7_500hz_probe.csv", index=False)
    lines = ["# Phase 7A 500 Hz feasibility probe (synthetic, GPU compute only)", "",
             f"GPU {torch.cuda.get_device_name(0)}, bf16 autocast, forward + backward + AdamW on random [B, 12, L]. "
             f"Projected epoch = protocol steps/epoch (scaled to the batch) x median step time; excludes CPU-side noise "
             f"synthesis/filtering at 5x length. Dedicated VRAM {df['dedicated_vram_gb'].iloc[0]:.2f} GB; 'spills' = peak above "
             f"it (Windows pages to shared RAM). PTB-XL records500/ on disk: {rec500}.", "",
             "| Model | L | Batch | Step (s) | Peak VRAM (GB) | Steps/epoch | Projected epoch, GPU only (min) |",
             "|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        if r.status == "OOM":
            lines.append(f"| {r.model} | {r.L} | {r.batch} | OOM | | | |")
        else:
            lines.append(f"| {r.model} | {r.L} | {r.batch} | {r.step_s:.3f} | {r.peak_vram_gb:.2f} | "
                         f"{int(r.steps_per_epoch)} | {r.projected_epoch_gpu_min:.1f}"
                         f"{' (spills to shared RAM)' if r.spills else ''} |")
    (TABLES / "phase7_500hz_probe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {TABLES / 'phase7_500hz_probe.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

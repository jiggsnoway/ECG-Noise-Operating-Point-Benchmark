"""Phase 1D: one-epoch timing + peak-VRAM dry run per model on the RTX 4050.

Not a training run: one pass over folds 1-8 (noise-aware regime, p=0.8) with AdamW + BCE under
bf16 autocast, then one inference pass over clean fold 9. Results are written to
results/tables/phase1_epoch_benchmark.{csv,json}.

Usage: python -m experiments.benchmark_epoch [--models a,b] [--batch 64] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import PTBXLNoiseDataset, worker_init_fn
from src.data.noise_injector import NoiseBank
from src.data.ptbxl import PROCESSED, LazyMemmap, load_metadata, load_scp_statements, superclass_labels
from src.models.common import count_params
from src.models.registry import MODELS, build_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables"


def make_loaders(batch: int, workers: int):
    meta = load_metadata()
    y = superclass_labels(meta, load_scp_statements())
    sig = LazyMemmap(PROCESSED / "ptbxl_100hz.npy")
    ids = pd.read_csv((PROCESSED / "ptbxl_100hz.npy").with_suffix(".index.csv"))["ecg_id"].values
    bank = NoiseBank.load()
    tr = PTBXLNoiseDataset(sig, ids, meta, y, "train", bank, train_noise_prob=0.8, base_seed=0)
    va = PTBXLNoiseDataset(sig, ids, meta, y, "val", bank, None, None)
    kw = dict(num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
              worker_init_fn=worker_init_fn if workers > 0 else None)
    return (DataLoader(tr, batch, shuffle=True, drop_last=True, **kw),
            DataLoader(va, 256, shuffle=False, **kw), len(tr), len(va))


def time_loader_only(loader) -> float:
    t = time.perf_counter()
    for _ in loader:
        pass
    return time.perf_counter() - t


def bench(name: str, train_dl, val_dl, device) -> dict:
    torch.manual_seed(0)
    model = build_model(name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = torch.nn.BCEWithLogitsLoss()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    n_batches, losses, stamps = 0, [], []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for xb, yb in train_dl:
        stamps.append(time.perf_counter())
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
        loss = lossf(logits.float(), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        n_batches += 1
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    t_train = t_end - t0
    # steady state: exclude the first 10 batches (worker start-up, cudnn autotune) and extrapolate
    k = min(10, n_batches - 1)
    t_steady = (t_end - stamps[k]) / (n_batches - k) * n_batches
    peak_train = torch.cuda.max_memory_allocated() / 2**30
    peak_train_reserved = torch.cuda.max_memory_reserved() / 2**30

    torch.cuda.reset_peak_memory_stats()
    model.eval()
    t_val_passes = []
    for _ in range(2):  # pass 1 includes worker start-up / cudnn autotune; report pass 2
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for xb, _ in val_dl:
                model(xb.to(device, non_blocking=True))
        torch.cuda.synchronize()
        t_val_passes.append(time.perf_counter() - t0)
    t_val = t_val_passes[-1]
    peak_inf = torch.cuda.max_memory_allocated() / 2**30
    finite = bool(np.isfinite(losses).all())
    del model, opt
    torch.cuda.empty_cache()
    return {
        "model": name, "params": None, "train_epoch_wall_s": round(t_train, 1),
        "train_epoch_steady_s": round(t_steady, 1), "train_batches": n_batches,
        "ms_per_batch_steady": round(1000 * t_steady / n_batches, 1),
        "val_inference_s": round(t_val, 1), "val_first_pass_s": round(t_val_passes[0], 1), "peak_vram_train_alloc_GB": round(peak_train, 3),
        "peak_vram_train_reserved_GB": round(peak_train_reserved, 3),
        "peak_vram_val_alloc_GB": round(peak_inf, 3), "first_loss": round(losses[0], 4),
        "last_loss": round(losses[-1], 4), "losses_finite": finite,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--append", action="store_true", help="merge into existing results file")
    ap.add_argument("--tag", default="phase1_epoch_benchmark", help="output basename in results/tables (use a new tag for new runs)")
    ap.add_argument("--skip-loader-timing", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    train_dl, val_dl, n_tr, n_va = make_loaders(args.batch, args.workers)
    print(f"train records {n_tr}, val records {n_va}")
    t_load = float("nan") if args.skip_loader_timing else time_loader_only(train_dl)
    print(f"data-loader only (noise synthesis, {args.workers} workers): {t_load:.1f} s/epoch", flush=True)
    rows = []
    for name in args.models.split(","):
        r = bench(name, train_dl, val_dl, device)
        r["params"] = count_params(build_model(name))
        print(json.dumps(r))
        rows.append(r)
    # Explicit teardown of persistent workers + pin-memory threads before interpreter exit (hygiene;
    # the 0xC0000409 exit crash itself was caused by cuDNN LSTM dropout state, fixed in bilstm.py).
    from src.training.trainer import shutdown_loader
    shutdown_loader(train_dl)
    shutdown_loader(val_dl)
    del train_dl, val_dl
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    env = {
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
        "python": platform.python_version(), "batch": args.batch, "workers": args.workers,
        "amp": "bf16 autocast", "train_records": n_tr, "val_records": n_va,
        "dataloader_only_s": round(t_load, 1), "gpu_free_GB_after": round(free / 2**30, 2),
        "gpu_total_GB": round(total / 2**30, 2),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    jpath = OUT / f"{args.tag}.json"
    if args.append and jpath.exists():
        old = json.loads(jpath.read_text())["results"]
        names = {r["model"] for r in rows}
        rows = [r for r in old if r["model"] not in names] + rows
    pd.DataFrame(rows).to_csv(OUT / f"{args.tag}.csv", index=False)
    jpath.write_text(json.dumps({"env": env, "results": rows}, indent=2))
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()

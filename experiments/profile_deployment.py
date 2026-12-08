"""Phase 7A.1 deployment profiling (D-61): the 6 trained architectures under identical conditions.

Input: 10 s, 12-lead, 100 Hz ECG, tensor [B, 12, 1000] (random values; latency does not depend on content).
Weights: the frozen best.pt of final_<model>_noise_aware_bce_s42 (architecture/hyperparameters from its config.yaml;
BiMamba-2 on the pure-PyTorch SSD backend). No data, no Fold 10.
  GPU (bf16 autocast, model.eval, no_grad): batch 1 and batch 64; warm-up iterations excluded; each timed
      iteration bracketed by CUDA events (synchronised); latency reported per ECG (iteration time / batch):
      median and IQR. Peak VRAM = torch.cuda.max_memory_allocated during the timed loop (weights included).
  CPU (fp32, batch 1, torch default intra-op threads): median per-ECG latency; CPU model and thread count recorded.
  Parameters: trainable parameter count; checkpoint size = best.pt on disk.
  Training cost: median epoch seconds and peak training VRAM of the 6 deterministic noise-aware finals, read from
      the committed Phase 3/4 training tables (results/tables/phase*_train_*.csv).
Output: results/tables/phase7_deployment_profile.{csv,md} (+ phase7_deployment_profile_meta.json).
Usage: python -m experiments.profile_deployment [--gpu-iters 300 --gpu-iters-b64 60 --cpu-iters 40]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.phase6_plan import MODELS  # noqa: E402

RUNS = ROOT / "results" / "runs"
TABLES = ROOT / "results" / "tables"
NAME = {"resnet1d18": "ResNet18-1D", "tcn": "TCN", "transformer1d": "1D-Transformer", "bilstm": "Bi-LSTM",
        "s4d": "S4D", "bimamba2": "BiMamba-2"}
TRAIN_TABLES = {"resnet1d18": "phase3a1_train_resnet18", "tcn": "phase3a2_train_tcn",
                "transformer1d": "phase3b1_train_transformer1d", "bilstm": "phase3b2_train_bilstm",
                "s4d": "phase4b1_train_s4d", "bimamba2": "phase4b2_train_bimamba2"}
L, LEADS = 1000, 12


def cpu_name() -> str:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return out or platform.processor()
    except Exception:
        return platform.processor()


def load_trained(model: str, device):
    import torch
    import yaml
    from src.models.registry import build_model
    run = RUNS / f"final_{model}_noise_aware_bce_s42"
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    kw = dict(cfg["models"].get(model, {}))
    if model == "bimamba2":
        kw["ssm_backend"] = "pytorch"
    net = build_model(model, **kw)
    net.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    net.eval().to(device)
    return net, run


def time_gpu(net, batch: int, iters: int, warmup: int) -> dict:
    import torch
    x = torch.randn(batch, LEADS, L, device="cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(warmup):
            net(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(iters):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            net(x)
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e) / batch)            # ms per ECG
    ts = np.array(ts)
    return {"median_ms": float(np.median(ts)), "q25_ms": float(np.percentile(ts, 25)),
            "q75_ms": float(np.percentile(ts, 75)), "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
            "iters": iters}


def time_cpu(net, iters: int, warmup: int) -> dict:
    import torch
    x = torch.randn(1, LEADS, L)
    with torch.no_grad():
        for _ in range(warmup):
            net(x)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            net(x)
            ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {"median_ms": float(np.median(ts)), "q25_ms": float(np.percentile(ts, 25)),
            "q75_ms": float(np.percentile(ts, 75)), "iters": iters}


def train_cost(model: str) -> dict:
    df = pd.read_csv(TABLES / f"{TRAIN_TABLES[model]}.csv")
    na = df[df["regime"] == "noise_aware"]
    return {"train_median_epoch_s": float(na["median_epoch_s"].median()),
            "train_peak_vram_gb": float(na["peak_vram_gb"].max()), "train_table": TRAIN_TABLES[model]}


def profile(models, gpu_iters, gpu_iters_b64, cpu_iters, warmup=20) -> tuple[pd.DataFrame, dict]:
    import torch
    from src.models.common import count_params
    from src.utils.seed import seed_everything
    assert torch.cuda.is_available(), "GPU profiling needs CUDA"
    rows = []
    for m in models:
        seed_everything(0, True)
        net, run = load_trained(m, "cuda")
        row = {"model": m, "name": NAME[m], "params": int(count_params(net)),
               "ckpt_mb": (run / "best.pt").stat().st_size / 2**20}
        for b, it in ((1, gpu_iters), (64, gpu_iters_b64)):
            r = time_gpu(net, b, it, warmup)
            row.update({f"gpu_b{b}_median_ms": r["median_ms"], f"gpu_b{b}_q25_ms": r["q25_ms"],
                        f"gpu_b{b}_q75_ms": r["q75_ms"], f"gpu_b{b}_peak_vram_mb": r["peak_vram_mb"]})
        del net
        torch.cuda.empty_cache()
        cpu_net, _ = load_trained(m, "cpu")
        r = time_cpu(cpu_net, cpu_iters, max(3, warmup // 4))
        row.update({"cpu_b1_median_ms": r["median_ms"], "cpu_b1_q25_ms": r["q25_ms"], "cpu_b1_q75_ms": r["q75_ms"]})
        del cpu_net
        row.update(train_cost(m))
        rows.append(row)
        print(f"{NAME[m]:15s} params {row['params']:>9,d}  gpu b1 {row['gpu_b1_median_ms']:.3f} ms  "
              f"b64 {row['gpu_b64_median_ms']:.4f} ms/ECG  cpu {row['cpu_b1_median_ms']:.2f} ms", flush=True)
    meta = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cpu": cpu_name(), "cpu_threads": torch.get_num_threads(), "logical_cpus": os.cpu_count(),
            "input": f"[B, {LEADS}, {L}] (10 s, 100 Hz)", "gpu_precision": "bf16 autocast",
            "cpu_precision": "fp32", "warmup_iters": warmup, "gpu_iters_b1": gpu_iters,
            "gpu_iters_b64": gpu_iters_b64, "cpu_iters": cpu_iters,
            "weights": "final_<model>_noise_aware_bce_s42/best.pt", "bimamba2_backend": "pytorch (SSD)",
            "profiled_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    return pd.DataFrame(rows), meta


def to_md(df: pd.DataFrame, meta: dict) -> str:
    out = ["# Phase 7A deployment profile (6 architectures)", "",
           f"Input {meta['input']}; GPU {meta['gpu']} ({meta['gpu_precision']}, CUDA events, {meta['warmup_iters']} "
           f"warm-up iterations excluded); CPU {meta['cpu']} ({meta['cpu_precision']}, {meta['cpu_threads']} torch "
           f"threads). Latency per ECG: median [IQR]. Peak VRAM = max allocated during inference (weights included). "
           f"Training cost from the noise-aware deterministic finals (median epoch, peak training VRAM).", "",
           "| Model | Params | Checkpoint (MB) | GPU b1 ms/ECG | GPU b1 VRAM (MB) | GPU b64 ms/ECG | GPU b64 VRAM (MB) "
           "| CPU b1 ms/ECG | Train s/epoch | Train VRAM (GB) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        out.append(f"| {r.name} | {r.params:,d} | {r.ckpt_mb:.2f} | {r.gpu_b1_median_ms:.3f} [{r.gpu_b1_q25_ms:.3f}–"
                   f"{r.gpu_b1_q75_ms:.3f}] | {r.gpu_b1_peak_vram_mb:.1f} | {r.gpu_b64_median_ms:.4f} "
                   f"[{r.gpu_b64_q25_ms:.4f}–{r.gpu_b64_q75_ms:.4f}] | {r.gpu_b64_peak_vram_mb:.1f} | "
                   f"{r.cpu_b1_median_ms:.2f} [{r.cpu_b1_q25_ms:.2f}–{r.cpu_b1_q75_ms:.2f}] | "
                   f"{r.train_median_epoch_s:.1f} | {r.train_peak_vram_gb:.3f} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--gpu-iters", type=int, default=300)
    ap.add_argument("--gpu-iters-b64", type=int, default=60)
    ap.add_argument("--cpu-iters", type=int, default=40)
    ap.add_argument("--out", default=str(TABLES))
    a = ap.parse_args(argv)
    df, meta = profile(a.models, a.gpu_iters, a.gpu_iters_b64, a.cpu_iters)
    out = Path(a.out)
    df.to_csv(out / "phase7_deployment_profile.csv", index=False)
    (out / "phase7_deployment_profile.md").write_text(to_md(df, meta), encoding="utf-8")
    (out / "phase7_deployment_profile_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out / 'phase7_deployment_profile.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Aggregate final-run Fold-9 metrics across seeds (single source of truth: results/runs/final_*/).

Outputs (for --model M --tag T):
  results/tables/<T>_val_<short>.csv          long format: regime, view, policy, metric, class, mean, std, n, per-seed
  results/tables/<T>_train_<short>.csv        per-run training summary (epochs, best epoch, wall, VRAM, GPU temp)
  results/tables/<T>_val_<short>_summary.md   compact table used in the phase report

Usage: python -m experiments.aggregate_val --model resnet1d18 --tag phase3a1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.utils.run_io import RUNS, is_run_verified, read_json

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
SHORT = {"resnet1d18": "resnet18", "tcn": "tcn", "transformer1d": "transformer1d", "bilstm": "bilstm",
         "s4d": "s4d", "bimamba2": "bimamba2"}


def collect(model: str, loss: str = "bce"):
    runs = sorted(RUNS.glob(f"final_{model}_*_{loss}_s*"))
    rows, train = [], []
    for r in runs:
        if not is_run_verified(r):
            print(f"warning: {r.name} not verified, skipped", file=sys.stderr)
            continue
        cfg = yaml.safe_load((r / "config.yaml").read_text(encoding="utf-8"))
        regime, seed = cfg["experiment"]["regime"], int(cfg["experiment"]["seed"])
        vm = read_json(r / "val_metrics.json")
        for view, entry in vm["conditions"].items():
            for pol, mets in entry.items():
                if not isinstance(mets, dict) or pol.startswith("macro_ci95") or pol == "n_records":
                    continue
                for metric, per in mets.items():
                    for cls, v in per.items():
                        rows.append({"regime": regime, "seed": seed, "view": view, "policy": pol, "metric": metric,
                                     "class": cls, "value": np.nan if v is None else v})
        env = read_json(r / "env_meta.json")
        hist = pd.read_csv(r / "train_history.csv")
        train.append({"run": r.name, "regime": regime, "seed": seed, "epochs_run": env.get("epochs_run"),
                      "best_epoch": env.get("best_epoch"), "best_val_macro_auroc": env.get("best_val_macro_auroc"),
                      "wall_clock_s": env.get("wall_clock_s"), "train_s": float(hist["epoch_sec"].sum()),
                      "median_epoch_s": float(hist["epoch_sec"].iloc[1:].median()) if len(hist) > 1 else None,
                      "peak_vram_gb": env.get("peak_vram_gb"), "gpu_temp_max_c": env.get("gpu_temp_max_c"),
                      "commit": env.get("commit"), "dirty": env.get("dirty"),
                      "final_train_loss": float(hist["train_loss"].iloc[-1]),
                      "best_epoch_train_loss": float(hist.loc[hist["epoch"] == env.get("best_epoch"), "train_loss"].iloc[0]),
                      "best_epoch_val_loss": float(hist.loc[hist["epoch"] == env.get("best_epoch"), "val_loss"].iloc[0]),
                      "final_val_loss": float(hist["val_loss"].iloc[-1])})
    return pd.DataFrame(rows), pd.DataFrame(train)


def aggregate(long: pd.DataFrame) -> pd.DataFrame:
    keys = ["regime", "view", "policy", "metric", "class"]
    g = long.groupby(keys)["value"]
    agg = g.agg(mean="mean", std=lambda s: s.std(ddof=1), n="count").reset_index()
    wide = long.pivot_table(index=keys, columns="seed", values="value").add_prefix("s").reset_index()
    return agg.merge(wide, on=keys)


def pick(agg, regime, view, policy, metric, cls="macro"):
    r = agg[(agg.regime == regime) & (agg.view == view) & (agg.policy == policy) & (agg.metric == metric) & (agg["class"] == cls)]
    if r.empty:
        return "n/a"
    return f"{r['mean'].iloc[0]:.4f} ± {r['std'].iloc[0]:.4f}"


SUMMARY_ROWS = [
    ("Clean AUROC", "clean", "clean_fold9", "auroc"),
    ("0 dB AUROC", "mixed_+0dB", "clean_fold9", "auroc"),
    ("−6 dB AUROC", "mixed_-6dB", "clean_fold9", "auroc"),
    ("Clean FAR@95 (clean thr)", "clean", "clean_fold9", "far95"),
    ("0 dB FAR@95 (clean thr)", "mixed_+0dB", "clean_fold9", "far95"),
    ("−6 dB FAR@95 (clean thr)", "mixed_-6dB", "clean_fold9", "far95"),
    ("0 dB sens at clean thr", "mixed_+0dB", "clean_fold9", "sens_at_thr"),
    ("−6 dB sens at clean thr", "mixed_-6dB", "clean_fold9", "sens_at_thr"),
    ("BP 0 dB AUROC", "mixed_+0dB_bp", "clean_fold9_bp", "auroc"),
    ("BP −6 dB AUROC", "mixed_-6dB_bp", "clean_fold9_bp", "auroc"),
    ("BP 0 dB FAR@95 (bp thr)", "mixed_+0dB_bp", "clean_fold9_bp", "far95"),
    ("BP −6 dB FAR@95 (bp thr)", "mixed_-6dB_bp", "clean_fold9_bp", "far95"),
    ("BP 0 dB FAR@95 (clean thr, raw drift)", "mixed_+0dB_bp", "clean_fold9", "far95"),
    ("BP −6 dB FAR@95 (clean thr, raw drift)", "mixed_-6dB_bp", "clean_fold9", "far95"),
    ("Clean calibration slope", "clean", "clean_fold9", "cal_slope"),
    ("Clean ECE", "clean", "clean_fold9", "ece"),
    ("−6 dB calibration slope", "mixed_-6dB", "clean_fold9", "cal_slope"),
    ("−6 dB ECE", "mixed_-6dB", "clean_fold9", "ece"),
    ("Native-noisy AUROC (clean cond.)", "clean@native_noisy", "clean_fold9", "auroc"),
    ("Native-noisy FAR@95 (clean thr)", "clean@native_noisy", "clean_fold9", "far95"),
    ("Not-flagged AUROC", "clean@not_native_noisy", "clean_fold9", "auroc"),
    ("Not-flagged FAR@95 (clean thr)", "clean@not_native_noisy", "clean_fold9", "far95"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--loss", default="bce")
    a = ap.parse_args(argv)
    long, train = collect(a.model, a.loss)
    if long.empty:
        raise SystemExit("no verified final runs")
    agg = aggregate(long)
    short = SHORT[a.model]
    TABLES.mkdir(parents=True, exist_ok=True)
    agg.insert(0, "model", a.model)
    agg.to_csv(TABLES / f"{a.tag}_val_{short}.csv", index=False, float_format="%.6f")
    train.to_csv(TABLES / f"{a.tag}_train_{short}.csv", index=False, float_format="%.4f")
    regimes = [r for r in ("clean", "noise_aware") if r in set(agg.regime)]
    lines = [f"| Metric (Fold 9, macro; FAR over MI/STTC/CD/HYP) | " + " | ".join(f"{r} (mean ± sd, n=3)" for r in regimes) + " |",
             "|---|" + "---|" * len(regimes)]
    for label, view, pol, met in SUMMARY_ROWS:
        lines.append(f"| {label} | " + " | ".join(pick(agg, r, view, pol, met) for r in regimes) + " |")
    (TABLES / f"{a.tag}_val_{short}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print()
    print(train.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

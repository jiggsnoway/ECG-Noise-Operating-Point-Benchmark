"""Aggregate final-run Fold-9 metrics across seeds (single source of truth: results/runs/final_*/).

Outputs (for --model M --tag T):
  results/tables/<T>_val_<short>.csv          long format: regime, view, policy, metric, class, mean, std, n, per-seed
  results/tables/<T>_train_<short>.csv        per-run training summary (epochs, best epoch, LR schedule, wall, VRAM,
                                              GPU temp, commit + dirty flag)
  results/tables/<T>_val_<short>_summary.md   compact macro table used in the phase report
  results/tables/<T>_sens_<short>.csv / .md   per-class sensitivity + per-class FAR@95 at clean, 0 dB, -6 dB
                                              (clean_fold9 thresholds) - mandatory next to every macro FAR (D-40)

Usage: python -m experiments.aggregate_val --model resnet1d18 --tag phase3a1 [--runs-root DIR]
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
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")


def _hist_at(hist: pd.DataFrame, epoch, col):
    r = hist.loc[hist["epoch"] == epoch, col]
    return float(r.iloc[0]) if len(r) else float("nan")


def collect(model: str, loss: str = "bce", runs_root: Path | None = None, prefix: str = "final"):
    """prefix 'final' = core runs (default); 'ablation' with loss tag 'fa' / 'bp' = Phase 5 ablation runs (D-58)."""
    runs = sorted((runs_root or RUNS).glob(f"{prefix}_{model}_*_{loss}_s*"))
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
        be = env.get("best_epoch")
        sched = env.get("scheduler", cfg["optim"].get("scheduler", "cosine"))
        red = env.get("lr_reduction_epochs")
        train.append({"run": r.name, "regime": regime, "seed": seed, "scheduler": sched,
                      "epochs_run": env.get("epochs_run"), "best_epoch": be,
                      "best_val_macro_auroc": env.get("best_val_macro_auroc"),
                      "lr_reduction_epochs": " ".join(map(str, red)) if red is not None else "n/a (cosine)",
                      "n_lr_reductions": len(red) if red is not None else None,
                      "peak_lr": float(cfg["optim"]["lr"]), "lr_at_best_epoch": _hist_at(hist, be, "lr"),
                      "final_lr": float(env.get("final_lr", hist["lr"].iloc[-1])),
                      "wall_clock_s": env.get("wall_clock_s"), "train_s": float(hist["epoch_sec"].sum()),
                      "median_epoch_s": float(hist["epoch_sec"].iloc[1:].median()) if len(hist) > 1 else None,
                      "peak_vram_gb": env.get("peak_vram_gb"), "gpu_temp_max_c": env.get("gpu_temp_max_c"),
                      "commit": env.get("commit"), "dirty": env.get("dirty"),
                      "final_train_loss": float(hist["train_loss"].iloc[-1]),
                      "best_epoch_train_loss": _hist_at(hist, be, "train_loss"),
                      "best_epoch_val_loss": _hist_at(hist, be, "val_loss"),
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
    ("0 dB macro sens at clean thr (see per-class table)", "mixed_+0dB", "clean_fold9", "sens_at_thr"),
    ("−6 dB macro sens at clean thr (see per-class table)", "mixed_-6dB", "clean_fold9", "sens_at_thr"),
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

VIEW_LABEL = {"clean": "clean", "mixed_+0dB": "0 dB", "mixed_-6dB": "−6 dB"}
MET_LABEL = {"sens_at_thr": "sensitivity", "far95": "FAR@95"}


def per_class_table(agg: pd.DataFrame, regimes) -> pd.DataFrame:
    rows = []
    for reg in regimes:
        for view in VIEW_LABEL:
            for met in ("sens_at_thr", "far95"):
                q = agg[(agg.regime == reg) & (agg.view == view) & (agg.policy == "clean_fold9") & (agg.metric == met)]
                for _, r in q.iterrows():
                    rows.append({"regime": reg, "view": view, "metric": met, "class": r["class"],
                                 "mean": r["mean"], "std": r["std"], "n": r["n"],
                                 **{c: r[c] for c in r.index if c.startswith("s") and c[1:].isdigit()}})
    return pd.DataFrame(rows)


def per_class_markdown(sens: pd.DataFrame) -> list[str]:
    md = ["| Regime | Condition | Metric (clean_fold9 thr) | NORM | MI | STTC | CD | HYP | macro (MI/STTC/CD/HYP) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (reg, view, met), g in sens.groupby(["regime", "view", "metric"], sort=False):
        cells = {r["class"]: f"{r['mean']:.3f} ± {r['std']:.3f}" for _, r in g.iterrows()}
        md.append(f"| {reg} | {VIEW_LABEL[view]} | {MET_LABEL[met]} | "
                  + " | ".join(cells.get(c, "n/a") for c in CLASSES + ("macro",)) + " |")
    return md


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--loss", default="bce")
    ap.add_argument("--runs-root", help="directory holding the final_* run dirs (default results/runs)")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Windows cp1252 consoles cannot print the U+2212 minus in the summary
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    long, train = collect(a.model, a.loss, Path(a.runs_root) if a.runs_root else None)
    if long.empty:
        raise SystemExit("no verified final runs")
    agg = aggregate(long)
    short = SHORT[a.model]
    TABLES.mkdir(parents=True, exist_ok=True)
    agg.insert(0, "model", a.model)
    agg.to_csv(TABLES / f"{a.tag}_val_{short}.csv", index=False, float_format="%.6f")
    train.to_csv(TABLES / f"{a.tag}_train_{short}.csv", index=False, float_format="%.6g")
    regimes = [r for r in ("clean", "noise_aware") if r in set(agg.regime)]
    lines = [f"| Metric (Fold 9, macro; FAR over MI/STTC/CD/HYP) | " + " | ".join(f"{r} (mean ± sd, n=3)" for r in regimes) + " |",
             "|---|" + "---|" * len(regimes)]
    for label, view, pol, met in SUMMARY_ROWS:
        lines.append(f"| {label} | " + " | ".join(pick(agg, r, view, pol, met) for r in regimes) + " |")
    (TABLES / f"{a.tag}_val_{short}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sens = per_class_table(agg, regimes)
    sens.to_csv(TABLES / f"{a.tag}_sens_{short}.csv", index=False, float_format="%.6f")
    md = per_class_markdown(sens)
    (TABLES / f"{a.tag}_sens_{short}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(lines)); print(); print("\n".join(md)); print()
    print(train.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

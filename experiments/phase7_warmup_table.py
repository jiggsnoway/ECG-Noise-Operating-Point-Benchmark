"""Phase 7A.2 D-43 warmup sensitivity table (D-61; Fold 9 validation only, no Fold-10 access).

1D-Transformer, noise-aware regime, warmup 3 (the frozen finals final_transformer1d_noise_aware_bce_s*) vs 5 vs 8
(sensitivity_transformer_noise_aware_w{5,8}_s*), seeds 42/123/456. Every number is read from the runs'
val_metrics.json (Fold 9, clean_fold9 thresholds) and env_meta.json (best epoch, epochs run). Mean ± SD over seeds.
FAR@95 = macro over MI/STTC/CD/HYP; per-class sensitivity at −6 dB accompanies FAR (D-40); calibration = macro.
Output: results/tables/phase7_val_transformer_warmup.{csv,md}
Usage: python -m experiments.phase7_warmup_table
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_sensitivity import WARMUPS, run_id  # noqa: E402
from src.data.ptbxl import SUPERCLASSES  # noqa: E402

RUNS = ROOT / "results" / "runs"
TABLES = ROOT / "results" / "tables"
SEEDS = (42, 123, 456)
POL = "clean_fold9"

# (column, condition, metric, class)
COLS = [("clean AUROC", "clean", "auroc", "macro"),
        ("0 dB AUROC", "mixed_+0dB", "auroc", "macro"),
        ("−6 dB AUROC", "mixed_-6dB", "auroc", "macro"),
        ("clean FAR", "clean", "far95", "macro"),
        ("0 dB FAR", "mixed_+0dB", "far95", "macro"),
        ("−6 dB FAR", "mixed_-6dB", "far95", "macro"),
        ("clean cal β", "clean", "cal_slope", "macro"),
        ("clean ECE", "clean", "ece", "macro"),
        ("−6 dB cal β", "mixed_-6dB", "cal_slope", "macro"),
        ("−6 dB ECE", "mixed_-6dB", "ece", "macro")]
COLS += [(f"−6 dB sens {c}", "mixed_-6dB", "sens_at_thr", c) for c in SUPERCLASSES]


def run_dir(w: int, seed: int, runs_root: Path = RUNS) -> Path:
    if w == 3:
        return runs_root / f"final_transformer1d_noise_aware_bce_s{seed}"
    return runs_root / run_id(w, seed)


def collect(runs_root: Path = RUNS) -> pd.DataFrame:
    rows = []
    for w in (3, *WARMUPS):
        for s in SEEDS:
            d = run_dir(w, s, runs_root)
            vm = json.loads((d / "val_metrics.json").read_text(encoding="utf-8"))
            env = json.loads((d / "env_meta.json").read_text(encoding="utf-8"))
            row = {"warmup": w, "seed": s, "run": d.name, "commit": env["commit"][:7], "dirty": env["dirty"],
                   "best epoch": env["best_epoch"], "epochs run": env["epochs_run"]}
            for col, cond, metric, cls in COLS:
                row[col] = float(vm["conditions"][cond][POL][metric][cls])
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate(long: pd.DataFrame) -> pd.DataFrame:
    num = ["best epoch", "epochs run"] + [c[0] for c in COLS]
    out = []
    for w, g in long.groupby("warmup", sort=True):
        r = {"warmup": int(w), "n_seeds": len(g), "commits": ",".join(sorted(set(g["commit"]))),
             "all_clean": bool((~g["dirty"]).all())}
        for c in num:
            r[f"{c} mean"] = float(g[c].mean())
            r[f"{c} sd"] = float(g[c].std(ddof=1))
        out.append(r)
    return pd.DataFrame(out)


def _cell(r, c, nd=3):
    return f"{r[f'{c} mean']:.{nd}f} ± {r[f'{c} sd']:.{nd}f}"


def to_md(agg: pd.DataFrame, long: pd.DataFrame) -> str:
    lines = ["# Phase 7A D-43 warmup sensitivity: 1D-Transformer, noise-aware (Fold 9 validation)", "",
             "Warmup 3 = frozen finals (final_transformer1d_noise_aware_bce_s*); warmup 5/8 = "
             "sensitivity_transformer_noise_aware_w{5,8}_s* (tuned config, only optim.warmup_epochs changed; D-61). "
             "Mean ± SD over seeds 42/123/456. clean_fold9 thresholds; FAR@95 macro over MI/STTC/CD/HYP; "
             "calibration macro over 5 classes. Fold 10 not used.", ""]
    blocks = [("Discrimination and false alarms", [c[0] for c in COLS[:6]]),
              ("Calibration", [c[0] for c in COLS[6:10]]),
              ("Per-class sensitivity at −6 dB (D-40)", [c[0] for c in COLS[10:]])]
    for title, cols in blocks:
        lines += [f"### {title}", "", "| Warmup | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for _, r in agg.iterrows():
            lines.append(f"| {int(r['warmup'])} | " + " | ".join(_cell(r, c) for c in cols) + " |")
        lines.append("")
    lines += ["### Training", "", "| Warmup | Best epoch | Epochs run | Commit(s) | dirty=false |", "|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        lines.append(f"| {int(r['warmup'])} | {_cell(r, 'best epoch', 1)} | {_cell(r, 'epochs run', 1)} | "
                     f"{r['commits']} | {r['all_clean']} |")
    lines += ["", "### Per seed", "", "| Run | Best epoch | −6 dB AUROC | −6 dB FAR |", "|---|---|---|---|"]
    for _, r in long.iterrows():
        lines.append(f"| {r['run']} | {int(r['best epoch'])} | {r['−6 dB AUROC']:.4f} | {r['−6 dB FAR']:.4f} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    long = collect()
    agg = aggregate(long)
    agg.to_csv(TABLES / "phase7_val_transformer_warmup.csv", index=False)
    (TABLES / "phase7_val_transformer_warmup.md").write_text(to_md(agg, long), encoding="utf-8")
    print(f"wrote {TABLES / 'phase7_val_transformer_warmup.csv'} (+ .md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

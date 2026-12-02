"""Before/after comparison of two aggregated protocols for one model (e.g. 50-epoch cosine vs ReduceLROnPlateau).

Reads results/tables/<old>_val_<short>.csv, <old>_train_<short>.csv and the same for <new>; writes
results/tables/<out>_<short>.md.

Usage: python -m experiments.compare_protocols --model resnet1d18 --old phase3a1_cosine --new phase3a1 --out phase3a1b_before_after
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
SHORT = {"resnet1d18": "resnet18", "tcn": "tcn", "transformer1d": "transformer1d", "bilstm": "bilstm",
         "s4d": "s4d", "bimamba2": "bimamba2"}
ROWS = [("Clean AUROC", "clean", "auroc"), ("0 dB AUROC", "mixed_+0dB", "auroc"), ("−6 dB AUROC", "mixed_-6dB", "auroc"),
        ("Clean FAR@95", "clean", "far95"), ("0 dB FAR@95", "mixed_+0dB", "far95"), ("−6 dB FAR@95", "mixed_-6dB", "far95")]


def val(df, regime, view, metric):
    r = df[(df.regime == regime) & (df.view == view) & (df.policy == "clean_fold9") & (df.metric == metric)
           & (df["class"] == "macro")]
    return float(r["mean"].iloc[0]), float(r["std"].iloc[0])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    s = SHORT[a.model]
    vo, vn = pd.read_csv(TABLES / f"{a.old}_val_{s}.csv"), pd.read_csv(TABLES / f"{a.new}_val_{s}.csv")
    to, tn = pd.read_csv(TABLES / f"{a.old}_train_{s}.csv"), pd.read_csv(TABLES / f"{a.new}_train_{s}.csv")
    md = [f"## Fold-9 metrics (macro; FAR over MI/STTC/CD/HYP; clean_fold9 thresholds; mean ± SD, n = 3)", "",
          "| Metric | Regime | Old: 50-ep cosine | New: ReduceLROnPlateau | Δ (new − old) |", "|---|---|---|---|---|"]
    for label, view, met in ROWS:
        for reg in ("clean", "noise_aware"):
            (mo, so), (mn, sn) = val(vo, reg, view, met), val(vn, reg, view, met)
            md.append(f"| {label} | {reg} | {mo:.4f} ± {so:.4f} | {mn:.4f} ± {sn:.4f} | {mn - mo:+.4f} |")
    md += ["", "## Training dynamics (per seed 42 / 123 / 456)", "",
           "| Regime | Protocol | Best epoch | Epochs run | LR reductions after epoch | LR at best epoch | Final LR | Wall-clock (min) |",
           "|---|---|---|---|---|---|---|---|"]
    for reg in ("clean", "noise_aware"):
        for name, t in (("old cosine", to), ("new plateau", tn)):
            q = t[t.regime == reg].sort_values("seed", key=lambda c: c.map({42: 0, 123: 1, 456: 2}))
            fmt = lambda col, f="{}": " / ".join(f.format(v) for v in q[col])
            md.append(f"| {reg} | {name} | {fmt('best_epoch')} | {fmt('epochs_run')} | "
                      f"{' / '.join(str(v) if str(v) != 'nan' else '—' for v in q['lr_reduction_epochs'])} | "
                      f"{fmt('lr_at_best_epoch', '{:.2e}')} | {fmt('final_lr', '{:.2e}')} | "
                      f"{' / '.join(f'{v / 60:.1f}' for v in q['wall_clock_s'])} |")
    out = TABLES / f"{a.out}_{s}.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())

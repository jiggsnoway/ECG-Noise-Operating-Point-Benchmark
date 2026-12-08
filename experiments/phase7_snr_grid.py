"""Phase 7B.1 (D-62): full 7-point Fold-10 SNR grid for the 12 core arms, read-only aggregation.

Reads the EXISTING results/runs/final_<model>_<regime>_bce_s{42,123,456}/test_metrics.json (written once by the
Phase 6B unlock, D-60). No inference, no Fold-10 dataset, no write anywhere under results/runs/.
Per arm (6 models x clean/noise-aware) and condition (clean, mixed 24/18/12/6/0/-6 dB): 3-seed mean ± SD of
macro-AUROC, macro FAR@95%Sens (MI/STTC/CD/HYP) and per-class sensitivity (D-40), all at the frozen clean_fold9
thresholds.
Output: results/tables/phase6_test_snr_grid.{csv,md}
Usage: python -m experiments.phase7_snr_grid
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ptbxl import SUPERCLASSES  # noqa: E402
from src.evaluation.phase6_plan import MODELS, SEEDS  # noqa: E402

RUNS = ROOT / "results" / "runs"
TABLES = ROOT / "results" / "tables"
CONDS = ("clean", "mixed_+24dB", "mixed_+18dB", "mixed_+12dB", "mixed_+6dB", "mixed_+0dB", "mixed_-6dB")
LABEL = {"clean": "clean", "mixed_+24dB": "24", "mixed_+18dB": "18", "mixed_+12dB": "12", "mixed_+6dB": "6",
         "mixed_+0dB": "0", "mixed_-6dB": "-6"}
POL = "clean_fold9"
NAME = {"resnet1d18": "ResNet18-1D", "tcn": "TCN", "transformer1d": "1D-Transformer", "bilstm": "Bi-LSTM",
        "s4d": "S4D", "bimamba2": "BiMamba-2"}


def _read(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:          # read-only
        return json.load(fh)


def build(runs_root: Path = RUNS) -> pd.DataFrame:
    rows = []
    for regime in ("clean", "noise_aware"):
        for m in MODELS:
            arm = f"final_{m}_{regime}_bce"
            tms = [_read(runs_root / f"{arm}_s{s}" / "test_metrics.json")["conditions"] for s in SEEDS]
            for c in CONDS:
                row = {"arm": arm, "model": m, "regime": regime, "condition": c, "snr": LABEL[c]}
                vals = {"auroc": [t[c][POL]["auroc"]["macro"] for t in tms],
                        "far95": [t[c][POL]["far95"]["macro"] for t in tms]}
                for k in SUPERCLASSES:
                    vals[f"sens_{k}"] = [t[c][POL]["sens_at_thr"][k] for t in tms]
                for k, v in vals.items():
                    v = np.asarray(v, dtype=np.float64)
                    row[f"{k}_mean"], row[f"{k}_sd"] = float(v.mean()), float(v.std(ddof=1))
                rows.append(row)
    return pd.DataFrame(rows)


def to_md(df: pd.DataFrame) -> str:
    out = ["# Phase 6 Fold-10 TEST: full SNR grid (12 core arms; read-only aggregation, D-62)", "",
           "From the stored results/runs/final_*/test_metrics.json of the single Phase 6B unlock (no new inference). "
           "Mean ± SD over seeds 42/123/456; frozen clean_fold9 thresholds; FAR@95 macro over MI/STTC/CD/HYP. "
           "Per-class sensitivity at every SNR is in the CSV.", ""]
    for metric, title in (("auroc", "Macro-AUROC"), ("far95", "Macro FAR@95%Sens")):
        out += [f"### {title}", "", "| Model | Regime | " + " | ".join(LABEL[c] for c in CONDS) + " |",
                "|---|---|" + "---|" * len(CONDS)]
        for (arm, m, reg), g in df.groupby(["arm", "model", "regime"], sort=False):
            g = g.set_index("condition")
            out.append(f"| {NAME[m]} | {'NA' if reg == 'noise_aware' else 'clean'} | " + " | ".join(
                f"{g.loc[c, f'{metric}_mean']:.3f} ± {g.loc[c, f'{metric}_sd']:.3f}" for c in CONDS) + " |")
        out.append("")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    df = build()
    df.to_csv(TABLES / "phase6_test_snr_grid.csv", index=False)
    (TABLES / "phase6_test_snr_grid.md").write_text(to_md(df), encoding="utf-8")
    print(f"wrote results/tables/phase6_test_snr_grid.csv ({len(df)} rows, + .md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

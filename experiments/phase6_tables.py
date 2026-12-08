"""Phase 6B publication summary: 6-model Fold-10 test table (results/tables/phase6_test_6models.{csv,md}).

Every number is read from results/runs/final_*/test_metrics.json (frozen Fold-9 thresholds; 3-seed mean ± SD;
single models, no ensembling). Point estimates only; CIs for the preregistered contrasts are in
phase6_test_confirmatory.* / phase6_test_exploratory.* (experiments/phase6_stats.py).
FAR@95 = macro over MI/STTC/CD/HYP (clean_fold9 thresholds unless stated); band-passed rows use the matched
clean_fold9_bp thresholds (D-46) and report NORM sensitivity next to FAR. Per-class sensitivity accompanies
every FAR view (D-40). SNR-avg FAR (mean over the 6-level grid) is a descriptive column (exploratory X4.0 wording).
Usage: python -m experiments.phase6_tables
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
NAME = {"resnet1d18": "ResNet18-1D", "tcn": "TCN", "transformer1d": "1D-Transformer", "bilstm": "Bi-LSTM",
        "s4d": "S4D", "bimamba2": "BiMamba-2"}
SNRS = (-6, 0, 6, 12, 18, 24)

# (column, view, policy, metric, class)
COLS = [("clean AUROC", "clean", "clean_fold9", "auroc", "macro"),
        ("0 dB AUROC", "mixed_+0dB", "clean_fold9", "auroc", "macro"),
        ("−6 dB AUROC", "mixed_-6dB", "clean_fold9", "auroc", "macro"),
        ("clean FAR", "clean", "clean_fold9", "far95", "macro"),
        ("0 dB FAR", "mixed_+0dB", "clean_fold9", "far95", "macro"),
        ("−6 dB FAR", "mixed_-6dB", "clean_fold9", "far95", "macro"),
        ("SNR-avg FAR", "SNRAVG", "clean_fold9", "far95", "macro")]
COLS += [(f"−6 dB sens {c}", "mixed_-6dB", "clean_fold9", "sens_at_thr", c) for c in SUPERCLASSES]
COLS += [(f"0 dB sens {c}", "mixed_+0dB", "clean_fold9", "sens_at_thr", c) for c in SUPERCLASSES]
COLS += [("BP 0 dB FAR", "mixed_+0dB_bp", "clean_fold9_bp", "far95", "macro"),
         ("BP 0 dB sens NORM", "mixed_+0dB_bp", "clean_fold9_bp", "sens_at_thr", "NORM"),
         ("BP −6 dB FAR", "mixed_-6dB_bp", "clean_fold9_bp", "far95", "macro"),
         ("BP −6 dB sens NORM", "mixed_-6dB_bp", "clean_fold9_bp", "sens_at_thr", "NORM"),
         ("BP −6 dB sens HYP", "mixed_-6dB_bp", "clean_fold9_bp", "sens_at_thr", "HYP"),
         ("clean cal α", "clean", "clean_fold9", "cal_intercept", "macro"),
         ("clean cal β", "clean", "clean_fold9", "cal_slope", "macro"),
         ("clean ECE", "clean", "clean_fold9", "ece", "macro"),
         ("−6 dB cal α", "mixed_-6dB", "clean_fold9", "cal_intercept", "macro"),
         ("−6 dB cal β", "mixed_-6dB", "clean_fold9", "cal_slope", "macro"),
         ("−6 dB ECE", "mixed_-6dB", "clean_fold9", "ece", "macro"),
         ("native-noisy AUROC", "clean@native_noisy", "clean_fold9", "auroc", "macro"),
         ("native-noisy FAR", "clean@native_noisy", "clean_fold9", "far95", "macro")]
SINGLE = []
for nt in ("bw", "em", "ma"):
    SINGLE += [(f"{nt} −6 dB AUROC", f"{nt}_-6dB", "clean_fold9", "auroc", "macro"),
               (f"{nt} −6 dB FAR", f"{nt}_-6dB", "clean_fold9", "far95", "macro"),
               (f"{nt} −6 dB sens HYP", f"{nt}_-6dB", "clean_fold9", "sens_at_thr", "HYP")]


def value(tm: dict, view: str, pol: str, metric: str, cls: str) -> float:
    if view == "SNRAVG":
        return float(np.mean([value(tm, f"mixed_{s:+d}dB", pol, metric, cls) for s in SNRS]))
    c = tm["conditions"].get(view)
    if c is None or pol not in c:
        return float("nan")
    v = c[pol][metric][cls]
    return float("nan") if v is None else float(v)


def build(runs_root: Path = RUNS) -> pd.DataFrame:
    rows = []
    for regime in ("clean", "noise_aware"):
        for m in MODELS:
            tms = [json.loads((runs_root / f"final_{m}_{regime}_bce_s{s}" / "test_metrics.json")
                              .read_text(encoding="utf-8")) for s in SEEDS]
            row = {"model": m, "regime": regime}
            for col, view, pol, metric, cls in COLS + (SINGLE if regime == "noise_aware" else []):
                v = np.array([value(tm, view, pol, metric, cls) for tm in tms])
                row[f"{col} mean"] = float(np.mean(v))
                row[f"{col} sd"] = float(np.std(v, ddof=1))
            rows.append(row)
    return pd.DataFrame(rows)


def _cell(r, col, nd=3):
    m, s = r.get(f"{col} mean"), r.get(f"{col} sd")
    if m is None or not np.isfinite(m):
        return "—"
    sign = "+" if col.endswith("α") and m >= 0 else ""
    return f"{sign}{m:.{nd}f} ± {s:.{nd}f}"


def md_block(df, cols, title, regimes=("clean", "noise_aware")) -> list[str]:
    out = [f"### {title}", "", "| Model | Regime | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        if r["regime"] not in regimes:
            continue
        out.append(f"| {NAME[r['model']]} | {'NA' if r['regime'] == 'noise_aware' else 'clean'} | "
                   + " | ".join(_cell(r, c) for c in cols) + " |")
    return out + [""]


def to_md(df: pd.DataFrame) -> str:
    lines = ["# Phase 6B: 6-model Fold-10 TEST summary (frozen Fold-9 thresholds)", "",
             "Fold 10 (held-out test, one audited unlock, D-60). Mean ± SD over seeds 42/123/456 (single models, no "
             "ensembling). FAR = FAR@95%Sens macro over MI/STTC/CD/HYP at clean_fold9 thresholds; BP = 0.5–40 Hz "
             "inference band-pass at the matched clean_fold9_bp thresholds (D-46). SNR-avg FAR = mean over −6…24 dB "
             "(descriptive). Point estimates only: preregistered CIs/tests are in phase6_test_confirmatory.md.", ""]
    lines += md_block(df, [c[0] for c in COLS[:7]], "Discrimination and false alarms")
    lines += md_block(df, [c[0] for c in COLS[7:17]], "Per-class sensitivity at clean_fold9 thresholds (D-40)")
    lines += md_block(df, [c[0] for c in COLS[17:22]], "Band-passed input (matched clean_fold9_bp thresholds)")
    lines += md_block(df, [c[0] for c in COLS[22:28]], "Calibration (macro over 5 classes)")
    lines += md_block(df, [c[0] for c in COLS[28:]], "PTB-XL native-noisy subset")
    lines += md_block(df, [c[0] for c in SINGLE], "Single-artifact NSTDB noise at −6 dB (noise-aware models only)",
                      regimes=("noise_aware",))
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    df = build()
    df.to_csv(TABLES / "phase6_test_6models.csv", index=False)
    (TABLES / "phase6_test_6models.md").write_text(to_md(df), encoding="utf-8")
    print(f"wrote {TABLES / 'phase6_test_6models.csv'} ({len(df)} rows, + .md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

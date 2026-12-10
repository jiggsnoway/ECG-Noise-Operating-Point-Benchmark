"""POST HOC, EXPLORATORY (added after the single audited Georgia run): MI uncertainty and MI-excluded sensitivity.

Georgia G12EC has only 7 MI-positive records in the primary cohort, so MI sensitivity (and the pathology-macro
sensitivity that averages it in) is unstable. This script reads ONLY the stored Georgia predictions
(results/external/georgia/, written once by the audited run); it runs no model and opens no waveform.

  1. MI true positives per seed (k of n_MI) with exact Clopper-Pearson 95% intervals.
  2. Pathology-macro sensitivity over STTC, CD and HYP only (MI excluded), next to the pre-specified
     four-class macro, for clean-locked and blind-routed thresholds.

None of this replaces the pre-specified E1-E4 results.
Outputs: results/tables/phase10_georgia_mi_posthoc.{csv,md}

    python -m experiments.phase10_mi_posthoc
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.phase9b_external_stats import CONDS, DISPLAY, IN_DIR, MODELS, SEEDS, TABLES, load_inputs  # noqa: E402
from src.data.ptbxl import SUPERCLASSES  # noqa: E402

MI = SUPERCLASSES.index("MI")
NO_MI = [SUPERCLASSES.index(c) for c in ("STTC", "CD", "HYP")]
WITH_MI = [MI] + NO_MI


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def per_class_sens(y: np.ndarray, p: np.ndarray, thr: np.ndarray) -> np.ndarray:
    pred = p >= np.broadcast_to(thr, p.shape)
    yb = y.astype(bool)
    return (pred & yb).sum(0) / yb.sum(0), (pred & yb).sum(0)


def table(cohort: dict, runs: dict) -> pd.DataFrame:
    mask = cohort["in_primary"].astype(bool)
    y = cohort["y"][mask].astype(int)
    n_mi = int(y[:, MI].sum())
    rows = []
    for m in MODELS:
        for regime in ("clean", "noise_aware"):
            for cond in CONDS:
                pols = ["clean_locked"] + (["blind_routed"] if regime == "noise_aware" else [])
                for pol in pols:
                    ks, s4, s3 = [], [], []
                    for s in SEEDS:
                        r = runs[(m, regime, s)]
                        p = r[f"probs__{cond}"][mask].astype(np.float64)
                        thr = r["thr_clean"] if pol == "clean_locked" else r[f"thr_routed__{cond}"][mask]
                        sens, tp = per_class_sens(y, p, np.asarray(thr, dtype=np.float64))
                        ks.append(int(tp[MI]))
                        s4.append(float(sens[WITH_MI].mean()))
                        s3.append(float(sens[NO_MI].mean()))
                    cis = [clopper_pearson(k, n_mi) for k in ks]
                    rows.append({
                        "model": m, "architecture": DISPLAY[m], "regime": regime, "condition": cond, "policy": pol,
                        "n_mi": n_mi, "mi_tp_per_seed": "/".join(map(str, ks)),
                        "mi_sens_mean": float(np.mean(ks) / n_mi),
                        "mi_ci_lo_min": min(c[0] for c in cis), "mi_ci_hi_max": max(c[1] for c in cis),
                        "sens_macro4_mean": float(np.mean(s4)), "sens_macro3_noMI_mean": float(np.mean(s3)),
                        "sens_macro3_noMI_sd": float(np.std(s3, ddof=1)),
                    })
    return pd.DataFrame(rows)


def main() -> int:
    _, cohort, runs = load_inputs(IN_DIR)
    df = table(cohort, runs)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / "phase10_georgia_mi_posthoc.csv", index=False, float_format="%.6f")
    n = int(df.n_mi.iloc[0])
    md = ["# Georgia G12EC: MI uncertainty and MI-excluded sensitivity (POST HOC, EXPLORATORY)", "",
          f"MI-positive records in the primary cohort: {n}; one record changes a seed's MI sensitivity by "
          f"{1 / n:.3f}. Exact Clopper-Pearson 95% CI for k of {n}:", ""]
    md += [f"- {k}/{n}: [{clopper_pearson(k, n)[0]:.3f}, {clopper_pearson(k, n)[1]:.3f}]" for k in range(n, -1, -1)]
    md += ["", "| Arch | Regime | Cond | Policy | MI TP per seed | MI CI range | 4-class macro | 3-class macro (no MI) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        md.append(f"| {r.architecture} | {r.regime} | {r.condition} | {r.policy} | {r.mi_tp_per_seed} | "
                  f"[{r.mi_ci_lo_min:.3f}, {r.mi_ci_hi_max:.3f}] | {r.sens_macro4_mean:.3f} | "
                  f"{r.sens_macro3_noMI_mean:.3f} +/- {r.sens_macro3_noMI_sd:.3f} |")
    (TABLES / "phase10_georgia_mi_posthoc.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {len(df)} rows; n_MI = {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

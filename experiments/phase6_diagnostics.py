"""Phase 6 calibration-drift and failure-mode diagnostics (D-47, D-40, D-46, D-60). Point estimates only
(mean ± SD over seeds); CIs for preregistered endpoints come from experiments/phase6_stats.py.

--split test (Phase 6B, reads test_preds.npz / test_metrics.json) or --split val (Fold 9, read-only, usable
before the unlock). Thresholds are always the frozen thresholds_fold9.json. Tables (prefix phase6_test_diag_ or
phase6a_val_diag_) under results/tables/:
  calibration   per arm x condition x class: calibration-in-the-large alpha, slope beta, ECE, mean predicted
                probability, prevalence (6 core models x 2 regimes + 3 fa_asymmetric arms; clean + SNR grid).
                alpha < 0 together with mean P > prevalence = over-prediction (probabilities shifted up).
  sensitivity   per-class sensitivity NORM/MI/STTC/CD/HYP + macro FAR at clean / 0 / -6 dB, unfiltered and
                band-passed (bp under clean_fold9 AND clean_fold9_bp, D-46), every arm incl. bandpass_train.
  thresholds    Fold-9 threshold stability per class: bootstrap 95 % CI width, width / threshold, across-seed SD.
  oracle        exploratory: macro FAR / sens at frozen clean_fold9, frozen mixed_snr_fold9 and an ORACLE
                threshold re-locked on the evaluated condition itself (in-sample). oracle FAR isolates ranking
                degradation; frozen - oracle = threshold-shift error.
Usage: python -m experiments.phase6_diagnostics --split val
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ptbxl import SUPERCLASSES  # noqa: E402
from src.evaluation.metrics import calibration_intercept, calibration_slope, ece, fpr_sens_at  # noqa: E402
from src.evaluation.thresholding import lock_thresholds  # noqa: E402
from src.evaluation.phase6_plan import MODELS, SEEDS  # noqa: E402

RUNS = ROOT / "results" / "runs"
TABLES = ROOT / "results" / "tables"
SNRS = (24, 18, 12, 6, 0, -6)
CAL_CONDS = ("clean",) + tuple(f"mixed_{s:+d}dB" for s in SNRS)
SENS_CONDS = ("clean", "mixed_+0dB", "mixed_-6dB")
PATH = [c for c in SUPERCLASSES if c != "NORM"]


def calibration_arms() -> list[str]:
    arms = [f"final_{m}_{r}_bce" for m in MODELS for r in ("clean", "noise_aware")]
    return arms + [f"ablation_{m}_noise_aware_fa" for m in ("resnet1d18", "tcn", "bimamba2")]


def all_arms() -> list[str]:
    return calibration_arms() + [f"ablation_{m}_clean_bp" for m in ("resnet1d18", "tcn")]


def files(split: str) -> tuple[str, str]:
    return ("val_preds.npz", "val_metrics.json") if split == "val" else ("test_preds.npz", "test_metrics.json")


def _ms(v) -> tuple[float, float]:
    v = np.asarray(v, dtype=np.float64)
    return float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if len(v) > 1 else float("nan")


# ============================================================================ calibration drift
def calibration_table(runs_root: Path, split: str) -> pd.DataFrame:
    from src.utils.run_io import load_val_preds
    rows = []
    for arm in calibration_arms():
        per = {}
        for s in SEEDS:
            pr = load_val_preds(runs_root / f"{arm}_s{s}", files(split)[0])
            y = pr["targets"]
            for cond in CAL_CONDS:
                p = pr["preds"][cond]["probs"]
                for j, c in enumerate(SUPERCLASSES):
                    yj, pj = y[:, j].astype(int), p[:, j]
                    per.setdefault((cond, c), []).append(
                        (calibration_intercept(yj, pj), calibration_slope(yj, pj), ece(yj, pj), float(pj.mean()),
                         float(yj.mean())))
        for (cond, c), vals in per.items():
            v = np.array(vals)
            row = {"arm": arm, "condition": cond, "class": c}
            for k, name in enumerate(("cal_intercept", "cal_slope", "ece", "mean_prob", "prevalence")):
                row[f"{name}_mean"], row[f"{name}_sd"] = _ms(v[:, k])
            rows.append(row)
    df = pd.DataFrame(rows)
    mac = df.groupby(["arm", "condition"], sort=False)[[c for c in df.columns if c.endswith("_mean")]].mean() \
        .reset_index().assign(**{"class": "macro"})
    return pd.concat([df, mac], ignore_index=True)


# ============================================================================ sensitivity / failure modes
def sensitivity_table(runs_root: Path, split: str) -> pd.DataFrame:
    rows = []
    for arm in all_arms():
        mets = [json.loads((runs_root / f"{arm}_s{s}" / files(split)[1]).read_text(encoding="utf-8"))["conditions"]
                for s in SEEDS]
        for base in SENS_CONDS:
            views = [(base, "clean_fold9"), (base + "_bp", "clean_fold9"), (base + "_bp", "clean_fold9_bp")]
            for view, pol in views:
                if view not in mets[0] or pol not in mets[0][view]:
                    continue
                row = {"arm": arm, "view": view, "policy": pol}
                for c in SUPERCLASSES + ["macro"]:
                    row[f"sens_{c}_mean"], row[f"sens_{c}_sd"] = _ms([m[view][pol]["sens_at_thr"][c] for m in mets])
                row["far95_macro_mean"], row["far95_macro_sd"] = _ms([m[view][pol]["far95"]["macro"] for m in mets])
                row["auroc_macro_mean"], row["auroc_macro_sd"] = _ms([m[view][pol]["auroc"]["macro"] for m in mets])
                rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================ Fold-9 threshold stability
def threshold_table(runs_root: Path) -> pd.DataFrame:
    rows = []
    for arm in all_arms():
        thr = [json.loads((runs_root / f"{arm}_s{s}" / "thresholds_fold9.json").read_text(encoding="utf-8"))
               for s in SEEDS]
        for pol in ("clean_fold9", "mixed_snr_fold9"):
            for c in SUPERCLASSES:
                b = [t[pol]["bootstrap"][c] for t in thr]
                pts = [t[pol]["thresholds"][c] for t in thr]
                rows.append({"arm": arm, "policy": pol, "class": c, "n_positive": b[0]["n_positive"],
                             "threshold_mean": float(np.mean(pts)), "threshold_seed_sd": float(np.std(pts, ddof=1)),
                             "ci_width_mean": float(np.mean([x["ci_width"] for x in b])),
                             "ci_width_rel_mean": float(np.mean([x["ci_width"] / x["point"] for x in b])),
                             "ci_width_rel_max": float(np.max([x["ci_width"] / x["point"] for x in b]))})
    return pd.DataFrame(rows)


# ============================================================================ oracle thresholds (exploratory)
def oracle_table(runs_root: Path, split: str) -> pd.DataFrame:
    from src.utils.run_io import load_val_preds
    rows = []
    for arm in calibration_arms():
        acc = {}
        for s in SEEDS:
            run = runs_root / f"{arm}_s{s}"
            pr = load_val_preds(run, files(split)[0])
            thr = json.loads((run / "thresholds_fold9.json").read_text(encoding="utf-8"))
            y = pr["targets"]
            for cond in CAL_CONDS:
                p = pr["preds"][cond]["probs"]
                pols = {"clean_fold9": thr["clean_fold9"]["thresholds"],
                        "mixed_snr_fold9": thr["mixed_snr_fold9"]["thresholds"],
                        "oracle_same_condition": lock_thresholds(y, p)}
                for pol, t in pols.items():
                    fs = [fpr_sens_at(y[:, j].astype(int), p[:, j], t[c]) for j, c in enumerate(SUPERCLASSES)
                          if c != "NORM"]
                    acc.setdefault((cond, pol), []).append((np.mean([f[0] for f in fs]), np.mean([f[1] for f in fs])))
        for (cond, pol), v in acc.items():
            v = np.array(v)
            rows.append({"arm": arm, "condition": cond, "policy": pol,
                         "far95_macro_mean": float(v[:, 0].mean()), "far95_macro_sd": float(v[:, 0].std(ddof=1)),
                         "sens_macro_mean": float(v[:, 1].mean()), "sens_macro_sd": float(v[:, 1].std(ddof=1))})
    df = pd.DataFrame(rows)
    o = df[df.policy == "oracle_same_condition"].set_index(["arm", "condition"])["far95_macro_mean"]
    df["threshold_shift_error"] = [r.far95_macro_mean - o[(r.arm, r.condition)] for r in df.itertuples()]
    return df


# ============================================================================ markdown
def short(arm: str) -> str:
    return arm.replace("final_", "").replace("ablation_", "abl:").replace("_noise_aware", " NA") \
        .replace("_clean", " clean").replace("_bce", "")


def md_calibration(df: pd.DataFrame, header: str) -> str:
    m = df[df["class"] == "macro"]
    out = [header, "", "Macro over 5 classes (per-class rows in the CSV). α = calibration-in-the-large (α < 0: "
           "over-prediction), β = slope, mean P vs prevalence.", "",
           "| arm | condition | α | β | ECE | mean P | prevalence |", "|---|---|---|---|---|---|---|"]
    for r in m.itertuples():
        out.append(f"| {short(r.arm)} | {r.condition} | {r.cal_intercept_mean:+.3f} | {r.cal_slope_mean:.3f} | "
                   f"{r.ece_mean:.3f} | {r.mean_prob_mean:.3f} | {r.prevalence_mean:.3f} |")
    return "\n".join(out) + "\n"


def md_sensitivity(df: pd.DataFrame, header: str) -> str:
    out = [header, "", "| arm | view | policy | NORM | MI | STTC | CD | HYP | macro sens | macro FAR@95 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        cls = " | ".join(f"{getattr(r, f'sens_{c}_mean'):.3f}" for c in SUPERCLASSES)
        out.append(f"| {short(r.arm)} | {r.view} | {r.policy} | {cls} | {r.sens_macro_mean:.3f} | "
                   f"{r.far95_macro_mean:.3f} |")
    return "\n".join(out) + "\n"


def md_thresholds(df: pd.DataFrame, header: str) -> str:
    d = df[df.policy == "clean_fold9"]
    out = [header, "", "clean_fold9 policy (mixed_snr_fold9 rows in the CSV).", "",
           "| arm | class | n pos | thr mean | seed SD | CI width | CI width / thr (mean, max) |",
           "|---|---|---|---|---|---|---|"]
    for r in d.itertuples():
        out.append(f"| {short(r.arm)} | {r._3} | {r.n_positive} | {r.threshold_mean:.4f} | {r.threshold_seed_sd:.4f} | "
                   f"{r.ci_width_mean:.4f} | {r.ci_width_rel_mean:.2f}, {r.ci_width_rel_max:.2f} |")
    return "\n".join(out) + "\n"


def md_oracle(df: pd.DataFrame, header: str) -> str:
    d = df[df.condition.isin(["clean", "mixed_+0dB", "mixed_-6dB"])]
    out = [header, "", "EXPLORATORY. oracle = threshold re-locked in-sample on the evaluated condition (not a "
           "deployable policy).", "", "| arm | condition | policy | macro FAR@95 | macro sens | FAR − oracle FAR |",
           "|---|---|---|---|---|---|"]
    for r in d.itertuples():
        out.append(f"| {short(r.arm)} | {r.condition} | {r.policy} | {r.far95_macro_mean:.3f} | "
                   f"{r.sens_macro_mean:.3f} | {r.threshold_shift_error:+.3f} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--runs-root", default=str(RUNS))
    ap.add_argument("--out", default=str(TABLES))
    ap.add_argument("--only", nargs="+", choices=["calibration", "sensitivity", "thresholds", "oracle"],
                    default=["calibration", "sensitivity", "thresholds", "oracle"])
    a = ap.parse_args(argv)
    runs_root, out = Path(a.runs_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = "phase6a_val_diag" if a.split == "val" else "phase6_test_diag"
    fold = "Fold 9 (validation; thresholds were locked on this fold)" if a.split == "val" else "Fold 10 (test)"
    builders = {"calibration": (lambda: calibration_table(runs_root, a.split), md_calibration),
                "sensitivity": (lambda: sensitivity_table(runs_root, a.split), md_sensitivity),
                "thresholds": (lambda: threshold_table(runs_root), md_thresholds),
                "oracle": (lambda: oracle_table(runs_root, a.split), md_oracle)}
    for name in a.only:
        build, md = builders[name]
        df = build()
        df.to_csv(out / f"{prefix}_{name}.csv", index=False)
        hdr = f"# Phase 6 diagnostics: {name} — {fold}\n\nMean over seeds 42/123/456; frozen Fold-9 thresholds."
        (out / f"{prefix}_{name}.md").write_text(md(df, hdr), encoding="utf-8")
        print(f"wrote {out / f'{prefix}_{name}.csv'} ({len(df)} rows, + .md)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Phase 9B.1.2: Fold-9 gate for blind-SQI-routed thresholds (draft D-64). Fold 9 only; no inference, no Fold 10.

Inputs (read-only):
  results/runs/final_<model>_noise_aware_bce_s{42,123,456}/val_preds.npz   stored Fold-9 probabilities per condition
  results/sqi/fold9_pred_snr.npz                                         blind SNR estimates on the SAME Fold-9
      inputs (regenerated bit-identically; experiments/train_blind_sqi.py), estimator trained on Folds 1-8
Protocol: 5-fold patient-grouped CV inside Fold 9 (seed 42; every patient in one fold). On the 4/5 training part,
  per-class 95%-sensitivity thresholds are fitted at each level s in {-6,0,6,12,18,24,30=clean}. On the held-out 1/5,
  for an evaluation condition (clean / 0 dB / -6 dB / ...) each ECG gets thresholds from its BLIND estimated SNR
  ("interp": linear interpolation, clamp [-6,30]; "nearest": nearest level). Out-of-fold decisions are pooled over
  the 5 folds and FAR (macro over MI/STTC/CD/HYP) and per-class sensitivity are computed on all 2,146 records.
Comparators (same CV folds): clean-locked (thresholds fitted on clean, training 4/5) and true-SNR routing (each ECG
  routed with its true level = SNR-matched upper bound). The stored full-Fold-9 clean-locked operating point
  (thresholds_fold9.json, in-sample) is reported alongside for reference.
Outputs: results/tables/phase9b1_val_blind_sqi_routing.{csv,md}, phase9b1_val_blind_sqi_routing_runs.csv,
  results/sqi/fold9_snr_thresholds.json (full-Fold-9 per-level thresholds for the 18 noise-aware runs; frozen).
Go/No-Go criteria are fixed in GATE below (set before the routed results were computed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ptbxl import SUPERCLASSES  # noqa: E402
from src.sqi.routing import (CLEAN_SENTINEL_DB, LEVELS, ROUTES, fit_level_thresholds, level_condition,  # noqa: E402
                             patient_folds, rates, route_thresholds)

RUNS = ROOT / "results" / "runs"
SQI = ROOT / "results" / "sqi"
TABLES = ROOT / "results" / "tables"
MODELS = ("resnet1d18", "bilstm", "tcn", "transformer1d", "s4d", "bimamba2")
DISPLAY = {"resnet1d18": "ResNet18-1D", "bilstm": "BiLSTM", "tcn": "TCN", "transformer1d": "Transformer-1D",
           "s4d": "S4D", "bimamba2": "BiMamba-2"}
SEEDS = (42, 123, 456)
EVAL_CONDS = ("clean", "mixed_+24dB", "mixed_+18dB", "mixed_+12dB", "mixed_+6dB", "mixed_+0dB", "mixed_-6dB")
TABLE_CONDS = ("clean", "mixed_+0dB", "mixed_-6dB")
COND_LABEL = {"clean": "Clean", "mixed_+0dB": "0 dB", "mixed_-6dB": "-6 dB"}
TRUE_DB = {c: (CLEAN_SENTINEL_DB if c == "clean" else float(c.split("_")[1][:-2])) for c in EVAL_CONDS}
K_FOLDS, CV_SEED = 5, 42
# Gate (fixed before results; mean over 3 seeds, primary route = interp, blind SNR):
GATE = {
    "G1_clean_far_margin": 0.01,      # every arch: routed clean FAR <= clean-locked (CV) clean FAR + 0.01
    "G2_min_macro_sens": 0.93,        # every arch, clean/0/-6 dB: routed macro pathology sensitivity >= 0.93
    "G3_bimamba2_far_and_sd": True,   # BiMamba-2 -6 dB: routed FAR mean < clean-locked mean AND seed SD <= clean-locked
    "G4_oracle_gap": 0.02,            # informational: routed -6 dB FAR <= true-SNR-routed FAR + 0.02 per arch
}


def run_dir(m: str, s: int) -> Path:
    return RUNS / f"final_{m}_noise_aware_bce_s{s}"


def load_run(m: str, s: int):
    d = np.load(run_dir(m, s) / "val_preds.npz", allow_pickle=False)
    probs = {c: d[f"probs__{c}"].astype(np.float64) for c in EVAL_CONDS}
    thr = json.loads((run_dir(m, s) / "thresholds_fold9.json").read_text(encoding="utf-8"))
    return d["record_ids"], d["patient_ids"], d["targets"], probs, thr


def evaluate_run(y, pid, probs, snr_hat, folds) -> list[dict]:
    """Pooled out-of-fold decisions for each policy x condition."""
    by_level = {s: probs[level_condition(s)] for s in LEVELS}
    n = len(y)
    pol = ["clean_locked_cv", "true_snr_cv"] + [f"blind_{r}" for r in ROUTES]
    thr_oof = {(p, c): np.zeros((n, len(SUPERCLASSES))) for p in pol for c in EVAL_CONDS}
    for k in range(K_FOLDS):
        tr, te = folds != k, folds == k
        tgrid = fit_level_thresholds(y[tr], {s: v[tr] for s, v in by_level.items()})
        clean_row = tgrid[LEVELS.index(CLEAN_SENTINEL_DB)]
        for c in EVAL_CONDS:
            thr_oof[("clean_locked_cv", c)][te] = clean_row
            thr_oof[("true_snr_cv", c)][te] = route_thresholds(tgrid, np.full(te.sum(), TRUE_DB[c]), "nearest")
            for r in ROUTES:
                thr_oof[(f"blind_{r}", c)][te] = route_thresholds(tgrid, snr_hat[c][te], r)
    rows = []
    for (p, c), t in thr_oof.items():
        rows.append({"policy": p, "condition": c, **rates(y, probs[c], t)})
    return rows


def freeze_thresholds(out: Path) -> dict:
    frozen = {"phase": "9B.1.2 (draft D-64)", "levels_db": list(LEVELS), "clean_sentinel_db": CLEAN_SENTINEL_DB,
              "rule": "per level: largest tau with sensitivity >= 0.95 on full Fold 9 (positive iff p >= tau)",
              "routing": {"primary": "interp (linear in SNR, clamp [-6, 30])", "secondary": "nearest level"},
              "classes": SUPERCLASSES, "runs": {}}
    for m in MODELS:
        for s in SEEDS:
            _, _, y, probs, _ = load_run(m, s)
            tg = fit_level_thresholds(y, {lv: probs[level_condition(lv)] for lv in LEVELS})
            frozen["runs"][run_dir(m, s).name] = {f"{lv:g}": dict(zip(SUPERCLASSES, map(float, tg[k])))
                                                   for k, lv in enumerate(LEVELS)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    return frozen


def gate(summary: pd.DataFrame) -> dict:
    g = {}
    def val(m, c, p, col="far_mean"):
        r = summary[(summary.model == m) & (summary.condition == c) & (summary.policy == p)]
        return float(r[col].iloc[0])
    g1 = {m: val(m, "clean", "blind_interp") <= val(m, "clean", "clean_locked_cv") + GATE["G1_clean_far_margin"]
          for m in MODELS}
    g2 = {m: all(val(m, c, "blind_interp", "sens_path_macro_mean") >= GATE["G2_min_macro_sens"] for c in TABLE_CONDS)
          for m in MODELS}
    b_far = val("bimamba2", "mixed_-6dB", "blind_interp") < val("bimamba2", "mixed_-6dB", "clean_locked_cv")
    b_sd = (val("bimamba2", "mixed_-6dB", "blind_interp", "far_sd")
            <= val("bimamba2", "mixed_-6dB", "clean_locked_cv", "far_sd"))
    g4 = {m: val(m, "mixed_-6dB", "blind_interp") <= val(m, "mixed_-6dB", "true_snr_cv") + GATE["G4_oracle_gap"]
          for m in MODELS}
    g = {"criteria": GATE, "G1_clean_far": g1, "G2_sensitivity": g2,
         "G3_bimamba2": {"far_lower": b_far, "seed_sd_not_higher": b_sd}, "G4_oracle_gap_informational": g4}
    g["GO"] = bool(all(g1.values()) and all(g2.values()) and b_far and b_sd)
    return g


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snr", type=Path, default=SQI / "fold9_pred_snr.npz")
    ap.add_argument("--tables", type=Path, default=TABLES)
    ap.add_argument("--frozen", type=Path, default=SQI / "fold9_snr_thresholds.json")
    a = ap.parse_args(argv)
    sq = np.load(a.snr, allow_pickle=False)
    snr_hat = {c: sq[f"pred__{c}"].astype(np.float64) for c in EVAL_CONDS}
    rows, ref_rid = [], None
    for m in MODELS:
        for s in SEEDS:
            rid, pid, y, probs, thr = load_run(m, s)
            if ref_rid is None:
                ref_rid = rid
                if not np.array_equal(rid, sq["record_ids"]):
                    raise RuntimeError("SQI estimates and stored predictions are not aligned by record id")
                folds = patient_folds(pid, K_FOLDS, CV_SEED)
            assert np.array_equal(rid, ref_rid)
            for r in evaluate_run(y, pid, probs, snr_hat, folds):
                rows.append({"model": m, "seed": s, **r})
            stored = np.array([thr["clean_fold9"]["thresholds"][c] for c in SUPERCLASSES])
            for c in EVAL_CONDS:
                rows.append({"model": m, "seed": s, "policy": "clean_locked_stored", "condition": c,
                             **rates(y, probs[c], stored)})
    runs = pd.DataFrame(rows)
    metric_cols = ["far", "sens_path_macro"] + [f"sens_{c}" for c in SUPERCLASSES]
    summ = (runs.groupby(["model", "policy", "condition"])[metric_cols]
            .agg(["mean", lambda v: v.std(ddof=1)]))
    summ.columns = [f"{c}_{'mean' if f == 'mean' else 'sd'}" for c, f in summ.columns]
    summ = summ.reset_index()
    order = {m: i for i, m in enumerate(MODELS)}
    corder = {c: i for i, c in enumerate(EVAL_CONDS)}
    summ = summ.sort_values(["model", "condition", "policy"], key=lambda s: s.map(order) if s.name == "model" else (
        s.map(corder) if s.name == "condition" else s)).reset_index(drop=True)
    a.tables.mkdir(parents=True, exist_ok=True)
    runs.to_csv(a.tables / "phase9b1_val_blind_sqi_routing_runs.csv", index=False, float_format="%.6f")
    summ.insert(1, "architecture", summ.model.map(DISPLAY))
    summ.to_csv(a.tables / "phase9b1_val_blind_sqi_routing.csv", index=False, float_format="%.6f")
    g = gate(summ)
    frozen = freeze_thresholds(a.frozen)

    def cell(m, c, p, col):
        r = summ[(summ.model == m) & (summ.condition == c) & (summ.policy == p)].iloc[0]
        return r[f"{col}_mean"], r[f"{col}_sd"]
    pols = [("clean_locked_cv", "Clean-locked (CV)"), ("blind_interp", "Blind-routed interp"),
            ("blind_nearest", "Blind-routed nearest"), ("true_snr_cv", "True-SNR routed (upper bound)")]
    md = ["# Phase 9B.1 Fold-9 gate: blind-SQI-routed thresholds (noise-aware models, 3 seeds)", "",
          "5-fold patient-grouped CV inside Fold 9 (seed 42). FAR = macro false-alarm rate over MI/STTC/CD/HYP; "
          "cells are mean ± SD over seeds 42/123/456. Sens = macro pathology sensitivity; per-class sensitivity "
          "for all five classes is in the CSV. Target sensitivity 0.95.", ""]
    for c in TABLE_CONDS:
        md += [f"## {COND_LABEL[c]}", "",
               "| Architecture | " + " | ".join(f"{lab} FAR | {lab} Sens" for _, lab in pols) + " |",
               "|---|" + "---|---|" * len(pols)]
        for m in MODELS:
            cells = []
            for p, _ in pols:
                fm, fs = cell(m, c, p, "far")
                sm, ss = cell(m, c, p, "sens_path_macro")
                cells += [f"{fm:.3f} ± {fs:.3f}", f"{sm:.3f} ± {ss:.3f}"]
            md.append(f"| {DISPLAY[m]} | " + " | ".join(cells) + " |")
        md += [""]
    md += ["## Per-class sensitivity, blind-routed interp (mean over seeds)", "",
           "| Architecture | Condition | " + " | ".join(SUPERCLASSES) + " |", "|---|---|" + "---|" * 5]
    for m in MODELS:
        for c in TABLE_CONDS:
            md.append(f"| {DISPLAY[m]} | {COND_LABEL[c]} | " + " | ".join(
                f"{cell(m, c, 'blind_interp', f'sens_{k}')[0]:.3f}" for k in SUPERCLASSES) + " |")
    md += ["", "## Gate (criteria fixed before results)", "", "```", json.dumps(g, indent=2), "```", ""]
    (a.tables / "phase9b1_val_blind_sqi_routing.md").write_text("\n".join(md), encoding="utf-8")
    (a.tables / "phase9b1_val_blind_sqi_gate.json").write_text(json.dumps(g, indent=2), encoding="utf-8")
    print(json.dumps(g, indent=2))
    print("frozen thresholds:", a.frozen, hashlib.sha256(a.frozen.read_bytes()).hexdigest(), len(frozen["runs"]), "runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())

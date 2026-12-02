"""Build thresholds_fold9.json and val_metrics.json from a run's val_preds.npz.

Everything here is a pure function of val_preds.npz, so metrics can always be recomputed and
checked against the stored JSON (run-IO round-trip test).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.ptbxl import SUPERCLASSES

from .bootstrap import N_BOOT, PatientBootstrap
from .metrics import METRIC_NAMES, per_class_metrics
from .thresholding import POLICIES, TARGET_SENS, lock_thresholds, threshold_bootstrap

POLICY_SOURCE = {"clean_fold9": "clean", "mixed_snr_fold9": "mixed_snr"}


def build_thresholds(vp: dict, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    y, pid = vp["targets"], vp["patient_ids"]
    out = {"target_sensitivity": TARGET_SENS, "rule": "largest tau with sensitivity >= target; positive iff p >= tau",
           "n_boot": n_boot, "bootstrap_unit": "patient_id"}
    for pol in POLICIES:
        src = POLICY_SOURCE[pol]
        p = vp["preds"][src]["probs"]
        out[pol] = {"source_condition": src,
                    "thresholds": lock_thresholds(y, p),
                    "bootstrap": threshold_bootstrap(y, p, pid, n_boot=n_boot, seed=seed)}
    return out


def build_val_metrics(vp: dict, thresholds: dict, n_boot: int = N_BOOT, seed: int = 0,
                      ci_conditions: tuple[str, ...] | None = None) -> dict:
    """Point metrics for every condition under both threshold policies; patient-level bootstrap CIs
    for the macro metrics on `ci_conditions` (default: all conditions)."""
    y, pid = vp["targets"], vp["patient_ids"]
    conds = list(vp["preds"])
    ci_conditions = conds if ci_conditions is None else ci_conditions
    out = {"classes": list(SUPERCLASSES), "n_records": int(len(y)), "n_patients": int(len(np.unique(pid))),
           "f1_threshold": 0.5, "far_macro_classes": [c for c in SUPERCLASSES if c != "NORM"],
           "conditions": {}}
    for cond in conds:
        p = vp["preds"][cond]["probs"]
        entry = {}
        for pol in POLICIES:
            thr = np.array([thresholds[pol]["thresholds"][c] for c in SUPERCLASSES])
            entry[pol] = per_class_metrics(y, p, far_thresholds=thr)
        if cond in ci_conditions:
            bs = PatientBootstrap(pid, n_boot, seed)
            thr_c = np.array([thresholds["clean_fold9"]["thresholds"][c] for c in SUPERCLASSES])
            keys = [m for m in METRIC_NAMES]

            def stat(ix, p=p, thr_c=thr_c):
                m = per_class_metrics(y[ix], p[ix], far_thresholds=thr_c)
                return [m[k]["macro"] for k in keys]

            mat = PatientBootstrap.replicate_matrix(bs, stat)
            entry["macro_ci95_clean_fold9_thresholds"] = {
                k: {"lo": float(np.nanpercentile(mat[:, i], 2.5)), "hi": float(np.nanpercentile(mat[:, i], 97.5))}
                for i, k in enumerate(keys)}
        out["conditions"][cond] = entry
    return out


def recompute_from_run(run: Path, n_boot: int = N_BOOT, seed: int = 0, ci_conditions=None) -> tuple[dict, dict]:
    from src.utils.run_io import load_val_preds
    vp = load_val_preds(run)
    thr = build_thresholds(vp, n_boot=n_boot, seed=seed)
    return thr, build_val_metrics(vp, thr, n_boot=n_boot, seed=seed, ci_conditions=ci_conditions)

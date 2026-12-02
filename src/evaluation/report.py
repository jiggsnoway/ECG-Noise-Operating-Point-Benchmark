"""Build thresholds_fold9.json and val_metrics.json from a run's val_preds.npz.

Everything here is a pure function of val_preds.npz, so metrics can always be recomputed and
checked against the stored JSON (run-IO round-trip test).

Threshold policies (all locked on Fold 9):
  clean_fold9      <- condition "clean"      applied to every condition
  mixed_snr_fold9  <- condition "mixed_snr"  applied to every condition
  clean_fold9_bp   <- condition "clean_bp"   applied to band-passed ("*_bp") conditions only
For a band-passed condition, clean_fold9 shows the raw score-shift drift caused by filtering an
unfiltered-calibrated model; clean_fold9_bp is the fair operating point of the filter pipeline.

Subsets (boolean record masks stored in val_preds.npz, e.g. native_noisy = PTB-XL quality-flagged)
are evaluated on `subset_conditions` as "<cond>@<subset>" and "<cond>@not_<subset>".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.ptbxl import SUPERCLASSES

from .bootstrap import N_BOOT, PatientBootstrap
from .metrics import METRIC_NAMES, per_class_metrics
from .thresholding import POLICIES, TARGET_SENS, lock_thresholds, threshold_bootstrap

POLICY_SOURCE = {"clean_fold9": "clean", "mixed_snr_fold9": "mixed_snr", "clean_fold9_bp": "clean_bp"}
BP_ONLY_POLICIES = ("clean_fold9_bp",)


def available_policies(vp: dict) -> list[str]:
    return [p for p in POLICIES if POLICY_SOURCE[p] in vp["preds"]]


def build_thresholds(vp: dict, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    y, pid = vp["targets"], vp["patient_ids"]
    out = {"target_sensitivity": TARGET_SENS, "rule": "largest tau with sensitivity >= target; positive iff p >= tau",
           "n_boot": n_boot, "bootstrap_unit": "patient_id"}
    for pol in available_policies(vp):
        src = POLICY_SOURCE[pol]
        p = vp["preds"][src]["probs"]
        out[pol] = {"source_condition": src,
                    "thresholds": lock_thresholds(y, p),
                    "bootstrap": threshold_bootstrap(y, p, pid, n_boot=n_boot, seed=seed)}
    return out


def _policies_for(cond: str, thresholds: dict) -> list[str]:
    base = cond.split("@")[0]
    pols = [p for p in POLICIES if p in thresholds]
    return [p for p in pols if p not in BP_ONLY_POLICIES or base.endswith("_bp")]


def build_val_metrics(vp: dict, thresholds: dict, n_boot: int = N_BOOT, seed: int = 0,
                      ci_conditions: tuple[str, ...] | None = None,
                      subset_conditions: tuple[str, ...] = ("clean",)) -> dict:
    """Point metrics for every condition (and subset view) under its threshold policies; patient-level
    bootstrap CIs (clean_fold9 thresholds) for the macro metrics on `ci_conditions`."""
    y_all, pid_all = vp["targets"], vp["patient_ids"]
    views: dict[str, tuple[str, np.ndarray]] = {c: (c, np.ones(len(y_all), bool)) for c in vp["preds"]}
    for sname, mask in vp.get("subsets", {}).items():
        for c in subset_conditions:
            if c in vp["preds"]:
                views[f"{c}@{sname}"] = (c, np.asarray(mask, bool))
                views[f"{c}@not_{sname}"] = (c, ~np.asarray(mask, bool))
    ci_conditions = tuple(views) if ci_conditions is None else tuple(ci_conditions)
    out = {"classes": list(SUPERCLASSES), "n_records": int(len(y_all)), "n_patients": int(len(np.unique(pid_all))),
           "f1_threshold": 0.5, "far_macro_classes": [c for c in SUPERCLASSES if c != "NORM"],
           "policy_sources": {p: POLICY_SOURCE[p] for p in POLICIES if p in thresholds},
           "subset_sizes": {k: int(v.sum()) for k, v in vp.get("subsets", {}).items()},
           "conditions": {}}
    for view, (cond, mask) in views.items():
        y, pid, p = y_all[mask], pid_all[mask], vp["preds"][cond]["probs"][mask]
        entry = {"n_records": int(mask.sum())}
        for pol in _policies_for(view, thresholds):
            thr = np.array([thresholds[pol]["thresholds"][c] for c in SUPERCLASSES])
            entry[pol] = per_class_metrics(y, p, far_thresholds=thr)
        if view in ci_conditions:
            bs = PatientBootstrap(pid, n_boot, seed)
            thr_c = np.array([thresholds["clean_fold9"]["thresholds"][c] for c in SUPERCLASSES])
            keys = list(METRIC_NAMES)

            def stat(ix, p=p, y=y, thr_c=thr_c):
                m = per_class_metrics(y[ix], p[ix], far_thresholds=thr_c)
                return [m[k]["macro"] for k in keys]

            mat = bs.replicate_matrix(stat)
            entry["macro_ci95_clean_fold9_thresholds"] = {
                k: {"lo": float(np.nanpercentile(mat[:, i], 2.5)), "hi": float(np.nanpercentile(mat[:, i], 97.5))}
                for i, k in enumerate(keys)}
        out["conditions"][view] = entry
    return out


def recompute_from_run(run: Path, n_boot: int = N_BOOT, seed: int = 0, ci_conditions=None,
                       subset_conditions=("clean",)) -> tuple[dict, dict]:
    from src.utils.run_io import load_val_preds
    vp = load_val_preds(run)
    thr = build_thresholds(vp, n_boot=n_boot, seed=seed)
    return thr, build_val_metrics(vp, thr, n_boot=n_boot, seed=seed, ci_conditions=ci_conditions,
                                  subset_conditions=subset_conditions)

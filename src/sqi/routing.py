"""SNR-routed operating thresholds (Phase 9B.1).

Per-class 95%-sensitivity thresholds tau_c(s) are fitted at each discrete SNR level s in LEVELS (30 dB = the clean
sentinel) and selected per ECG from an SNR value (the blind estimate at run time, or the true SNR as an upper bound):
  - "interp":  piecewise-linear interpolation of tau_c over LEVELS, SNR clamped to [-6, 30];
  - "nearest": the threshold of the nearest level.
A record is called positive for class c iff p_c >= tau_c (same rule as src/evaluation/thresholding.py).
"""
from __future__ import annotations

import numpy as np

from src.data.ptbxl import SUPERCLASSES
from src.evaluation.thresholding import TARGET_SENS, threshold_at_sensitivity

LEVELS = (-6.0, 0.0, 6.0, 12.0, 18.0, 24.0, 30.0)
CLEAN_SENTINEL_DB = 30.0
PATHOLOGIES = ("MI", "STTC", "CD", "HYP")
ROUTES = ("interp", "nearest")


def level_condition(level: float) -> str:
    """Stored-prediction condition name for an SNR level (30 dB = clean)."""
    return "clean" if float(level) == CLEAN_SENTINEL_DB else f"mixed_{int(level):+d}dB"


def fit_level_thresholds(y: np.ndarray, probs_by_level: dict, target: float = TARGET_SENS) -> np.ndarray:
    """(len(LEVELS), 5) thresholds; row k is locked on the records at level LEVELS[k]."""
    out = np.empty((len(LEVELS), len(SUPERCLASSES)))
    for k, s in enumerate(LEVELS):
        p = probs_by_level[s]
        for j in range(len(SUPERCLASSES)):
            out[k, j] = threshold_at_sensitivity(y[:, j], p[:, j], target)
    return out


def route_thresholds(tgrid: np.ndarray, snr: np.ndarray, mode: str = "interp") -> np.ndarray:
    """Per-ECG thresholds (n, 5) from per-level thresholds tgrid (len(LEVELS), 5) and an SNR per ECG (dB)."""
    snr = np.clip(np.asarray(snr, dtype=np.float64), LEVELS[0], LEVELS[-1])
    lv = np.asarray(LEVELS)
    if mode == "interp":
        return np.stack([np.interp(snr, lv, tgrid[:, j]) for j in range(tgrid.shape[1])], axis=1)
    if mode == "nearest":
        k = np.abs(snr[:, None] - lv[None, :]).argmin(axis=1)
        return tgrid[k]
    raise ValueError(mode)


def rates(y: np.ndarray, p: np.ndarray, thr: np.ndarray) -> dict:
    """Macro FAR over MI/STTC/CD/HYP and per-class sensitivity; thr is (5,) or per-ECG (n, 5)."""
    y = np.asarray(y).astype(bool)
    thr = np.broadcast_to(np.asarray(thr, dtype=np.float64), p.shape)
    pred = np.asarray(p, dtype=np.float64) >= thr
    out = {}
    fpr = {}
    for j, c in enumerate(SUPERCLASSES):
        pos, neg = y[:, j], ~y[:, j]
        out[f"sens_{c}"] = float(pred[pos, j].mean()) if pos.any() else float("nan")
        fpr[c] = float(pred[neg, j].mean()) if neg.any() else float("nan")
    out["far"] = float(np.mean([fpr[c] for c in PATHOLOGIES]))
    out["sens_path_macro"] = float(np.mean([out[f"sens_{c}"] for c in PATHOLOGIES]))
    out.update({f"fpr_{c}": fpr[c] for c in SUPERCLASSES})
    return out


def patient_folds(patient_ids: np.ndarray, k: int = 5, seed: int = 42) -> np.ndarray:
    """Fold index (0..k-1) per record; every patient's records fall in one fold (patient-disjoint)."""
    pid = np.asarray(patient_ids)
    uniq = np.unique(pid)
    perm = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = {uniq[i]: r % k for r, i in enumerate(perm)}
    return np.array([fold_of[p] for p in pid], dtype=np.int64)

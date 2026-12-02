"""Fold-9 threshold locking at a target sensitivity, with patient-level bootstrap stability.

Rule: positive iff p >= tau. For class c with P positives on the calibration set, let
k = ceil(target * P) and tau = k-th largest positive score. tau is the LARGEST threshold with
sensitivity >= target (so FPR is minimal among thresholds meeting the target). Ties are resolved
deterministically because the rule depends only on the sorted score values.
"""
from __future__ import annotations

import math

import numpy as np

from src.data.ptbxl import SUPERCLASSES

from .bootstrap import N_BOOT, PatientBootstrap

TARGET_SENS = 0.95
# clean_fold9: locked on clean Fold 9 | mixed_snr_fold9: locked on mixed-SNR Fold 9 |
# clean_fold9_bp: locked on 0.5-40 Hz band-passed clean Fold 9 (fair operating point for filtered input)
POLICIES = ("clean_fold9", "mixed_snr_fold9", "clean_fold9_bp")


def threshold_at_sensitivity(y: np.ndarray, p: np.ndarray, target: float = TARGET_SENS) -> float:
    pos = np.sort(np.asarray(p, dtype=np.float64)[np.asarray(y).astype(bool)])[::-1]
    if len(pos) == 0:
        return float("nan")
    k = max(1, math.ceil(target * len(pos) - 1e-12))
    return float(pos[k - 1])


def lock_thresholds(y: np.ndarray, p: np.ndarray, target: float = TARGET_SENS, classes=SUPERCLASSES) -> dict:
    return {c: threshold_at_sensitivity(y[:, j], p[:, j], target) for j, c in enumerate(classes)}


def threshold_bootstrap(y: np.ndarray, p: np.ndarray, patient_ids: np.ndarray, target: float = TARGET_SENS,
                        n_boot: int = N_BOOT, seed: int = 0, classes=SUPERCLASSES) -> dict:
    """Per-class distribution of the locked threshold under patient-level resampling of Fold 9."""
    bs = PatientBootstrap(patient_ids, n_boot, seed)
    mat = bs.replicate_matrix(lambda ix: [threshold_at_sensitivity(y[ix, j], p[ix, j], target)
                                          for j in range(len(classes))])
    out = {}
    for j, c in enumerate(classes):
        v = mat[:, j][np.isfinite(mat[:, j])]
        out[c] = {
            "point": threshold_at_sensitivity(y[:, j], p[:, j], target),
            "boot_median": float(np.median(v)), "ci_lo": float(np.percentile(v, 2.5)),
            "ci_hi": float(np.percentile(v, 97.5)), "ci_width": float(np.percentile(v, 97.5) - np.percentile(v, 2.5)),
            "boot_sd": float(v.std(ddof=1)), "n_positive": int(np.asarray(y[:, j]).sum()),
            "n_boot": int(len(v)),
        }
    return out

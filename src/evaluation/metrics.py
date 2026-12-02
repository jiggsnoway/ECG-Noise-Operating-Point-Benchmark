"""Per-class and macro metrics for multi-label ECG classification (TRIPOD+AI-style reporting).

All functions take y (N, C) in {0,1} and p (N, C) probabilities unless stated otherwise.
Classes with only one label value present return NaN for rank metrics instead of raising.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.ptbxl import SUPERCLASSES

P_CLIP = 1e-6          # probabilities are clipped to [P_CLIP, 1 - P_CLIP] before the logit transform
ECE_BINS = 15


# ----------------------------------------------------------------------------- basic helpers
def _has_both(y: np.ndarray) -> bool:
    return 0 < y.sum() < len(y)


def safe_logit(p: np.ndarray, eps: float = P_CLIP) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


# ----------------------------------------------------------------------------- rank metrics
def auroc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if _has_both(y) else float("nan")


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p)) if y.sum() > 0 else float("nan")


# ----------------------------------------------------------------------------- threshold metrics
def confusion(y: np.ndarray, p: np.ndarray, thr: float) -> tuple[int, int, int, int]:
    pred = p >= thr
    y = y.astype(bool)
    tp = int(np.sum(pred & y)); fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y)); tn = int(np.sum(~pred & ~y))
    return tp, fp, fn, tn


def f1_at(y: np.ndarray, p: np.ndarray, thr: float) -> float:
    tp, fp, fn, _ = confusion(y, p, thr)
    d = 2 * tp + fp + fn
    return float(2 * tp / d) if d > 0 else float("nan")


def fpr_sens_at(y: np.ndarray, p: np.ndarray, thr: float) -> tuple[float, float]:
    """(FPR = FP/(FP+TN), sensitivity = TP/(TP+FN)) at threshold thr (positive iff p >= thr)."""
    tp, fp, fn, tn = confusion(y, p, thr)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    return float(fpr), float(sens)


# ----------------------------------------------------------------------------- calibration
def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - y) ** 2))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """Binary expected calibration error with equal-width bins on [0, 1] (last bin closed)."""
    p = np.asarray(p, dtype=np.float64)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(y[m].mean() - p[m].mean())
    return float(total / len(p))


def _irls(X: np.ndarray, y: np.ndarray, offset: np.ndarray, max_iter: int = 100, tol: float = 1e-10):
    """Unpenalised logistic regression by Newton/IRLS. Returns (beta, converged)."""
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = np.clip(X @ beta + offset, -35, 35)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = mu * (1 - mu)
        H = X.T @ (X * w[:, None]) + 1e-12 * np.eye(X.shape[1])
        g = X.T @ (y - mu)
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            return beta, True
    return beta, False


def calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """Slope b of logit P(y=1) = a + b * logit(p). Perfect calibration: b = 1."""
    if not _has_both(y):
        return float("nan")
    z = safe_logit(p)
    beta, ok = _irls(np.column_stack([np.ones_like(z), z]), y.astype(np.float64), np.zeros_like(z))
    return float(beta[1]) if ok else float("nan")


def calibration_intercept(y: np.ndarray, p: np.ndarray) -> float:
    """Calibration-in-the-large: a in logit P(y=1) = a + 1 * logit(p) (offset). Perfect: a = 0."""
    if not _has_both(y):
        return float("nan")
    z = safe_logit(p)
    beta, ok = _irls(np.ones((len(z), 1)), y.astype(np.float64), z)
    return float(beta[0]) if ok else float("nan")


# ----------------------------------------------------------------------------- bundle
METRIC_NAMES = ("auroc", "auprc", "f1", "brier", "ece", "cal_slope", "cal_intercept",
                "far95", "sens_at_thr")


def per_class_metrics(y: np.ndarray, p: np.ndarray, far_thresholds: np.ndarray | None = None,
                      f1_threshold: float = 0.5, classes=SUPERCLASSES) -> dict:
    """Dict {metric: {class: value, 'macro': value}}.

    far95 / sens_at_thr use the given locked thresholds (one per class, e.g. from Fold 9).
    The FAR macro is over the four pathological classes (MI, STTC, CD, HYP); NORM is reported
    but excluded from that macro (docs/experimental_protocol.md section 7.2). All other macros are
    over all five classes.
    """
    out: dict[str, dict[str, float]] = {m: {} for m in METRIC_NAMES}
    for j, c in enumerate(classes):
        yj, pj = y[:, j].astype(int), p[:, j]
        out["auroc"][c] = auroc(yj, pj)
        out["auprc"][c] = auprc(yj, pj)
        out["f1"][c] = f1_at(yj, pj, f1_threshold)
        out["brier"][c] = brier(yj, pj)
        out["ece"][c] = ece(yj, pj)
        out["cal_slope"][c] = calibration_slope(yj, pj)
        out["cal_intercept"][c] = calibration_intercept(yj, pj)
        if far_thresholds is not None:
            fpr, sens = fpr_sens_at(yj, pj, float(far_thresholds[j]))
        else:
            fpr, sens = float("nan"), float("nan")
        out["far95"][c] = fpr
        out["sens_at_thr"][c] = sens
    path = [c for c in classes if c != "NORM"]
    for m in METRIC_NAMES:
        keys = path if m in ("far95", "sens_at_thr") else list(classes)
        vals = [out[m][k] for k in keys]
        out[m]["macro"] = float(np.nanmean(vals)) if not all(np.isnan(vals)) else float("nan")
    return out

"""Phase 6 statistics engine (D-60): weighted metrics, patient-level bootstrap weights, joint Fold-9/Fold-10
threshold bootstrap, seed-averaged paired contrasts, Holm-Bonferroni.

Bootstrap representation: a replicate is a vector of non-negative integer record weights (times the record's
patient was drawn). All records of one patient always share one weight, so a patient is never split. Weighted
metrics with all-ones weights equal the unweighted metrics in `src.evaluation.metrics` / `thresholding`
(tested), so point estimates and bootstrap replicates use the same definitions.

Contrast semantics (single-model deployment, no ensembling): an arm = one architecture/regime/loss with 3 seed
runs. Point estimate per arm = mean (± SD) of the per-seed metric at the FROZEN Fold-9 thresholds. Inside a
bootstrap replicate the per-seed metric is computed on the same resampled patients for every run, averaged over
seeds, and differenced between arms (paired). Threshold-dependent metrics re-lock each run's threshold on the
replicate's resampled Fold-9 patients (joint Fold-9 + Fold-10 resampling).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.data.ptbxl import SUPERCLASSES

from .metrics import ECE_BINS, P_CLIP
from .thresholding import TARGET_SENS

PATH_IDX = [j for j, c in enumerate(SUPERCLASSES) if c != "NORM"]   # FAR / sensitivity macro classes
N_BOOT_PHASE6 = 2000
BOOT_SEED_PHASE6 = 20260601          # fixed (D-60); Fold-10 stream uses seed + 1


# ============================================================================ bootstrap weights
def patient_weights(patient_ids: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, N) int32 record weights from patient-level resampling with replacement."""
    codes, uniq = pd.factorize(np.asarray(patient_ids))
    n_pat = len(uniq)
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(codes)), dtype=np.int32)
    for b in range(n_boot):
        reps = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)
        out[b] = reps[codes]
    return out


# ============================================================================ weighted metrics
def w_auroc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """Weighted AUROC (ties count 1/2); equals sklearn roc_auc_score(y, p, sample_weight=w)."""
    y = np.asarray(y).astype(bool)
    w = np.asarray(w, dtype=np.float64)
    wp, wn = w[y].sum(), w[~y].sum()
    if wp <= 0 or wn <= 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ps, ys, ws = np.asarray(p)[order], y[order], w[order]
    new = np.r_[True, ps[1:] != ps[:-1]]
    gid = np.cumsum(new) - 1
    g_pos = np.bincount(gid, weights=ws * ys)
    g_neg = np.bincount(gid, weights=ws * ~ys)
    neg_below = np.cumsum(g_neg) - g_neg
    return float(np.sum(g_pos * (neg_below + 0.5 * g_neg)) / (wp * wn))


def w_auprc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """Weighted average precision (step-wise, sklearn definition with tied scores grouped)."""
    y = np.asarray(y).astype(bool)
    w = np.asarray(w, dtype=np.float64)
    wp = w[y].sum()
    if wp <= 0:
        return float("nan")
    order = np.argsort(-np.asarray(p), kind="mergesort")
    ps, ys, ws = np.asarray(p)[order], y[order], w[order]
    last = np.r_[ps[1:] != ps[:-1], True]           # end of each tie group (descending)
    tp = np.cumsum(ws * ys)[last]
    fp = np.cumsum(ws * ~ys)[last]
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = tp / wp
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def w_ece(y: np.ndarray, p: np.ndarray, w: np.ndarray, n_bins: int = ECE_BINS) -> float:
    p = np.asarray(p, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    tot = w.sum()
    if tot <= 0:
        return float("nan")
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    sw = np.bincount(idx, weights=w, minlength=n_bins)
    sy = np.bincount(idx, weights=w * y, minlength=n_bins)
    sp = np.bincount(idx, weights=w * p, minlength=n_bins)
    m = sw > 0
    return float(np.sum(np.abs(sy[m] - sp[m])) / tot)


def _w_irls(X, y, w, offset, max_iter=100, tol=1e-10):
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = np.clip(X @ beta + offset, -35, 35)
        mu = 1.0 / (1.0 + np.exp(-eta))
        v = w * mu * (1 - mu)
        H = X.T @ (X * v[:, None]) + 1e-12 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (w * (y - mu)))
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            return beta, True
    return beta, False


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), P_CLIP, 1 - P_CLIP)
    return np.log(p) - np.log1p(-p)


def w_cal_slope(y, p, w) -> float:
    y = np.asarray(y, dtype=np.float64); w = np.asarray(w, dtype=np.float64)
    if w[y > 0].sum() <= 0 or w[y == 0].sum() <= 0:
        return float("nan")
    z = _logit(p)
    beta, ok = _w_irls(np.column_stack([np.ones_like(z), z]), y, w, np.zeros_like(z))
    return float(beta[1]) if ok else float("nan")


def w_cal_intercept(y, p, w) -> float:
    """Calibration-in-the-large alpha: logit P(y=1) = alpha + 1 * logit(p). alpha < 0 = over-prediction."""
    y = np.asarray(y, dtype=np.float64); w = np.asarray(w, dtype=np.float64)
    if w[y > 0].sum() <= 0 or w[y == 0].sum() <= 0:
        return float("nan")
    z = _logit(p)
    beta, ok = _w_irls(np.ones((len(z), 1)), y, w, z)
    return float(beta[0]) if ok else float("nan")


def w_mean_prob(y, p, w) -> float:
    w = np.asarray(w, dtype=np.float64)
    return float(np.sum(w * p) / w.sum()) if w.sum() > 0 else float("nan")


def w_threshold_at_sensitivity(y, p, w, target: float = TARGET_SENS) -> float:
    """Weighted version of thresholding.threshold_at_sensitivity: largest tau whose weighted sensitivity
    >= target (positive iff p >= tau). Weights = bootstrap multiplicities."""
    y = np.asarray(y).astype(bool)
    pp, ww = np.asarray(p, dtype=np.float64)[y], np.asarray(w, dtype=np.float64)[y]
    keep = ww > 0
    pp, ww = pp[keep], ww[keep]
    if len(pp) == 0:
        return float("nan")
    order = np.argsort(-pp, kind="mergesort")
    pp, ww = pp[order], ww[order]
    k = max(1, math.ceil(target * ww.sum() - 1e-12))
    return float(pp[np.searchsorted(np.cumsum(ww), k - 1e-9)])


def w_fpr_sens(y, p, w, thr: float) -> tuple[float, float]:
    y = np.asarray(y).astype(bool)
    w = np.asarray(w, dtype=np.float64)
    pred = np.asarray(p) >= thr
    wn, wp = w[~y].sum(), w[y].sum()
    fpr = float(np.sum(w[~y & pred]) / wn) if wn > 0 else float("nan")
    sens = float(np.sum(w[y & pred]) / wp) if wp > 0 else float("nan")
    return fpr, sens


FREE_METRICS = {"auroc": w_auroc, "auprc": w_auprc, "ece": w_ece, "cal_slope": w_cal_slope,
                "cal_intercept": w_cal_intercept, "mean_prob": w_mean_prob}
THRESH_METRICS = ("far95", "sens_at_thr")


def macro_free(metric: str, y, p, w) -> float:
    f = FREE_METRICS[metric]
    return float(np.nanmean([f(y[:, j], p[:, j], w) for j in range(y.shape[1])]))


def macro_thresh(metric: str, y10, p10, w10, thr: np.ndarray) -> float:
    k = 0 if metric == "far95" else 1
    return float(np.nanmean([w_fpr_sens(y10[:, j], p10[:, j], w10, thr[j])[k] for j in PATH_IDX]))


def relock(y9, p9, w9) -> np.ndarray:
    return np.array([w_threshold_at_sensitivity(y9[:, j], p9[:, j], w9) for j in range(y9.shape[1])])


# ============================================================================ run-level data bundle
class RunData:
    """Arrays one run contributes to a contrast. val: Fold-9 (targets, probs by condition);
    test: Fold-10 (targets, probs by condition, subset masks); frozen: {policy: thresholds array}."""

    def __init__(self, rid: str, val: dict, test: dict, frozen: dict):
        self.rid, self.val, self.test, self.frozen = rid, val, test, frozen


POLICY_SOURCE = {"clean_fold9": "clean", "mixed_snr_fold9": "mixed_snr", "clean_fold9_bp": "clean_bp"}


def split_view(view: str) -> tuple[str, str | None]:
    cond, _, sub = view.partition("@")
    return cond, (sub or None)


def _test_arrays(run: RunData, view: str):
    cond, sub = split_view(view)
    y, p = run.test["targets"], run.test["preds"][cond]["probs"]
    mask = np.ones(len(y), bool)
    if sub:
        neg = sub.startswith("not_")
        mask = np.asarray(run.test["subsets"][sub[4:] if neg else sub], bool)
        mask = ~mask if neg else mask
    return y, p, mask


def _views(endpoint: dict) -> list[str]:
    """'a|b|c' = mean of the metric over several views (e.g. the 6-level SNR grid, protocol H1 wording)."""
    return endpoint["view"].split("|")


def point_metric(run: RunData, endpoint: dict) -> float:
    """Per-run point estimate at the FROZEN Fold-9 thresholds (no resampling)."""
    vs = _views(endpoint)
    if len(vs) > 1:
        return float(np.mean([point_metric(run, {**endpoint, "view": v}) for v in vs]))
    y, p, mask = _test_arrays(run, endpoint["view"])
    w = mask.astype(np.float64)
    m = endpoint["metric"]
    if m in THRESH_METRICS:
        return macro_thresh(m, y, p, w, run.frozen[endpoint["policy"]])
    return macro_free(m, y, p, w)


def replicate_metric(run: RunData, endpoint: dict, w9: np.ndarray | None, w10: np.ndarray) -> float:
    m = endpoint["metric"]
    thr = None
    if m in THRESH_METRICS:      # one re-locked threshold per replicate, shared by all views of the endpoint
        src = POLICY_SOURCE[endpoint["policy"]]
        thr = relock(run.val["targets"], run.val["preds"][src]["probs"], w9)
    vals = []
    for v in _views(endpoint):
        y, p, mask = _test_arrays(run, v)
        w = w10 * mask
        vals.append(macro_thresh(m, y, p, w, thr) if thr is not None else macro_free(m, y, p, w))
    return float(np.mean(vals))


# ============================================================================ contrasts
def contrast(arm_a: list[RunData], arm_b: list[RunData], endpoint: dict, W9: np.ndarray, W10: np.ndarray,
             test: str = "two_sided", margin: float = 0.0, alpha: float = 0.05) -> dict:
    """Seed-averaged paired contrast A - B. W9/W10: (B, N9) / (B, N10) bootstrap weights, shared by all runs.
    test: 'two_sided' (H0: delta = 0) or 'noninferiority' (H0: delta <= -margin, one-sided)."""
    pa = np.array([point_metric(r, endpoint) for r in arm_a])
    pb = np.array([point_metric(r, endpoint) for r in arm_b])
    thr_dep = endpoint["metric"] in THRESH_METRICS
    reps = np.empty(len(W10))
    for b in range(len(W10)):
        w9 = W9[b] if thr_dep else None
        ma = np.mean([replicate_metric(r, endpoint, w9, W10[b]) for r in arm_a])
        mb = np.mean([replicate_metric(r, endpoint, w9, W10[b]) for r in arm_b])
        reps[b] = ma - mb
    ok = reps[np.isfinite(reps)]
    nb = len(ok)
    delta = float(pa.mean() - pb.mean())
    if test == "noninferiority":
        p = (np.sum(ok <= -margin) + 1) / (nb + 1)
        lo = float(np.percentile(ok, 100 * alpha))                 # one-sided (1 - alpha) lower bound
        hi = float("inf")
    else:
        p = min(1.0, 2 * min((np.sum(ok <= 0) + 1) / (nb + 1), (np.sum(ok >= 0) + 1) / (nb + 1)))
        lo, hi = (float(np.percentile(ok, 100 * alpha / 2)), float(np.percentile(ok, 100 * (1 - alpha / 2))))
    return {"a_mean": float(pa.mean()), "a_sd": float(pa.std(ddof=1)) if len(pa) > 1 else float("nan"),
            "b_mean": float(pb.mean()), "b_sd": float(pb.std(ddof=1)) if len(pb) > 1 else float("nan"),
            "a_seeds": pa.tolist(), "b_seeds": pb.tolist(), "delta": delta,
            "ci_lo": lo, "ci_hi": hi, "p_raw": float(p), "n_boot_valid": int(nb), "boot_sd": float(ok.std(ddof=1)),
            "test": test, "margin": margin}


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj

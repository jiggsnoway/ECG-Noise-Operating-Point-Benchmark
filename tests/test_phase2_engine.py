"""Phase 2 engine tests: metrics, thresholds, patient bootstrap, Fold-10 seal, band-pass filter,
run-IO round trip, loss."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluation import metrics as M
from src.evaluation.bootstrap import PatientBootstrap
from src.evaluation.report import build_thresholds, build_val_metrics, recompute_from_run
from src.evaluation.thresholding import lock_thresholds, threshold_at_sensitivity, threshold_bootstrap
from src.preprocessing.filters import bandpass
from src.utils import run_io

RNG = np.random.default_rng(0)


# ============================================================ 1. metric exactness
def test_auroc_auprc_known_values():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.4, 0.35, 0.8])
    assert M.auroc(y, p) == pytest.approx(0.75)
    assert M.auprc(y, p) == pytest.approx((1.0 + 2 / 3) / 2)  # AP = mean precision at each positive


def test_auroc_auprc_match_sklearn_random():
    y = RNG.integers(0, 2, 500); p = RNG.random(500)
    assert M.auroc(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    assert M.auprc(y, p) == pytest.approx(average_precision_score(y, p), abs=1e-12)


def test_single_class_returns_nan():
    y = np.zeros(10, int); p = RNG.random(10)
    assert math.isnan(M.auroc(y, p)) and math.isnan(M.auprc(y, p))
    assert math.isnan(M.calibration_slope(y, p)) and math.isnan(M.calibration_intercept(y, p))


def test_brier_exact():
    y = np.array([0, 1, 1, 0]); p = np.array([0.2, 0.7, 1.0, 0.0])
    assert M.brier(y, p) == pytest.approx((0.04 + 0.09 + 0 + 0) / 4)


def test_ece_exact_cases():
    # perfectly calibrated constant forecast
    y = np.array([1] * 7 + [0] * 3); p = np.full(10, 0.7)
    assert M.ece(y, p) == pytest.approx(0.0, abs=1e-12)
    # p = 1.0 must land in the last (closed) bin; half positives -> ECE 0.5
    y2 = np.array([1, 0, 1, 0]); p2 = np.ones(4)
    assert M.ece(y2, p2) == pytest.approx(0.5)
    # two bins, hand-computed: bin [0,1/15): p=0.05 (y=0,0) -> |0-0.05|; bin [14/15,1]: p=0.95 (y=1,0) -> |0.5-0.95|
    y3 = np.array([0, 0, 1, 0]); p3 = np.array([0.05, 0.05, 0.95, 0.95])
    assert M.ece(y3, p3) == pytest.approx(0.5 * 0.05 + 0.5 * 0.45)


@pytest.mark.parametrize("a,b", [(0.0, 1.0), (0.5, 1.0), (-0.7, 1.0), (0.0, 0.6), (0.3, 1.8)])
def test_calibration_slope_intercept_recovery(a, b):
    rng = np.random.default_rng(1)
    z = rng.normal(0, 1.5, 60000)
    y = (rng.random(z.size) < expit(a + b * z)).astype(int)
    p = expit(z)
    assert M.calibration_slope(y, p) == pytest.approx(b, abs=0.05)
    if b == 1.0:
        assert M.calibration_intercept(y, p) == pytest.approx(a, abs=0.05)


def test_calibration_extreme_probabilities_are_finite():
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1]); p = np.array([0.0, 1.0, 1.0, 0.0, 0.999999999, 1e-12, 0.3, 0.6])
    s, c = M.calibration_slope(y, p), M.calibration_intercept(y, p)
    assert np.isfinite(s) or math.isnan(s)  # separated data may not converge -> NaN, never inf / exception
    assert np.isfinite(c)
    assert np.all(np.isfinite(M.safe_logit(p)))


def test_threshold_rule_and_far():
    pos = np.arange(1, 21) / 20.0                    # 20 positives: 0.05 .. 1.00
    neg = np.array([0.02, 0.08, 0.09, 0.2, 0.5, 0.95])
    y = np.r_[np.ones(20), np.zeros(6)].astype(int); p = np.r_[pos, neg]
    thr = threshold_at_sensitivity(y, p, 0.95)        # k = ceil(19) = 19 -> 19th largest positive = 0.10
    assert thr == pytest.approx(0.10)
    fpr, sens = M.fpr_sens_at(y, p, thr)
    assert sens == pytest.approx(19 / 20)
    assert fpr == pytest.approx(3 / 6)                # negatives >= 0.10: 0.2, 0.5, 0.95


def test_threshold_rule_far_counts():
    pos = np.arange(1, 21) / 20.0
    neg = np.array([0.02, 0.08, 0.09, 0.2, 0.5, 0.95])
    y = np.r_[np.ones(20), np.zeros(6)].astype(int); p = np.r_[pos, neg]
    fpr, _ = M.fpr_sens_at(y, p, 0.10)
    assert fpr == pytest.approx(3 / 6)


def test_threshold_is_largest_meeting_target_and_deterministic_with_ties():
    rng = np.random.default_rng(3)
    for _ in range(200):
        n = rng.integers(5, 60)
        y = rng.integers(0, 2, n); y[0] = 1
        p = np.round(rng.random(n), 1)                # heavy ties
        t = threshold_at_sensitivity(y, p, 0.95)
        _, sens = M.fpr_sens_at(y, p, t)
        assert sens >= 0.95 - 1e-12
        higher = np.unique(p[p > t])
        for h in higher:                               # any larger threshold misses the target
            assert M.fpr_sens_at(y, p, h)[1] < 0.95
        assert threshold_at_sensitivity(y, p[::-1][::-1], 0.95) == t


def test_per_class_metrics_far_macro_excludes_norm():
    y = RNG.integers(0, 2, (300, 5)); p = RNG.random((300, 5))
    thr = np.array([0.5] * 5)
    m = M.per_class_metrics(y, p, far_thresholds=thr)
    assert m["far95"]["macro"] == pytest.approx(np.mean([m["far95"][c] for c in ["MI", "STTC", "CD", "HYP"]]))
    assert m["auroc"]["macro"] == pytest.approx(np.mean([m["auroc"][c] for c in ["NORM", "MI", "STTC", "CD", "HYP"]]))


# ============================================================ 2. patient-level bootstrap
def test_bootstrap_never_splits_patients():
    pids = np.repeat(np.arange(40), RNG.integers(1, 5, 40))   # multi-record patients
    RNG.shuffle(pids)
    bs = PatientBootstrap(pids, n_boot=200, seed=1)
    for ix in bs.indices():
        drawn = np.bincount(ix, minlength=len(pids))           # times each record appears
        for p in np.unique(pids):
            recs = np.where(pids == p)[0]
            assert len(set(drawn[recs])) == 1, "records of one patient drawn unequally"
        assert len(np.unique(pids[ix])) <= 40


def test_bootstrap_on_real_fold9_patients():
    from src.data.ptbxl import load_metadata
    meta = load_metadata()
    f9 = meta[meta["strat_fold"] == 9]
    pids = f9["patient_id"].values
    assert len(pids) > len(np.unique(pids))                   # fold 9 has multi-record patients
    bs = PatientBootstrap(pids, n_boot=20, seed=0)
    multi = [p for p, c in zip(*np.unique(pids, return_counts=True)) if c > 1]
    for ix in bs.indices():
        drawn = np.bincount(ix, minlength=len(pids))
        for p in multi:
            assert len(set(drawn[pids == p])) == 1


def test_bootstrap_deterministic():
    pids = np.arange(50)
    a = [ix.copy() for ix in PatientBootstrap(pids, 5, seed=7).indices()]
    b = [ix.copy() for ix in PatientBootstrap(pids, 5, seed=7).indices()]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


# ============================================================ 3. Fold 10 seal
def test_seal_guard_blocks_test_split():
    from src.data.dataset import PTBXLNoiseDataset
    from src.data.ptbxl import load_metadata, load_scp_statements, superclass_labels
    from src.data.seal import SealedTestError
    meta = load_metadata(); y = superclass_labels(meta, load_scp_statements())
    with pytest.raises(SealedTestError):
        PTBXLNoiseDataset(np.zeros((1, 12, 1000)), meta.index.values, meta, y, "test")
    with pytest.raises(SealedTestError):
        PTBXLNoiseDataset(np.zeros((1, 12, 1000)), meta.index.values, meta, y, "test", allow_sealed_test=False)


def test_seal_guard_cli_refuses_without_flag():
    from experiments.train import main
    from src.data.seal import SealedTestError
    with pytest.raises(SealedTestError):
        main(["--config", "configs/base_noise_aware.yaml", "--eval-split", "test"])


def test_seal_guard_allows_and_audits_with_flag(tmp_path, monkeypatch):
    import src.data.seal as seal
    monkeypatch.setattr(seal, "AUDIT_LOG", tmp_path / "audit.log")
    seal.require_test_access(True, context="unit-test")
    assert "unit-test" in (tmp_path / "audit.log").read_text()
    with pytest.raises(seal.SealedTestError):
        seal.require_test_access(1, context="truthy-but-not-True")


# ============================================================ 4. band-pass filter
FS = 100.0
T = np.arange(3000) / FS


def _amp(x):
    return np.sqrt(2) * np.std(x[500:-500])


def test_bandpass_preserves_10hz_and_zero_phase():
    s = np.sin(2 * np.pi * 10 * T)
    y = bandpass(s[None])[0]
    assert _amp(y) == pytest.approx(1.0, abs=0.01)
    # zero phase: residual vs input is tiny in the steady-state region, and lag of the xcorr peak is 0
    assert np.max(np.abs(y[500:-500] - s[500:-500])) < 0.02
    xc = np.correlate(y[500:-500], s[500:-500], mode="full")
    assert np.argmax(xc) - (len(s[500:-500]) - 1) == 0


def test_bandpass_zero_phase_on_pulse():
    x = np.zeros(1000); x[500] = 1.0
    y = bandpass(x[None])[0]
    assert np.argmax(y) == 500
    assert np.allclose(y[500 - 50:500], y[500 + 1:500 + 51][::-1], atol=1e-6)  # symmetric impulse response


@pytest.mark.parametrize("f,max_amp", [(0.1, 0.05), (48.0, 0.10)])
def test_bandpass_attenuates_drift_and_hf(f, max_amp):
    s = np.sin(2 * np.pi * f * T)
    assert _amp(bandpass(s[None])[0]) < max_amp


def test_bandpass_no_nans_multilead_and_input_untouched():
    x = RNG.normal(size=(12, 1000)).astype(np.float32)
    x0 = x.copy()
    y = bandpass(x)
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
    assert np.array_equal(x, x0)
    # per-lead independence: filtering lead 3 alone equals lead 3 of the batch result
    assert np.allclose(bandpass(x[3:4])[0], y[3], atol=1e-6)


# ============================================================ 5. run-IO round trip
def _synthetic_vp(n=400, seed=0):
    rng = np.random.default_rng(seed)
    pids = np.repeat(np.arange(n // 2), 2)
    y = rng.integers(0, 2, (n, 5)).astype(np.float32)
    preds = {}
    for cond, noise in (("clean", 0.8), ("mixed_snr", 1.6), ("mixed_+0dB", 2.0)):
        logits = (y * 2 - 1) * 1.5 + rng.normal(0, noise, y.shape)
        preds[cond] = {"logits": logits.astype(np.float32), "probs": expit(logits).astype(np.float32)}
    return np.arange(n) + 1000, pids, y, preds


def _leaves(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, f"{prefix}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, o


def _assert_json_close(a, b, tol=1e-6):
    la, lb = dict(_leaves(a)), dict(_leaves(b))
    assert la.keys() == lb.keys()
    for k in la:
        va, vb = la[k], lb[k]
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
            assert abs(va - vb) <= tol, k
        else:
            assert va == vb, k


def test_run_io_round_trip(tmp_path):
    rid, pid, y, preds = _synthetic_vp()
    run_io.save_val_preds(tmp_path, rid, pid, y, preds)
    vp = run_io.load_val_preds(tmp_path)
    thr = build_thresholds(vp, n_boot=100, seed=0)
    vm = build_val_metrics(vp, thr, n_boot=100, seed=0)
    run_io.write_json(tmp_path / "thresholds_fold9.json", thr)
    run_io.write_json(tmp_path / "val_metrics.json", vm)
    thr2, vm2 = recompute_from_run(tmp_path, n_boot=100, seed=0)
    _assert_json_close(run_io.read_json(tmp_path / "val_metrics.json"), json.loads(json.dumps(run_io._jsonable(vm2))))
    _assert_json_close(run_io.read_json(tmp_path / "thresholds_fold9.json"), json.loads(json.dumps(run_io._jsonable(thr2))))
    assert set(thr["clean_fold9"]["thresholds"]) == {"NORM", "MI", "STTC", "CD", "HYP"}
    assert "HYP" in thr["mixed_snr_fold9"]["bootstrap"]


def _current_engine_runs():
    import yaml
    out = []
    for r in sorted(list(Path(run_io.RUNS).glob("smoke_*")) + list(Path(run_io.RUNS).glob("final_*"))):
        if not all(run_io.check_run_complete(r).values()):
            continue
        cfg = yaml.safe_load((r / "config.yaml").read_text(encoding="utf-8"))
        if int(cfg.get("engine_version", 0)) >= 3:   # runs written by the current evaluation engine
            out.append((r, cfg))
    return out


def _latest(runs, prefix):
    """Most recently evaluated run with this prefix (by val_metrics.json mtime), not the alphabetically last."""
    sel = [(r, c) for r, c in runs if r.name.startswith(prefix)]
    return max(sel, key=lambda rc: (rc[0] / "val_metrics.json").stat().st_mtime) if sel else None


def test_latest_final_run_round_trip():
    """Recompute thresholds + metrics of the newest non-smoke final run (by evaluation time, not name) from its
    val_preds.npz; falls back to the newest smoke run only if no final run exists yet."""
    runs = _current_engine_runs()
    latest = _latest(runs, "final_") or _latest(runs, "smoke_")
    if latest is None:
        pytest.skip("no completed run from the current engine yet")
    print(f"round trip on {latest[0].name}")
    _round_trip(*latest)


def _round_trip(r, cfg):
    ev = cfg["eval"]
    thr2, vm2 = recompute_from_run(r, n_boot=ev["n_boot"], seed=ev["bootstrap_seed"],
                                   ci_conditions=tuple(ev["ci_conditions"]),
                                   subset_conditions=tuple(ev.get("subset_conditions", ["clean"])))
    _assert_json_close(run_io.read_json(r / "val_metrics.json"), json.loads(json.dumps(run_io._jsonable(vm2))))
    _assert_json_close(run_io.read_json(r / "thresholds_fold9.json"), json.loads(json.dumps(run_io._jsonable(thr2))))


# ============================================================ loss
def test_fa_loss_reduces_to_bce_and_is_finite():
    from src.training.losses import FalseAlarmAsymmetricLoss
    z = torch.randn(64, 5, requires_grad=True); y = (torch.rand(64, 5) > 0.7).float()
    l0 = FalseAlarmAsymmetricLoss(0.0, 0.0, 0.0)(z, y)
    assert torch.allclose(l0, torch.nn.functional.binary_cross_entropy_with_logits(z, y), atol=1e-5)
    l = FalseAlarmAsymmetricLoss(0.0, 2.0, 0.05)(z * 20, y)
    l.backward()
    assert torch.isfinite(l) and torch.isfinite(z.grad).all()


# ============================================================ Windows exit-crash regression (D-28)
def test_no_cudnn_rnn_dropout_in_any_model():
    """cuDNN RNN dropout state crashes the process at shutdown on Windows (0xC0000409)."""
    from src.models.registry import MODELS, build_model
    for name in MODELS:
        for mod in build_model(name).modules():
            if isinstance(mod, torch.nn.RNNBase):
                assert mod.dropout == 0.0, f"{name}: nn.{type(mod).__name__} uses cuDNN dropout"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_bilstm_process_exits_cleanly():
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-m", "experiments.probe_model_exit", "--model", "bilstm", "--steps", "5"],
                       cwd=root, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"exit code {r.returncode}: {r.stderr[-500:]}"

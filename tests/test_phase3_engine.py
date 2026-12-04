"""Phase 3A-1 engine tests: clean_fold9_bp policy, native-noisy subset views, --hpo-trial mode, resume safety."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from scipy.special import expit

from src.evaluation.report import build_thresholds, build_val_metrics
from src.utils import run_io


def _vp(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, (n, 5)).astype(np.float32)
    preds = {}
    for cond, noise, shift in (("clean", 0.8, 0.0), ("mixed_snr", 1.5, 0.3), ("clean_bp", 0.8, 0.6),
                               ("mixed_+0dB", 1.8, 0.3), ("mixed_+0dB_bp", 1.6, 0.9)):
        lg = (y * 2 - 1) * 1.5 + rng.normal(0, noise, y.shape) + shift
        preds[cond] = {"logits": lg.astype(np.float32), "probs": expit(lg).astype(np.float32)}
    mask = np.zeros(n, bool); mask[::4] = True
    return {"record_ids": np.arange(n), "patient_ids": np.repeat(np.arange(n // 2), 2), "targets": y,
            "preds": preds, "subsets": {"native_noisy": mask}}


def test_clean_fold9_bp_policy_locked_on_clean_bp_and_applied_to_bp_conditions_only():
    vp = _vp()
    thr = build_thresholds(vp, n_boot=50)
    assert set(("clean_fold9", "mixed_snr_fold9", "clean_fold9_bp")) <= set(thr)
    from src.evaluation.thresholding import lock_thresholds
    assert thr["clean_fold9_bp"]["thresholds"] == lock_thresholds(vp["targets"], vp["preds"]["clean_bp"]["probs"])
    assert thr["clean_fold9_bp"]["source_condition"] == "clean_bp"
    vm = build_val_metrics(vp, thr, n_boot=20, ci_conditions=())
    c = vm["conditions"]
    assert "clean_fold9_bp" in c["mixed_+0dB_bp"] and "clean_fold9" in c["mixed_+0dB_bp"]
    assert "clean_fold9_bp" not in c["mixed_+0dB"] and "clean_fold9_bp" not in c["clean"]
    # bp policy on the bp calibration set itself: sensitivity >= 0.95 by construction
    assert all(v >= 0.95 for k, v in c["clean_bp"]["clean_fold9_bp"]["sens_at_thr"].items() if k != "macro")
    # the shifted bp scores make clean_fold9 thresholds over-call (higher sensitivity / FAR) - raw drift view
    assert c["mixed_+0dB_bp"]["clean_fold9"]["sens_at_thr"]["macro"] >= c["mixed_+0dB_bp"]["clean_fold9_bp"]["sens_at_thr"]["macro"]


def test_bp_policy_absent_when_no_clean_bp_condition():
    vp = _vp()
    del vp["preds"]["clean_bp"]
    thr = build_thresholds(vp, n_boot=20)
    assert "clean_fold9_bp" not in thr
    vm = build_val_metrics(vp, thr, n_boot=20, ci_conditions=())
    assert "clean_fold9_bp" not in vm["conditions"]["mixed_+0dB_bp"]


def test_native_noisy_subset_views():
    vp = _vp()
    thr = build_thresholds(vp, n_boot=20)
    vm = build_val_metrics(vp, thr, n_boot=20, ci_conditions=(), subset_conditions=("clean", "mixed_snr"))
    c = vm["conditions"]
    n_sub = int(vp["subsets"]["native_noisy"].sum())
    assert c["clean@native_noisy"]["n_records"] == n_sub
    assert c["clean@not_native_noisy"]["n_records"] == len(vp["targets"]) - n_sub
    assert "mixed_snr@native_noisy" in c and vm["subset_sizes"]["native_noisy"] == n_sub
    # subset metrics use the SAME locked (full Fold 9) thresholds
    from src.evaluation.metrics import per_class_metrics
    m = vp["subsets"]["native_noisy"]
    t = np.array([thr["clean_fold9"]["thresholds"][k] for k in ["NORM", "MI", "STTC", "CD", "HYP"]])
    ref = per_class_metrics(vp["targets"][m], vp["preds"]["clean"]["probs"][m], far_thresholds=t)
    assert c["clean@native_noisy"]["clean_fold9"]["far95"]["macro"] == pytest.approx(ref["far95"]["macro"])


def test_subset_masks_round_trip(tmp_path):
    vp = _vp()
    run_io.save_val_preds(tmp_path, vp["record_ids"], vp["patient_ids"], vp["targets"], vp["preds"], vp["subsets"])
    back = run_io.load_val_preds(tmp_path)
    assert np.array_equal(back["subsets"]["native_noisy"], vp["subsets"]["native_noisy"])


def test_resume_helpers(tmp_path, monkeypatch):
    monkeypatch.setattr(run_io, "RUNS", tmp_path)
    d = tmp_path / "final_x"
    d.mkdir()
    (d / "config.yaml").write_text("a: 1")
    assert not run_io.is_run_verified(d)
    moved = run_io.quarantine_incomplete(d)
    assert moved.exists() and not d.exists() and moved.parent.name == "_incomplete"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_hpo_trial_mode_cli(tmp_path, monkeypatch):
    import experiments.train as T
    monkeypatch.setattr(run_io, "RUNS", tmp_path)
    rc = T.main(["--config", "configs/base_noise_aware.yaml", "--model", "resnet1d18", "--hpo-trial",
                 "--epochs", "40", "--max-train-batches", "2", "--workers", "0"])
    assert rc == 0
    runs = list(tmp_path.glob("hpo_resnet1d18_*"))
    assert len(runs) == 1
    r = runs[0]
    res = json.loads((r / "hpo_result.json").read_text())
    assert res["hpo_trial"] is True and 0.0 < res["best_val_macro_auroc"] <= 1.0 and res["wall_s"] > 0
    assert res["epochs_run"] <= 15                                   # 40 requested, capped at 15
    assert not (r / "val_preds.npz").exists() and not (r / "val_metrics.json").exists()
    assert not (r / "best.pt").exists()
    cfg = __import__("yaml").safe_load((r / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["deterministic"] is False and cfg["optim"]["epochs"] == 15 and cfg["hpo_trial"] is True
    assert torch.backends.cudnn.benchmark is True


# ============================================================ Phase 3B-2 (D-44, D-28 under HPO)
def test_tuned_configs_inherit_max_epochs_50_and_plateau():
    """hpo.save_tuned builds tuned configs from the base configs: finals get epochs 50 + ReduceLROnPlateau (D-44),
    while HPO trial mode still caps at 15 cosine epochs (test_hpo_trial_mode_cli)."""
    from experiments import hpo
    from src.training.trainer import HPO_MAX_EPOCHS
    for stage in ("noise_aware", "clean"):
        cfg = hpo.apply_params(hpo.load_yaml(hpo.BASE[stage]), "bilstm",
                               {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.2, "warmup_epochs": 1})
        assert cfg["optim"]["epochs"] == 50
        assert cfg["optim"]["scheduler"] == "reduce_on_plateau"
        assert cfg["early_stopping"]["patience"] == 9
    assert HPO_MAX_EPOCHS == 15


@pytest.mark.parametrize("p", [0.0, 0.137, 0.3])
def test_hpo_dropout_routed_to_explicit_dropout_only_bilstm(p):
    """The HPO-sampled dropout reaches BiLSTM's nn.Dropout and never cuDNN's inter-layer RNN dropout (D-28)."""
    from experiments import hpo
    from src.models.registry import build_model
    cfg = hpo.apply_params(hpo.load_yaml(hpo.BASE["noise_aware"]), "bilstm", {"dropout": p})
    m = build_model("bilstm", **cfg["models"]["bilstm"])
    rnns = [x for x in m.modules() if isinstance(x, torch.nn.RNNBase)]
    assert rnns and all(r.dropout == 0.0 and r.num_layers == 1 for r in rnns)
    drops = [x for x in m.modules() if isinstance(x, torch.nn.Dropout)]
    assert drops and all(abs(d.p - p) < 1e-12 for d in drops)

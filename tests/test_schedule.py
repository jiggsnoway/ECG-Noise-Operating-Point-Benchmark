"""Phase 3A-1b: ReduceLROnPlateau final-run schedule, warmup, early stopping, HPO cosine override."""
from __future__ import annotations

import json

import pytest
import torch

from src.training.schedule import EarlyStopper, LRController

PLATEAU = {"factor": 0.5, "patience": 3, "threshold": 1e-4, "threshold_mode": "rel", "min_lr": 1e-6}


def _opt(lr=1e-3):
    return torch.optim.AdamW([torch.nn.Parameter(torch.zeros(3))], lr=lr)


def _cfg(warmup=0, lr=1e-3):
    return {"scheduler": "reduce_on_plateau", "lr": lr, "warmup_epochs": warmup, "epochs": 40, "plateau": PLATEAU}


def _run(ctl, metrics, steps_per_epoch=4):
    lrs = []
    for e, m in enumerate(metrics, 1):
        for _ in range(steps_per_epoch):
            ctl.opt.step(); ctl.on_step()
        lrs.append(ctl.lr)
        ctl.on_epoch_end(e, m)
    return lrs


def test_plateau_halves_lr_after_patience_plus_one_bad_epochs():
    ctl = LRController(_opt(), _cfg(), steps_per_epoch=4)
    _run(ctl, [0.5, 0.6] + [0.6] * 10)
    # best at epoch 2; bad epochs 3,4,5,6 -> reduce after epoch 6; counter resets -> next after epoch 10
    assert ctl.reductions == [6, 10]
    assert ctl.lr == pytest.approx(1e-3 * 0.25)


def test_improvement_below_threshold_counts_as_plateau():
    ctl = LRController(_opt(), _cfg(), steps_per_epoch=1)
    _run(ctl, [0.8, 0.80001, 0.80002, 0.80003, 0.80004])  # rel. gain < 1e-4 each epoch
    assert ctl.reductions == [5]


def test_min_lr_floor():
    ctl = LRController(_opt(1e-5), _cfg(lr=1e-5), steps_per_epoch=1)
    _run(ctl, [0.5] * 60)
    assert ctl.lr == pytest.approx(1e-6)
    assert len(ctl.reductions) == 4   # 1e-5 -> 5e-6 -> 2.5e-6 -> 1.25e-6 -> 1e-6 (floor), then no further change


def test_linear_warmup_then_plateau_inactive_during_warmup():
    ctl = LRController(_opt(), _cfg(warmup=2), steps_per_epoch=5)
    assert ctl.lr == pytest.approx(1e-3 / 10)
    lrs = _run(ctl, [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], steps_per_epoch=5)
    assert lrs[0] < lrs[1] == pytest.approx(1e-3)          # ramps to peak by end of warmup
    assert ctl.reductions and ctl.reductions[0] > 2          # no reduction during warmup epochs


def test_early_stopper_patience_9_and_two_reductions_before_stop():
    ctl = LRController(_opt(), _cfg(), steps_per_epoch=1)
    stop_at = None
    es = EarlyStopper(9)
    metrics = [0.9] + [0.85] * 30
    for e, m in enumerate(metrics, 1):
        ctl.opt.step(); ctl.on_step()
        _, stop = es.update(e, m)
        ctl.on_epoch_end(e, m)
        if stop:
            stop_at = e
            break
    assert stop_at == 10 and es.best_epoch == 1
    assert len(ctl.reductions) >= 2 and all(r < stop_at for r in ctl.reductions)


def test_cosine_still_available():
    ctl = LRController(_opt(), {"scheduler": "cosine", "epochs": 3, "warmup_epochs": 0, "min_lr_ratio": 0.01},
                       steps_per_epoch=10)
    _run(ctl, [0.5, 0.6, 0.7], steps_per_epoch=10)
    assert ctl.lr == pytest.approx(1e-5, rel=1e-6) and ctl.reductions == []


def test_hpo_trial_forces_cosine_15(tmp_path):
    import yaml
    from src.training.trainer import Trainer
    cfg = yaml.safe_load(open("configs/base_noise_aware.yaml", encoding="utf-8-sig"))
    assert cfg["optim"]["scheduler"] == "reduce_on_plateau" and cfg["optim"]["epochs"] == 50   # D-44 (was 40, D-38)
    assert cfg["early_stopping"]["patience"] == 9
    cfg["hpo_trial"] = True
    Trainer(cfg, tmp_path)
    assert cfg["optim"]["scheduler"] == "cosine" and cfg["optim"]["epochs"] == 15 and cfg["deterministic"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_final_run_cli_records_plateau_schedule(tmp_path, monkeypatch):
    import experiments.train as T
    from src.utils import run_io
    monkeypatch.setattr(run_io, "RUNS", tmp_path)
    rc = T.main(["--config", "configs/tuned/resnet18_noise_aware.yaml", "--epochs", "3", "--max-train-batches", "2",
                 "--workers", "0", "--n-boot", "10", "--exp-id", "final_test_plateau"])
    assert rc == 0
    env = json.loads((tmp_path / "final_test_plateau" / "env_meta.json").read_text())
    assert env["scheduler"] == "reduce_on_plateau" and isinstance(env["lr_reduction_epochs"], list)
    assert env["final_lr"] > 0 and run_io.is_run_verified(tmp_path / "final_test_plateau")

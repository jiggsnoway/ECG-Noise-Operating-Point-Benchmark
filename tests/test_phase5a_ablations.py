"""Phase 5A (D-58): ablation configs, run ids, fa_asymmetric wiring and bandpass_train wiring."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from experiments import run_ablation
from experiments.run_ablation import ABLATIONS, ablation_config_path, plan, run_id

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("resnet1d18", "tcn")


def _load(p: Path) -> dict:
    return yaml.safe_load(p.read_text(encoding="utf-8-sig"))


def _diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            yield from _diff(a.get(k), b.get(k), f"{path}.{k}")
    elif a != b:
        yield (path, a, b)


# ============================================================ configs: exactly one key changed
CONFIG_CASES = [(m, ab) for m in MODELS for ab in sorted(ABLATIONS)] + [("bimamba2", "fa_loss")]   # 5B: D-59


@pytest.mark.parametrize("model,ablation", CONFIG_CASES)
def test_ablation_config_changes_exactly_one_key(model, ablation):
    spec = ABLATIONS[ablation]
    tuned = _load(ROOT / "configs" / "tuned" / f"{run_ablation.SHORT[model]}_{spec['regime']}.yaml")
    abl = _load(ablation_config_path(model, ablation))
    sect, key = spec["key"]
    assert list(_diff(tuned, abl)) == [(f".{sect}.{key}", spec["from"], spec["to"])]
    # the locked schedule is inherited untouched from the tuned config
    assert abl["optim"]["scheduler"] == "reduce_on_plateau" and abl["early_stopping"]["patience"] == 9
    assert abl["deterministic"] is True and abl["experiment"]["regime"] == spec["regime"]


def test_ablation_configs_on_disk_match_generator():
    from scripts.make_ablation_configs import main
    assert main(["--check"]) == 0
    assert main(["--check", "--models", "bimamba2", "--ablations", "fa_loss"]) == 0


def test_bimamba2_fa_config_phase5b_scope():
    """D-59: BiMamba-2 gets only the fa_loss ablation (no bandpass_train config), inherits max 50 epochs and the
    locked Phase 2 loss parameters, and its runs get distinct ablation_ ids."""
    cfg = _load(ablation_config_path("bimamba2", "fa_loss"))
    assert cfg["experiment"]["loss"] == "fa_asymmetric" and cfg["experiment"]["regime"] == "noise_aware"
    assert cfg["optim"]["epochs"] == 50 and cfg["data"]["bandpass_train"] is False
    assert cfg["loss_params"]["fa_asymmetric"] == {"gamma_pos": 0.0, "gamma_neg": 2.0, "margin": 0.05}
    assert ablation_config_path("bimamba2", "fa_loss").read_text(encoding="utf-8").startswith("# Phase 5B ablation")
    assert not ablation_config_path("bimamba2", "bandpass_train").exists()
    assert [j[0] for j in plan(["bimamba2"], ["fa_loss"], [42, 123, 456])] == [
        "ablation_bimamba2_noise_aware_fa_s42", "ablation_bimamba2_noise_aware_fa_s123",
        "ablation_bimamba2_noise_aware_fa_s456"]


# ============================================================ run ids never collide with core runs
def test_run_ids_distinct_and_outside_core_globs(tmp_path):
    jobs = plan(MODELS, sorted(ABLATIONS), [42, 123, 456])
    ids = [j[0] for j in jobs]
    assert len(ids) == len(set(ids)) == 12 and all(i.startswith("ablation_") for i in ids)
    assert run_id("tcn", "fa_loss", 42) == "ablation_tcn_noise_aware_fa_s42"
    assert run_id("resnet1d18", "bandpass_train", 456) == "ablation_resnet1d18_clean_bp_s456"
    # core aggregation (aggregate_val.collect -> compare_baselines) only globs final_*: ablation dirs are invisible
    from experiments import aggregate_val
    for i in ids:
        (tmp_path / i).mkdir()
    for m in MODELS:
        long, train = aggregate_val.collect(m, "bce", runs_root=tmp_path)
        assert long.empty and train.empty


def test_driver_cli_builds_expected_commands(monkeypatch):
    seen = []
    monkeypatch.setattr(run_ablation, "_run_all", lambda jobs, *_: seen.extend(jobs) or [])
    assert run_ablation.main(["--models", "resnet1d18", "tcn", "--ablations", "fa_loss", "bandpass_train"]) == 0
    assert [(r, c.name) for r, c, *_ in seen][:3] == [
        ("ablation_resnet1d18_noise_aware_fa_s42", "resnet18_noise_aware_fa.yaml"),
        ("ablation_resnet1d18_noise_aware_fa_s123", "resnet18_noise_aware_fa.yaml"),
        ("ablation_resnet1d18_noise_aware_fa_s456", "resnet18_noise_aware_fa.yaml")]
    assert len(seen) == 12
    with pytest.raises(SystemExit):
        run_ablation.main(["--models", "bimamba2x", "--ablations", "fa_loss"])


# ============================================================ fa_asymmetric: formula, defaults, backward
def test_fa_asymmetric_built_from_config_with_locked_params():
    from src.training.losses import FalseAlarmAsymmetricLoss, build_loss
    cfg = _load(ablation_config_path("resnet1d18", "fa_loss"))
    lname = cfg["experiment"]["loss"]
    assert lname == "fa_asymmetric"
    loss = build_loss(lname, cfg["loss_params"][lname])
    assert isinstance(loss, FalseAlarmAsymmetricLoss)
    assert (loss.gp, loss.gn, loss.m) == (0.0, 2.0, 0.05)
    # exact formula: pos -(1-p)^0 log p ; neg -(max(p-0.05,0))^2 log(1-max(p-0.05,0)), mean over all entries
    z = torch.tensor([[-3.0, 0.0, 2.0], [1.0, -0.5, 4.0]])
    y = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    p = 1 / (1 + np.exp(-z.numpy().astype(np.float64)))
    pm = np.clip(p - 0.05, 0, None)
    ref = np.where(y.numpy() == 1, -np.log(p), -(pm ** 2) * np.log(1 - pm)).mean()
    assert abs(float(loss(z, y)) - ref) < 1e-6


@pytest.mark.parametrize("model", MODELS)
def test_fa_asymmetric_backward_through_model(model):
    from src.models.registry import build_model
    from src.training.losses import build_loss
    cfg = _load(ablation_config_path(model, "fa_loss"))
    torch.manual_seed(0)
    net = build_model(model, **cfg["models"][model])
    x = torch.randn(4, 12, 1000)
    y = (torch.rand(4, 5) > 0.6).float()
    loss = build_loss("fa_asymmetric", cfg["loss_params"]["fa_asymmetric"])(net(x), y)
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.requires_grad]
    assert torch.isfinite(loss) and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0


# ============================================================ bandpass_train: train AND selection sets filtered
def _trainer_with_captured_data(cfg, tmp_path, monkeypatch):
    from src.training.trainer import Trainer
    cfg = copy.deepcopy(cfg)
    cfg["data"]["num_workers"] = 0
    tr = Trainer(cfg, tmp_path)
    monkeypatch.setattr(Trainer, "_materialise", staticmethod(lambda ds: ds))   # keep the dataset objects
    tr.build_data()
    return tr


@pytest.mark.parametrize("bp", [True, False])
def test_bandpass_train_filters_train_and_selection_sets(bp, tmp_path, monkeypatch):
    cfg = _load(ablation_config_path("resnet1d18", "bandpass_train") if bp
                else ROOT / "configs" / "tuned" / "resnet18_clean.yaml")
    tr = _trainer_with_captured_data(cfg, tmp_path, monkeypatch)
    assert tr.bandpass_train is bp
    assert tr.train_dl.dataset.bandpass is bp and tr.train_dl.dataset.split == "train"
    assert tr.val_sets["clean"].bandpass is bp and tr.val_sets["mixed_snr"].bandpass is bp
    assert tr.val_sets["clean"].split == "val" and tr.selection == "clean"
    # the filter is the frozen 0.5-40 Hz order-4 zero-phase Butterworth from src/preprocessing/filters.py
    from src.data import dataset as dsmod
    from src.preprocessing import filters
    assert dsmod._bandpass is filters.bandpass
    assert (filters.BANDPASS_LOW_HZ, filters.BANDPASS_HIGH_HZ, filters.BANDPASS_ORDER) == (0.5, 40.0, 4)


@pytest.mark.parametrize("bp_train", [True, False])
def test_eval_condition_reuses_cache_only_with_matching_filter(bp_train, tmp_path, monkeypatch):
    from src.training.trainer import Trainer
    tr = Trainer.__new__(Trainer)
    tr.bandpass_train = bp_train
    tr.val_sets = {"clean": ("CACHED", "clean"), "mixed_snr": ("CACHED", "mixed_snr")}
    tr._val_ds = lambda nt, snr, bp: ("BUILT", nt, snr, bp)
    tr._materialise = lambda ds: ds
    got = {name: tr._cond_data(name, nt, snr, bp) for name, nt, snr, bp in (
        ("clean", None, None, False), ("clean_bp", None, None, True),
        ("mixed_snr", "mixed", "cycle", False), ("mixed_snr_bp", "mixed", "cycle", True),
        ("mixed_-6dB", "mixed", -6.0, False), ("mixed_-6dB_bp", "mixed", -6.0, True))}
    if bp_train:   # cache holds band-passed sets -> serve *_bp from it; rebuild the unfiltered ones unfiltered
        assert got["clean_bp"] == ("CACHED", "clean") and got["mixed_snr_bp"] == ("CACHED", "mixed_snr")
        assert got["clean"] == ("BUILT", None, None, False)
        assert got["mixed_snr"] == ("BUILT", "mixed", "cycle", False)
    else:          # default path, unchanged behaviour
        assert got["clean"] == ("CACHED", "clean") and got["mixed_snr"] == ("CACHED", "mixed_snr")
        assert got["clean_bp"] == ("BUILT", None, None, True)
    assert got["mixed_-6dB"] == ("BUILT", "mixed", -6.0, False)
    assert got["mixed_-6dB_bp"] == ("BUILT", "mixed", -6.0, True)


# ============================================================ round trip on the newest ablation run
def test_latest_ablation_run_round_trip():
    """Recompute thresholds + metrics of the newest ablation run from its val_preds.npz. Before any ablation run
    exists this checks the newest final run instead (never skips)."""
    from src.utils import run_io
    from tests.test_phase2_engine import _latest, _round_trip
    runs = []
    for r in sorted(Path(run_io.RUNS).glob("ablation_*")) + sorted(Path(run_io.RUNS).glob("final_*")):
        if all(run_io.check_run_complete(r).values()):
            runs.append((r, yaml.safe_load((r / "config.yaml").read_text(encoding="utf-8"))))
    latest = _latest(runs, "ablation_") or _latest(runs, "final_")
    assert latest is not None, "no completed run"
    print(f"ablation round trip on {latest[0].name}")
    _round_trip(*latest)


# ============================================================ Phase 5A (i) read-only threshold-policy table
def test_threshold_policy_table_matches_run_artifacts():
    """The table reads the existing noise-aware BCE finals; its numbers equal the per-run val_metrics.json values."""
    import json
    from experiments.phase5a_tables import MODELS6, threshold_policy
    from src.utils.run_io import RUNS
    df, md = threshold_policy(None)
    assert set(df.model) == set(MODELS6) and len(md) > 2
    for m in ("bimamba2", "resnet1d18"):
        for pol in ("clean_fold9", "mixed_snr_fold9"):
            per_seed = [json.loads((RUNS / f"final_{m}_noise_aware_bce_s{s}" / "val_metrics.json").read_text())
                        ["conditions"]["mixed_-6dB"][pol]["far95"]["macro"] for s in (42, 123, 456)]
            r = df[(df.model == m) & (df.view == "mixed_-6dB") & (df.policy == pol) & (df.metric == "far95")
                   & (df["class"] == "macro")].iloc[0]
            assert [r["s42"], r["s123"], r["s456"]] == pytest.approx(per_seed, abs=1e-12)
            assert r["mean"] == pytest.approx(np.mean(per_seed), abs=1e-12)


def test_phase5a_fa_table_unchanged_by_3model_support():
    """Generalising fa_loss() for the 3-model table must not change the committed Phase 5A table."""
    from experiments.phase5a_tables import FA3_METRICS, fa_loss
    _, md, _ = fa_loss(None)
    committed = (ROOT / "results" / "tables" / "phase5a_val_fa_loss.md").read_text(encoding="utf-8").splitlines()
    assert md == committed[-len(md):]
    df3, md3, _ = fa_loss(None, ("resnet1d18", "tcn"), FA3_METRICS)
    assert {"clean_fold9", "mixed_snr_fold9"} <= set(df3.policy) and len(md3) == len(FA3_METRICS) + 2

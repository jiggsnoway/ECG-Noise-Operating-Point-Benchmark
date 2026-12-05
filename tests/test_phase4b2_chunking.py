"""Phase 4B-2 (D-57): chunked, resume-safe HPO and per-regime final-run chunks.

The real trainer is replaced by a fast synthetic objective that reports per-epoch values, so the Optuna TPE sampler
and MedianPruner run exactly as in production (same seeds, start-up trials and warm-up steps).
"""
from __future__ import annotations

import math

import optuna
import pytest
from optuna.trial import TrialState

from experiments import hpo, run_final


def _fake_trial(model, stage, cfg, trial):
    o, m = cfg["optim"], cfg["models"].get(model, {})
    v = 0.9 - 0.01 * (math.log10(o["lr"]) + 3.0) ** 2 - 0.002 * abs(math.log10(o["weight_decay"]) + 3.0) \
        - 0.01 * abs(m.get("dropout", 0.1) - 0.15) - 0.001 * o["warmup_epochs"]
    for ep in range(1, 16):
        trial.report(v - 0.05 / ep, ep)
        if trial.should_prune():
            trial.set_user_attr("pruned_at_epoch", ep)
            raise optuna.TrialPruned()
    trial.set_user_attr("best_epoch", 15)
    return v


@pytest.fixture
def hpo_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(hpo, "run_trial", _fake_trial)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def use(name):
        monkeypatch.setattr(hpo, "HPO_DIR", tmp_path / name / "hpo")
        monkeypatch.setattr(hpo, "TUNED_DIR", tmp_path / name / "tuned")
        return tmp_path / name
    return use


def _trials(model, stage):
    st = hpo.study_for(model, stage)
    return [(t.number, t.state, t.params, t.value) for t in st.get_trials(deepcopy=False)]


def test_stop_after_trials_resumes_same_study_identical_to_uninterrupted(hpo_dirs):
    """5 + 5 trials across two sessions == 10 trials in one session (same parameters, states and values), the
    first 5 finished trials are untouched by the resume, and no tuned config exists while paused."""
    hpo_dirs("straight")
    assert hpo.run_stage("bimamba2", "noise_aware", 10) is True
    straight = _trials("bimamba2", "noise_aware")

    root = hpo_dirs("chunked")
    assert hpo.run_stage("bimamba2", "noise_aware", 10, stop_after=5) is False
    first = _trials("bimamba2", "noise_aware")
    assert len(first) == 5 and all(s in (TrialState.COMPLETE, TrialState.PRUNED) for _, s, _, _ in first)
    assert not (root / "tuned").exists()                               # nothing written while paused
    assert (root / "hpo" / "bimamba2_noise_aware_sampler.pkl").exists()
    assert hpo.run_stage("bimamba2", "noise_aware", 10, stop_after=5) is False   # idempotent: still paused, no trial
    assert _trials("bimamba2", "noise_aware") == first
    assert hpo.run_stage("bimamba2", "noise_aware", 10) is True        # resume to the full budget
    chunked = _trials("bimamba2", "noise_aware")
    assert chunked[:5] == first                                        # finished trials not reset
    assert chunked == straight                                         # sampler/pruner behaviour unchanged
    assert any(s == TrialState.PRUNED for _, s, _, _ in chunked)       # the pruner was exercised
    assert (root / "tuned" / "bimamba2_noise_aware.yaml").exists()


def test_cli_stage_all_pause_then_resume_and_clean_gate(hpo_dirs, monkeypatch):
    root = hpo_dirs("cli")
    with pytest.raises(RuntimeError, match="noise_aware"):            # clean needs a completed noise-aware stage
        hpo.run_stage("bimamba2", "clean", 4)
    assert hpo.main(["--model", "bimamba2", "--stage", "noise_aware", "--stop-after-trials", "3"]) == 0
    assert len(_trials("bimamba2", "noise_aware")) == 3 and not (root / "tuned").exists()
    assert hpo.main(["--model", "bimamba2", "--stop-after-trials", "4"]) == 0   # default --stage all; pauses in NA
    assert len(_trials("bimamba2", "noise_aware")) == 4 and not (root / "hpo" / "bimamba2_clean.db").exists()
    assert hpo.main(["--model", "bimamba2"]) == 0                      # all: finish NA 10, then clean 4
    assert sorted(p.name for p in (root / "tuned").iterdir()) == ["bimamba2_clean.yaml", "bimamba2_noise_aware.yaml"]
    assert len(_trials("bimamba2", "clean")) == 4
    with pytest.raises(SystemExit):
        hpo.main(["--model", "bimamba2", "--stage", "all", "--n-trials", "3"])
    with pytest.raises(SystemExit):
        hpo.main(["--model", "bimamba2", "--stage", "noise_aware", "--stop-after-trials", "0"])
    called = {}
    monkeypatch.setattr(hpo, "run_stage", lambda *a, **k: called.setdefault("stage", a))
    monkeypatch.setattr(hpo, "project_final", lambda m, **k: called.setdefault("proj", m))
    hpo.main(["--model", "bimamba2", "--project-final"])               # projection only, as before
    assert called == {"proj": "bimamba2"}


def test_run_final_regime_chunks(monkeypatch):
    seen = []
    monkeypatch.setattr(run_final, "_run_all", lambda a, *_: seen.append(list(a.regimes)) or [])
    for argv, want in ((["--model", "bimamba2"], ["clean", "noise_aware"]),
                       (["--model", "bimamba2", "--regime", "all"], ["clean", "noise_aware"]),
                       (["--model", "bimamba2", "--regime", "clean"], ["clean"]),
                       (["--model", "bimamba2", "--regime", "noise_aware"], ["noise_aware"]),
                       (["--model", "bimamba2", "--regimes", "noise_aware"], ["noise_aware"])):
        assert run_final.main(argv) == 0
        assert seen[-1] == want
    with pytest.raises(SystemExit):
        run_final.main(["--model", "bimamba2", "--regime", "clean", "--regimes", "clean"])
    with pytest.raises(SystemExit):
        run_final.main(["--model", "bimamba2", "--regime", "test"])

"""Phase 6 tests (D-60): seal guard, NSTDB test-partition isolation, patient bootstrap + joint threshold
re-locking, Holm, calibration math, 51-run inventory, Fold-9 inference replay, synthetic stats dry run, and
(post-unlock, Phase 6B) the single audited unlock + Fold-10 output integrity.
Nothing here builds a Fold-10 dataset or writes to the real logs/test_unlock_audit.log: every seal test uses a
temporary audit log, and the real log must be byte-identical before and after each test.

Phase 6B update (documented in docs/PHASE_6B_REPORT.md): before the unlock the fixture asserted that the real
audit log was ABSENT and the inventory test asserted that no test outputs existed. After the one authorised
unlock (commit 94a5d69) the fixture asserts the real log is UNCHANGED by every test, and dedicated tests pin it to
exactly that one entry and check every run's Fold-10 outputs against the frozen thresholds."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
REAL_AUDIT = ROOT / "logs" / "test_unlock_audit.log"
UNLOCK_COMMIT = "94a5d69ff510301d556d8a60160527dd5ead502d"
RNG = np.random.default_rng(6060)


@pytest.fixture(autouse=True)
def _seal_untouched(monkeypatch, tmp_path):
    """Every test: redirect the audit log to tmp; the real log must not change (no test may unlock Fold 10)."""
    import src.data.seal as seal
    before = REAL_AUDIT.read_bytes() if REAL_AUDIT.exists() else None
    monkeypatch.setattr(seal, "AUDIT_LOG", tmp_path / "audit.log")
    assert seal.AUDIT_LOG != REAL_AUDIT
    seal.end_test_session()
    yield
    seal.end_test_session()
    assert (REAL_AUDIT.read_bytes() if REAL_AUDIT.exists() else None) == before, "real audit log modified"


# ============================================================ 1. seal guard
def test_eval_refuses_without_flag_and_touches_nothing(monkeypatch, tmp_path):
    import experiments.eval_test_fold10 as ev
    import src.data.seal as seal

    def boom(*a, **k):
        raise AssertionError("Fold-10 data path reached without the flag")
    monkeypatch.setattr(ev, "ConditionCache", boom)
    monkeypatch.setattr(ev, "inventory", boom)
    assert ev.main(["--split", "test"]) == 2
    assert ev.main([]) == 2                                   # default split is test
    assert not seal.AUDIT_LOG.exists() and not seal.session_active()


def test_eval_preflight_failure_writes_no_audit(monkeypatch, tmp_path):
    import experiments.eval_test_fold10 as ev
    import src.data.seal as seal
    monkeypatch.setattr(ev, "ConditionCache", lambda *a, **k: (_ for _ in ()).throw(AssertionError("built")))
    rc = ev.main(["--split", "test", "--allow-sealed-test", "--runs-root", str(tmp_path / "empty")])
    assert rc == 3 and not seal.AUDIT_LOG.exists()
    rc = ev.main(["--split", "test", "--allow-sealed-test", "--max-records", "8"])
    assert rc == 3 and not seal.AUDIT_LOG.exists()


def test_eval_refuses_dirty_tree_before_audit(monkeypatch):
    import experiments.eval_test_fold10 as ev
    import src.data.seal as seal
    import src.utils.run_io as rio
    monkeypatch.setattr(rio, "git_info", lambda: {"commit": "x" * 40, "dirty": True})
    monkeypatch.setattr(ev, "ConditionCache", lambda *a, **k: (_ for _ in ()).throw(AssertionError("built")))
    assert ev.main(["--split", "test", "--allow-sealed-test"]) == 3
    assert not seal.AUDIT_LOG.exists()


def test_test_session_writes_exactly_one_audit_line():
    import src.data.seal as seal
    with pytest.raises(seal.SealedTestError):
        seal.begin_test_session(False, "no")
    assert not seal.AUDIT_LOG.exists()
    seal.begin_test_session(True, "unit")
    for _ in range(5):                                         # one call per Fold-10 dataset instance
        seal.require_test_access(True, "dataset")
    with pytest.raises(seal.SealedTestError):
        seal.require_test_access(False, "still needs the flag")
    seal.end_test_session()
    lines = seal.AUDIT_LOG.read_text().strip().splitlines()
    assert len(lines) == 1 and "SESSION unit" in lines[0]


def test_stats_and_diagnostics_never_build_datasets():
    for f in ("experiments/phase6_stats.py", "experiments/phase6_diagnostics.py"):
        src = (ROOT / f).read_text(encoding="utf-8")
        assert "PTBXLNoiseDataset" not in src and "allow_sealed_test" not in src and "--allow-sealed-test" not in src


# ============================================================ 2. NSTDB test-partition isolation
def test_nstdb_test_partition_disjoint_with_guard():
    parts = json.loads((ROOT / "data" / "splits" / "nstdb_partitions.json").read_text())
    guard = int(parts["guard_s"] * parts["fs_original"])
    assert guard == 10800
    for nt, rec in parts["records"].items():
        p = rec["partitions"]
        (a0, a1), (b0, b1), (c0, c1) = p["train"], p["val"], p["test"]
        assert a0 == 0 and c1 == rec["n_samples"]
        assert b0 - a1 >= guard and c0 - b1 >= guard           # >= 30 s gaps, no overlap
        assert (a0, a1, b0, b1, c0, c1) == (0, 455000, 465800, 552500, 563300, 650000), nt


def test_test_noise_draws_only_from_test_partition():
    from src.data.noise_injector import NOISE_TYPES, NoiseBank, synth_12lead_noise
    bank = NoiseBank.load()
    for nt in NOISE_TYPES:                                     # poison train / val partitions
        for split in ("train", "val"):
            bank.data[nt][split] = np.full_like(bank.data[nt][split], np.nan)
    rng = np.random.default_rng(0)
    for nt in NOISE_TYPES + ("mixed",):
        n = synth_12lead_noise(bank, rng, nt, "test", 1000)
        assert np.isfinite(n).all(), nt
    with pytest.raises(AssertionError):
        assert np.isfinite(synth_12lead_noise(bank, rng, "bw", "val", 1000)).all()


def test_dataset_pairs_split_with_noise_partition():
    from src.data.dataset import PTBXLNoiseDataset
    src = (ROOT / "src" / "data" / "dataset.py").read_text(encoding="utf-8")
    assert "synth_12lead_noise(self.bank, rng, nt, self.noise_split" in src
    import inspect
    assert "return self.split" in inspect.getsource(PTBXLNoiseDataset.noise_split.fget)


# ============================================================ 3. bootstrap grouping + joint re-locking
def test_patient_weights_keep_patients_together():
    from src.evaluation.phase6 import patient_weights
    pids = np.repeat(np.arange(60), RNG.integers(1, 6, 60))
    RNG.shuffle(pids)
    W = patient_weights(pids, 300, seed=3)
    assert W.shape == (300, len(pids))
    for row in W[:50]:
        for p in np.unique(pids):
            assert len(set(row[pids == p])) == 1
    n_pat = len(np.unique(pids))
    assert np.all([len(np.unique(pids[row > 0])) <= n_pat for row in W])
    assert np.array_equal(W, patient_weights(pids, 300, seed=3))


def test_weighted_metrics_match_reference():
    from sklearn.metrics import average_precision_score, roc_auc_score
    from src.evaluation import phase6 as P6
    from src.evaluation.metrics import calibration_intercept, calibration_slope, ece
    from src.evaluation.thresholding import threshold_at_sensitivity
    for _ in range(10):
        n = 250
        y = RNG.random(n) < 0.3
        p = np.round(RNG.random(n), 2)
        w = RNG.integers(0, 4, n).astype(float)
        ix = np.repeat(np.arange(n), w.astype(int))
        assert P6.w_auroc(y, p, w) == pytest.approx(roc_auc_score(y, p, sample_weight=w), abs=1e-12)
        assert P6.w_auprc(y, p, w) == pytest.approx(average_precision_score(y, p, sample_weight=w), abs=1e-12)
        assert P6.w_threshold_at_sensitivity(y, p, w) == threshold_at_sensitivity(y[ix], p[ix])
        one = np.ones(n)
        assert P6.w_ece(y, p, one) == pytest.approx(ece(y.astype(int), p), abs=1e-12)
        assert P6.w_cal_slope(y, p, w) == pytest.approx(calibration_slope(y[ix].astype(int), p[ix]), abs=1e-8)
        assert P6.w_cal_intercept(y, p, w) == pytest.approx(calibration_intercept(y[ix].astype(int), p[ix]), abs=1e-8)


def _arm(seed_offset, shift, n9=400, n10=500, pid9=None, pid10=None):
    """Synthetic 3-seed arm: same targets, model quality controlled by `shift` (higher = better separation)."""
    from src.evaluation.phase6 import RunData
    rng = np.random.default_rng(100)
    y9, y10 = (rng.random((n9, 5)) < 0.3).astype(np.float32), (rng.random((n10, 5)) < 0.3).astype(np.float32)
    runs = []
    for s in range(3):
        r = np.random.default_rng(seed_offset + s)
        def pr(y):
            z = (2 * y - 1) * shift + r.normal(0, 1, y.shape)
            return 1 / (1 + np.exp(-z))
        p9, p10 = pr(y9), pr(y10)
        from src.evaluation.thresholding import lock_thresholds
        thr = lock_thresholds(y9, p9)
        frozen = {"clean_fold9": np.array([thr[c] for c in ("NORM", "MI", "STTC", "CD", "HYP")])}
        runs.append(RunData(f"arm{seed_offset}_s{s}",
                            {"targets": y9, "patient_ids": pid9, "preds": {"clean": {"probs": p9}}},
                            {"targets": y10, "patient_ids": pid10, "preds": {"clean": {"probs": p10}}, "subsets": {}},
                            frozen))
    return runs


def test_joint_relock_and_paired_contrast():
    from src.evaluation import phase6 as P6
    pid9, pid10 = np.repeat(np.arange(200), 2), np.repeat(np.arange(250), 2)
    good, bad = _arm(10, 1.5, pid9=pid9, pid10=pid10), _arm(20, 0.6, pid9=pid9, pid10=pid10)
    W9, W10 = P6.patient_weights(pid9, 200, 1), P6.patient_weights(pid10, 200, 2)
    far = {"view": "clean", "metric": "far95", "policy": "clean_fold9"}
    # all-ones Fold-9 weights re-lock exactly the frozen thresholds
    r = good[0]
    assert np.allclose(P6.relock(r.val["targets"], r.val["preds"]["clean"]["probs"], np.ones(400)),
                       r.frozen["clean_fold9"])
    assert P6.replicate_metric(r, far, np.ones(400), np.ones(500)) == pytest.approx(P6.point_metric(r, far))
    res = P6.contrast(good, bad, far, W9, W10)
    assert res["delta"] < 0 and res["ci_hi"] < 0 and res["p_raw"] < 0.05
    same = P6.contrast(good, good, far, W9, W10)
    assert same["delta"] == 0 and same["ci_lo"] == 0 == same["ci_hi"] and same["p_raw"] == 1.0
    auc = {"view": "clean", "metric": "auroc", "policy": "clean_fold9"}
    ni = P6.contrast(good, bad, auc, W9, W10, test="noninferiority", margin=0.01)
    assert ni["delta"] > 0 and ni["ci_lo"] > -0.01 and ni["p_raw"] < 0.05 and ni["ci_hi"] == float("inf")


# ============================================================ 4. Holm
def test_holm_reference_values():
    from src.evaluation.phase6 import holm
    assert np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(holm([0.5]), [0.5])
    assert np.allclose(holm([0.02, 0.02, 0.02]), [0.06, 0.06, 0.06])
    assert np.allclose(holm([0.9, 0.001, 0.4]), [0.9, 0.003, 0.8])
    adj = holm(RNG.random(12))
    assert np.all(adj <= 1) and np.all(adj >= 0)


# ============================================================ 5. calibration direction
def test_calibration_direction_under_logit_shift_and_scaling():
    from src.evaluation import phase6 as P6
    n = 60000
    z = RNG.normal(-1.0, 1.5, n)
    y = (RNG.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    w = np.ones(n)
    sig = lambda t: 1 / (1 + np.exp(-t))  # noqa: E731
    up = sig(z + 1.0)                                       # predictions shifted UP by 1 logit
    assert P6.w_cal_intercept(y, up, w) == pytest.approx(-1.0, abs=0.05)
    assert P6.w_mean_prob(y, up, w) > y.mean()
    down = sig(z - 0.7)
    assert P6.w_cal_intercept(y, down, w) == pytest.approx(0.7, abs=0.05)
    assert P6.w_mean_prob(y, down, w) < y.mean()
    squeezed = sig(0.5 * z)                                 # under-confident -> slope ~ 2
    assert P6.w_cal_slope(y, squeezed, w) == pytest.approx(2.0, abs=0.1)
    stretched = sig(2.0 * z)                                # over-confident -> slope ~ 0.5
    assert P6.w_cal_slope(y, stretched, w) == pytest.approx(0.5, abs=0.05)
    assert P6.w_ece(y, sig(z), w) < 0.02 < P6.w_ece(y, up, w)


def test_fold9_fa_shift_direction_from_diagnostics(tmp_path):
    """Read-only Fold-9 check (D-60 item): fa_asymmetric shifts probabilities UP (alpha < 0, mean P > prevalence)."""
    import pandas as pd
    from experiments.phase6_diagnostics import main
    assert main(["--split", "val", "--only", "calibration", "--out", str(tmp_path)]) == 0
    df = pd.read_csv(tmp_path / "phase6a_val_diag_calibration.csv")
    m = df[df["class"] == "macro"].set_index(["arm", "condition"])
    for mdl in ("resnet1d18", "tcn", "bimamba2"):
        for cond in ("clean", "mixed_-6dB"):
            fa, bce = m.loc[(f"ablation_{mdl}_noise_aware_fa", cond)], m.loc[(f"final_{mdl}_noise_aware_bce", cond)]
            assert fa.cal_intercept_mean < -0.9 and fa.mean_prob_mean > fa.prevalence_mean + 0.1
            assert abs(bce.cal_intercept_mean) < 0.25 and abs(bce.mean_prob_mean - bce.prevalence_mean) < 0.03


# ============================================================ 6. inventory + plan
def test_inventory_51_runs_ready():
    from experiments.eval_test_fold10 import ablation_ids, core_ids, inventory
    assert len(core_ids()) == 36 and len(ablation_ids()) == 15 and len(set(core_ids() + ablation_ids())) == 51
    ids, problems = inventory(RUNS)
    assert len(ids) == 51 and problems == []


def test_real_audit_log_has_exactly_one_unlock():
    lines = REAL_AUDIT.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert f"commit={UNLOCK_COMMIT}" in lines[0]
    assert "SESSION experiments.eval_test_fold10 runs=51 single_noise=True" in lines[0]


def test_fold10_outputs_complete_and_thresholds_frozen():
    import hashlib
    from experiments.eval_test_fold10 import inventory_ids, single_noise_ids
    sn, ref = set(single_noise_ids()), None
    for rid in inventory_ids():
        d = RUNS / rid
        tm = json.loads((d / "test_metrics.json").read_text())
        z = np.load(d / "test_preds.npz")
        prov = tm["provenance"]
        assert prov["eval_commit"] == UNLOCK_COMMIT and prov["eval_dirty"] is False and prov["folds"] == [10]
        assert prov["thresholds_sha256"] == hashlib.sha256((d / "thresholds_fold9.json").read_bytes()).hexdigest()
        assert len(z["conditions"]) == (22 if rid in sn else 16)
        ids = z["record_ids"]
        ref = ids if ref is None else ref
        assert np.array_equal(ids, ref)
    v = np.load(RUNS / inventory_ids()[0] / "val_preds.npz")
    assert len(np.intersect1d(np.unique(v["patient_ids"]), np.unique(z["patient_ids"]))) == 0


def test_fold10_metrics_round_trip_frozen_thresholds():
    """test_metrics.json is recomputable from test_preds.npz + the frozen thresholds_fold9.json."""
    from src.evaluation.report import build_val_metrics
    from src.utils.run_io import load_val_preds, read_json
    for rid in ("final_bimamba2_noise_aware_bce_s456", "ablation_tcn_clean_bp_s42"):
        d = RUNS / rid
        tm = read_json(d / "test_metrics.json")
        re = build_val_metrics(load_val_preds(d, "test_preds.npz"), read_json(d / "thresholds_fold9.json"),
                               ci_conditions=(), subset_conditions=("clean", "mixed_snr"))
        assert set(re["conditions"]) == set(tm["conditions"])
        for view, e in tm["conditions"].items():
            for pol, mets in e.items():
                if pol == "n_records":
                    continue
                for k in ("auroc", "far95", "sens_at_thr", "ece", "cal_slope", "cal_intercept"):
                    for c, val in mets[k].items():
                        r = re["conditions"][view][pol][k][c]
                        assert (val is None and (r is None or np.isnan(r))) or abs(val - r) < 1e-9


def test_6model_table_matches_test_metrics():
    import pandas as pd
    df = pd.read_csv(ROOT / "results" / "tables" / "phase6_test_6models.csv").set_index(["model", "regime"])
    for m, reg in (("bimamba2", "noise_aware"), ("resnet1d18", "clean")):
        far = [json.loads((RUNS / f"final_{m}_{reg}_bce_s{s}" / "test_metrics.json").read_text())
               ["conditions"]["mixed_-6dB"]["clean_fold9"]["far95"]["macro"] for s in (42, 123, 456)]
        assert df.loc[(m, reg), "−6 dB FAR mean"] == pytest.approx(np.mean(far), abs=1e-12)


def test_inventory_flags_dirty_and_missing(tmp_path):
    from experiments.eval_test_fold10 import check_run
    src = RUNS / "final_resnet1d18_noise_aware_bce_s42"
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    assert check_run(dst) == []
    meta = json.loads((dst / "env_meta.json").read_text())
    meta["dirty"] = True
    (dst / "env_meta.json").write_text(json.dumps(meta))
    assert any("dirty" in p for p in check_run(dst))
    (dst / "best.pt").unlink()
    assert any("best.pt" in p for p in check_run(dst))


def test_preregistered_families_match_decision_log():
    from experiments.eval_test_fold10 import inventory_ids
    from src.evaluation.phase6_plan import arms_needed, confirmatory_families, exploratory_families, family_sizes
    conf = confirmatory_families()
    assert family_sizes(conf) == {"F1_H1_architecture": 4, "F2_H2_clean_noninferiority": 1,
                                  "F3_H4_threshold_transfer": 6, "F4_H5_loss": 6}
    log = (ROOT / "docs" / "decision_log.md").read_text(encoding="utf-8")
    d60 = [ln for ln in log.splitlines() if ln.startswith("| D-60 ")]
    assert len(d60) == 1
    for fam, m in family_sizes(conf).items():
        assert f"{fam} (m = {m})" in d60[0], fam
    stems = {r.rsplit("_s", 1)[0] for r in inventory_ids()}
    assert arms_needed(conf) | arms_needed(exploratory_families()) <= stems
    assert conf["F1_H1_architecture"][0]["endpoint"] == {"view": "mixed_-6dB", "metric": "far95",
                                                         "policy": "clean_fold9"}


def test_fold9_selection_of_comparators_reproducible():
    from src.evaluation.phase6_plan import BASELINES, H1_COMPARATOR, H2_COMPARATOR
    def mean_metric(model, regime, view, metric):
        return np.mean([json.loads((RUNS / f"final_{model}_{regime}_bce_s{s}" / "val_metrics.json").read_text())
                        ["conditions"][view]["clean_fold9"][metric]["macro"] for s in (42, 123, 456)])
    h1 = min(BASELINES, key=lambda m: mean_metric(m, "noise_aware", "mixed_-6dB", "far95"))
    h2 = max(BASELINES, key=lambda m: mean_metric(m, "clean", "clean", "auroc"))
    assert (h1, h2) == (H1_COMPARATOR, H2_COMPARATOR)


# ============================================================ 7. Fold-9 replay, schema, synthetic dry run
def test_fold9_inference_replay_is_exact(tmp_path):
    from experiments.eval_test_fold10 import main
    rep = tmp_path / "rep.json"
    rc = main(["--split", "val", "--runs", "final_resnet1d18_noise_aware_bce_s42", "--max-records", "64",
               "--report", str(rep)])
    assert rc == 0
    diffs = json.loads(rep.read_text())["runs"]["final_resnet1d18_noise_aware_bce_s42"]["max_abs_prob_diff"]
    assert len(diffs) == 16 and max(diffs.values()) <= 1e-6


def test_test_outputs_schema_matches_val(tmp_path):
    """write_test_outputs on Fold-9 predictions reproduces val_metrics.json (frozen thresholds untouched)."""
    import yaml
    from experiments.eval_test_fold10 import sha256, write_test_outputs
    from src.utils.run_io import load_val_preds
    src = RUNS / "final_tcn_noise_aware_bce_s42"
    dst = tmp_path / src.name
    dst.mkdir()
    for f in ("config.yaml", "env_meta.json", "thresholds_fold9.json"):
        shutil.copy(src / f, dst / f)
    vp = load_val_preds(src)
    before = sha256(dst / "thresholds_fold9.json")

    class FakeCache:
        def native_noisy(self, ids):
            return vp["subsets"]["native_noisy"]
    info = {"ids": vp["record_ids"], "pids": vp["patient_ids"], "y": vp["targets"],
            "cfg": yaml.safe_load((src / "config.yaml").read_text())}
    tm = write_test_outputs(dst, vp["preds"], info, FakeCache(), {"commit": "c" * 40, "dirty": False})
    vm = json.loads((src / "val_metrics.json").read_text())
    assert sha256(dst / "thresholds_fold9.json") == before
    assert set(tm["conditions"]) == set(vm["conditions"])
    for view, e in vm["conditions"].items():
        for pol in ("clean_fold9", "mixed_snr_fold9", "clean_fold9_bp"):
            if pol in e:
                for k in ("far95", "sens_at_thr", "auroc", "ece", "cal_slope"):
                    a, b = e[pol][k]["macro"], tm["conditions"][view][pol][k]["macro"]
                    assert (a is None and b is None) or abs(a - b) < 1e-9, (view, pol, k)
    assert tm["provenance"]["thresholds"].startswith("thresholds_fold9.json (frozen")
    assert set(np.load(dst / "test_preds.npz").files) == set(np.load(src / "val_preds.npz").files)


def test_synthetic_stats_dry_run(tmp_path):
    import pandas as pd
    from experiments.phase6_stats import main
    with pytest.raises(SystemExit):
        main(["--synthetic"])                               # dry run never writes results/tables
    assert main(["--synthetic", "--n-boot", "20", "--only", "confirmatory", "--out", str(tmp_path)]) == 0
    df = pd.read_csv(tmp_path / "phase6_synthetic_confirmatory.csv")
    assert len(df) == 17 and df["p_holm"].notna().all()
    assert (df.groupby("family")["family_size"].first().to_dict()
            == {"F1_H1_architecture": 4, "F2_H2_clean_noninferiority": 1, "F3_H4_threshold_transfer": 6,
                "F4_H5_loss": 6})
    assert (df["p_holm"] >= df["p_raw"] - 1e-12).all()
    meta = json.loads((tmp_path / "phase6_synthetic_meta.json").read_text())
    assert meta["checks"]["fold9_fold10_overlap"] == 0 and meta["synthetic"] is True

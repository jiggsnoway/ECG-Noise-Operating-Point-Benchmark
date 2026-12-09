"""Phase 9B.1 (D-64) and 9B.2 (D-65): blind SQI features, SNR routing, data isolation, Georgia harness, external seal,
and the unchanged Fold-10 audit record. No Fold-10 access; no external data (synthetic WFDB records only)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT_LOG = ROOT / "logs" / "test_unlock_audit.log"
AUDIT_RECORD = ROOT / "docs" / "test_unlock_audit_record.txt"
AUDIT_SHA256 = "318cb9536129f2bbbf197a376e63b52ce535c0faf93dca41061c8c044442e200"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _never_touch_real_external_log(tmp_path, monkeypatch):
    """Belt and braces: no test in this module may write logs/external_eval_audit.log."""
    from src.data import external_seal as es
    real = es.EXTERNAL_AUDIT_LOG
    existed = real.exists()
    monkeypatch.setattr(es, "EXTERNAL_AUDIT_LOG", tmp_path / "redirected_external_audit.log")
    yield
    assert real.exists() == existed


def _ecg_like(n: int = 4, T: int = 1000, fs: float = 100.0, seed: int = 0) -> np.ndarray:
    """Synthetic 12-lead beats: Gaussian QRS/T pulses at ~70 bpm with lead-specific gains (mV)."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / fs
    out = np.zeros((n, 12, T))
    for i in range(n):
        rr = 60.0 / rng.uniform(60, 80)
        beats = np.arange(0.3, T / fs, rr)
        base = sum(1.0 * np.exp(-0.5 * ((t - b) / 0.012) ** 2) + 0.3 * np.exp(-0.5 * ((t - b - 0.25) / 0.04) ** 2)
                   for b in beats)
        out[i] = rng.uniform(0.3, 1.5, size=(12, 1)) * base[None, :] * rng.choice([-1, 1], size=(12, 1))
    return out.astype(np.float32)


# ------------------------------------------------------------------------------------------- SQI features
def test_sqi_features_finite_deterministic_and_scale_invariant():
    from src.sqi.features import FEATURE_NAMES, extract_features
    x = _ecg_like()
    f1, f2 = extract_features(x), extract_features(x.copy())
    assert f1.shape == (4, len(FEATURE_NAMES)) and np.isfinite(f1).all()
    assert np.array_equal(f1, f2)
    assert np.allclose(extract_features(x * 1000.0), f1, atol=1e-4)      # uV vs mV: same features
    x2 = x.copy()
    x2[:, 3] = 0.0                                                       # one flat lead -> still finite
    assert np.isfinite(extract_features(x2)).all()
    assert np.isfinite(extract_features(np.zeros((1, 12, 1000), np.float32))).all()


def test_sqi_features_monotonic_under_added_noise():
    from src.data.noise_injector import mix_at_snr
    from src.sqi.features import FEATURE_NAMES, extract_features
    x = _ecg_like(1)[0]
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(x.shape)
    hf = FEATURE_NAMES.index("logfrac_hf__med")
    vals = [extract_features(x[None])[0, hf]]
    for snr in (24, 12, 6, 0, -6):
        vals.append(extract_features(mix_at_snr(x, noise, snr)[0][None])[0, hf])
    assert all(b > a for a, b in zip(vals, vals[1:])), vals


# ------------------------------------------------------------------------------------------- routing
def test_routing_interp_vs_nearest_and_clamp():
    from src.sqi.routing import LEVELS, route_thresholds
    tgrid = np.tile(np.arange(len(LEVELS), dtype=float)[:, None], (1, 5))   # tau = level index
    snr = np.array([-20.0, -6.0, -3.0, -2.0, 3.0, 29.0, 30.0, 99.0])
    ti = route_thresholds(tgrid, snr, "interp")[:, 0]
    tn = route_thresholds(tgrid, snr, "nearest")[:, 0]
    assert np.allclose(ti, [0, 0, 0.5, 4 / 6, 1.5, 6 - 1 / 6, 6, 6])
    assert np.allclose(tn, [0, 0, 0, 1, 1, 6, 6, 6])
    with pytest.raises(ValueError):
        route_thresholds(tgrid, snr, "cubic")


def test_routing_true_level_reproduces_level_thresholds_and_rates():
    from src.sqi.routing import LEVELS, fit_level_thresholds, rates, route_thresholds
    rng = np.random.default_rng(0)
    y = (rng.random((400, 5)) < 0.3).astype(int)
    probs = {s: np.clip(y * 0.4 + rng.random((400, 5)) * (0.6 + 0.02 * abs(s)), 0, 1) for s in LEVELS}
    tg = fit_level_thresholds(y, probs)
    for k, s in enumerate(LEVELS):
        for mode in ("interp", "nearest"):
            assert np.allclose(route_thresholds(tg, np.full(400, s), mode), tg[k])
        r = rates(y, probs[s], tg[k])
        assert all(r[f"sens_{c}"] >= 0.95 for c in ("NORM", "MI", "STTC", "CD", "HYP"))


def test_patient_folds_disjoint_and_deterministic():
    from src.sqi.routing import patient_folds
    pid = np.repeat(np.arange(300), 2)
    f1, f2 = patient_folds(pid, 5, 42), patient_folds(pid, 5, 42)
    assert np.array_equal(f1, f2) and set(f1) == set(range(5))
    for p in np.unique(pid):
        assert len(set(f1[pid == p])) == 1


# ------------------------------------------------------------------------------------------- data isolation
def test_estimator_training_uses_train_partition_only(monkeypatch):
    import experiments.train_blind_sqi as tb
    seen = []

    def fake(bank, rng, nt, split, length, rho):
        seen.append(split)
        return np.random.default_rng(0).standard_normal((12, length))
    monkeypatch.setattr(tb, "synth_12lead_noise", fake)
    sig = _ecg_like(3)
    pos = {10: 0, 11: 1, 12: 2}
    X, y, rid, var = next(tb.train_examples(sig, pos, [10, 11, 12], bank=None))
    assert set(seen) == {"train"} and len(seen) == 9
    assert np.isfinite(X).all() and (y[var == 0] == 30.0).all() and ((y[var > 0] >= -6) & (y[var > 0] <= 24)).all()


def test_fold9_condition_is_val_split_and_never_test():
    import inspect
    import experiments.train_blind_sqi as tb
    import experiments.eval_blind_sqi_fold9 as ev
    src = inspect.getsource(tb.fold9_condition)
    assert '"val"' in src and '"test"' not in src
    for mod in (tb, ev):
        s = inspect.getsource(mod)
        assert "allow_sealed_test=True" not in s and "--allow-sealed-test" not in s


# ------------------------------------------------------------------------------------------- Georgia harness
def test_resample_and_lead_order():
    from experiments.eval_external_georgia import prepare_waveform
    from src.data.ptbxl import LEADS
    fs, T = 500.0, 6000                                              # 12 s at 500 Hz
    t = np.arange(T) / fs
    names = list(reversed(LEADS))
    sig = np.stack([(k + 1) * np.sin(2 * np.pi * 2.0 * t) for k in range(12)], axis=1) * 1000.0   # uV
    x, st = prepare_waveform(sig, fs, names, ["uV"] * 12)
    assert st == "ok" and x.shape == (12, 1000) and x.dtype == np.float32
    amp = np.abs(x[:, 100:900]).max(axis=1)
    expected = np.array([12 - LEADS.index(l) for l in LEADS], dtype=float)   # reversed names -> gains 12..1
    assert np.allclose(amp, expected, rtol=0.02)                    # mV, reordered, 2 Hz preserved
    ref = np.sin(2 * np.pi * 2.0 * np.arange(1000) / 100.0)
    assert np.corrcoef(x[0, 50:950], ref[50:950])[0, 1] > 0.999
    short, st2 = prepare_waveform(sig[:4000], fs, names, ["mV"] * 12)
    assert short is None and st2 == "short"


def test_snomed_yaml_schema_and_ptbxl_parity():
    from experiments.eval_external_georgia import load_map
    m = load_map()
    supers = {"NORM", "MI", "STTC", "CD", "HYP"}
    assert m["official_tables"]["scored_rows"] == 27 and m["official_tables"]["unscored_rows"] == 84
    assert "physionetchallenges/evaluation-2020" in m["official_tables"]["scored_url"]
    assert not set(m["primary_map"]) & set(m["zero_mapped"])
    assert set(m["sensitivity_broad_sttc"]) <= set(m["zero_mapped"])
    scp = pd.read_csv(ROOT / "data" / "raw" / "ptb-xl" / "scp_statements.csv", index_col=0)
    for code, e in m["primary_map"].items():
        assert isinstance(code, int) and code > 0 and e["superclass"] in supers - {"NORM"}
        assert e["level"] in ("exact", "parent") and e["abbr"] and e["dx"]
        if e["level"] == "exact":
            assert scp.loc[e["ptbxl_scp"], "diagnostic"] == 1
            assert scp.loc[e["ptbxl_scp"], "diagnostic_class"] == e["superclass"]
        else:
            assert e["ptbxl_scp"] is None
    for code, e in m["zero_mapped"].items():
        if e["closest_ptbxl"]:
            assert scp.loc[e["closest_ptbxl"], "diagnostic"] != 1


def test_snomed_label_rules():
    from experiments.eval_external_georgia import labels_from_codes, load_map, parse_dx
    from src.data.ptbxl import SUPERCLASSES
    m = load_map()
    v = lambda *cs: dict(zip(SUPERCLASSES, labels_from_codes(cs, m)))
    assert v(426783006) == {"NORM": 1, "MI": 0, "STTC": 0, "CD": 0, "HYP": 0}            # R3
    assert v(426783006, 164873001)["NORM"] == 0 and v(426783006, 164873001)["HYP"] == 1  # R2/R3
    assert v(713427006) == v(59118001)                                                  # R6
    assert v(164865005, 59118001, 428750005) == {"NORM": 0, "MI": 1, "STTC": 1, "CD": 1, "HYP": 0}
    assert labels_from_codes([164889003], m) is None                                    # AF only: R4
    assert labels_from_codes([426783006, 164934002], m) is None                         # TAb zero-mapped
    assert labels_from_codes([426783006, 164934002], m, broad_sttc=True)[2] == 1        # R5
    assert parse_dx(["Age: 60", "Dx: 426783006,164873001", "Rx: Unknown"]) == [426783006, 164873001]


def test_external_seal_guard(tmp_path):
    from src.data import external_seal as es
    before = _sha(AUDIT_LOG)
    log = tmp_path / "ext.log"
    clean = {"commit": "abc123", "dirty": False}
    with pytest.raises(es.ExternalSealError):
        es.begin_external_session(False, "g", audit_log=log, git=clean)
    with pytest.raises(es.ExternalSealError):
        es.begin_external_session(True, "g", audit_log=log, git={"commit": "abc123", "dirty": True})
    with pytest.raises(es.ExternalSealError):
        es.begin_external_session(True, "g", audit_log=AUDIT_LOG, git=clean)
    assert not log.exists()
    with pytest.raises(es.ExternalSealError):
        es.require_external_access("g")
    try:
        es.begin_external_session(True, "g", context="unit", audit_log=log, git=clean)
        es.require_external_access("g")
        with pytest.raises(es.ExternalSealError):
            es.begin_external_session(True, "g", audit_log=log, git=clean)
    finally:
        es.end_external_session()
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and "commit=abc123" in lines[0] and "dataset=g" in lines[0]
    assert es.EXTERNAL_AUDIT_LOG != es.FOLD10_AUDIT_LOG
    assert _sha(AUDIT_LOG) == before == AUDIT_SHA256


def test_georgia_cli_refusals_happen_before_the_seal(tmp_path):
    from experiments.eval_external_georgia import main
    from src.data.external_seal import ExternalSealError
    for extra in ([], ["--synthetic-test", "--audit-log", str(tmp_path / "a.log")]):
        with pytest.raises(ExternalSealError):            # flag missing -> refuse before locks / data / audit
            main(["--data-dir", str(tmp_path)] + extra)
    with pytest.raises(SystemExit):                       # custom audit log only in synthetic mode
        main(["--data-dir", str(tmp_path), "--allow-external-eval", "--audit-log", str(tmp_path / "a.log")])
    with pytest.raises(SystemExit, match="no WFDB headers"):   # empty data dir -> refuse before the seal
        main(["--data-dir", str(tmp_path), "--allow-external-eval"])
    assert not (tmp_path / "a.log").exists()
    assert _sha(AUDIT_LOG) == AUDIT_SHA256


TABLES_DIR = ROOT / "data" / "external" / "cinc2020_dx_mapping"


def test_official_table_sha256_lock_and_entry_verification(tmp_path):
    import copy
    import shutil
    from experiments.eval_external_georgia import ProtocolLockError, load_map, verify_official_tables
    m = load_map()
    want = m["official_tables"]["official_table_sha256"]
    assert set(want) == {"dx_mapping_scored.csv", "dx_mapping_unscored.csv"}
    assert all(len(v) == 64 for v in want.values())
    assert verify_official_tables(m) == want                       # local official copies match the lock
    d = tmp_path / "tables"
    shutil.copytree(TABLES_DIR, d)
    assert verify_official_tables(m, d) == want
    bad = copy.deepcopy(m)
    bad["official_tables"]["official_table_sha256"] = None
    with pytest.raises(ProtocolLockError):
        verify_official_tables(bad, d)
    bad = copy.deepcopy(m)
    bad["primary_map"][164873001]["dx"] = "left ventricular hypertrophy (edited)"
    with pytest.raises(ProtocolLockError, match="164873001"):
        verify_official_tables(bad, d)
    bad = copy.deepcopy(m)
    bad["primary_map"][999999999] = dict(bad["primary_map"][164873001])
    with pytest.raises(ProtocolLockError, match="999999999"):
        verify_official_tables(bad, d)
    f = d / "dx_mapping_scored.csv"
    f.write_bytes(f.read_bytes().replace(b"270492004", b"270492005"))
    with pytest.raises(ProtocolLockError, match="sha256"):
        verify_official_tables(m, d)


def test_frozen_sqi_artifacts_lock(tmp_path):
    import yaml
    from experiments.eval_external_georgia import FROZEN_LOCK, ProtocolLockError, verify_frozen_artifacts
    lock = yaml.safe_load(FROZEN_LOCK.read_text(encoding="utf-8"))
    meta = json.loads((ROOT / lock["meta_json"]).read_text(encoding="utf-8"))
    assert meta["joblib_sha256"] == lock["sha256"]["results/sqi/blind_sqi_estimator.joblib"]
    assert meta["dirty"] is False and meta["commit"] == lock["estimator_commit"]
    report = (ROOT / "docs" / "PHASE_9B1_REPORT.md").read_text(encoding="utf-8")
    for sha in lock["sha256"].values():
        assert sha in report                                       # full digests recorded in the 9B.1 report
    assert verify_frozen_artifacts() == lock["sha256"]
    lock["sha256"]["results/sqi/fold9_snr_thresholds.json"] = "0" * 64
    p = tmp_path / "lock.yaml"
    p.write_text(yaml.safe_dump(lock), encoding="utf-8")
    with pytest.raises(ProtocolLockError, match="fold9_snr_thresholds"):
        verify_frozen_artifacts(p)


# ------------------------------------------------------------------------------------------- E1-E4 statistics
def test_holm_matches_hand_computation():
    from src.evaluation.phase6 import holm
    assert np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    rng = np.random.default_rng(3)
    for _ in range(20):
        p = rng.random(6) * 0.2
        order = np.argsort(p)
        ref = np.empty(6)
        run = 0.0
        for r, i in enumerate(order):
            run = max(run, (6 - r) * p[i])
            ref[i] = min(1.0, run)
        assert np.allclose(holm(p), ref)


def _synthetic_georgia_outputs(d: Path, n: int = 600, seed: int = 0) -> None:
    """Fake eval_external_georgia outputs for all 36 core runs. Designed so that:
    noise-aware runs separate classes better at -6 dB than clean-trained runs (E1 delta < 0);
    for ResNet18-1D the clean-condition routed thresholds equal the clean-locked ones (E4 delta = 0 -> NI holds);
    for BiMamba-2 they are far lower (more alarms; E4 delta >> 0.02 -> NI fails)."""
    from experiments.phase9b_external_stats import MODELS, SEEDS, run_name
    rng = np.random.default_rng(seed)
    y = (rng.random((n, 5)) < 0.3).astype(np.float32)
    in_primary = np.ones(n, bool)
    in_primary[: n // 10] = False
    y_broad = y.copy()
    y_broad[: n // 10, 2] = 1
    (d / "preds").mkdir(parents=True)
    np.savez_compressed(d / "cohort.npz", names=np.array([f"S{i:05d}" for i in range(n)]), y=y, y_broad=y_broad,
                        in_primary=in_primary, **{f"snr_hat__{c}": np.full(n, s, np.float32)
                                                  for c, s in (("clean", 30), ("mixed_+0dB", 0), ("mixed_-6dB", -6))})
    for m in MODELS:
        for regime in ("clean", "noise_aware"):
            for s in SEEDS:
                r = np.random.default_rng([seed, MODELS.index(m), s, regime == "clean"])
                sep = {"clean": 2.0, "mixed_+0dB": 1.4, "mixed_-6dB": 1.0 if regime == "noise_aware" else 0.4}
                save = {"thr_clean": np.full(5, 0.5)}
                for c, k in sep.items():
                    z = k * (2 * y - 1) + r.standard_normal((n, 5))
                    save[f"probs__{c}"] = (1 / (1 + np.exp(-z))).astype(np.float32)
                    if regime == "noise_aware":
                        t = np.full((n, 5), 0.5 if c == "clean" else 0.45)
                        if c == "clean" and m == "bimamba2":
                            t[:] = 0.2
                        save[f"thr_routed__{c}"] = t
                np.savez_compressed(d / "preds" / f"{run_name(m, regime, s)}.npz", **save)
    (d / "external_metrics.json").write_text(json.dumps({"dataset": "synthetic_test", "cohort": {"n": n}}),
                                             encoding="utf-8")


def test_external_stats_end_to_end_on_synthetic_outputs(tmp_path):
    from experiments import phase9b_external_stats as st
    from src.evaluation.phase6 import holm
    d = tmp_path / "georgia"
    _synthetic_georgia_outputs(d)
    out = tmp_path / "tables"
    assert st.main(["--in-dir", str(d), "--out", str(out), "--n-boot", "300"]) == 0
    conf = pd.read_csv(out / "phase9b2_external_confirmatory.csv")
    assert len(conf) == 17 and conf.family.value_counts().to_dict() == {"E1": 6, "E2": 2, "E3": 3, "E4": 6}
    assert sum(st.FAMILY_SIZES.values()) == 17
    for fam in st.FAMILY_SIZES:
        sub = conf[conf.family == fam]
        assert np.allclose(sub.p_holm.values, holm(sub.p_raw.values), atol=1e-5)   # CSV stores 6 decimals
    e1 = conf[conf.family == "E1"]
    assert (e1.test == "one_sided_less").all() and (e1.delta < 0).all() and e1.reject_h0.all()
    assert (conf[conf.family.isin(["E2", "E3"])].test == "two_sided").all()
    e3 = conf[conf.family == "E3"]
    assert {"sens_a_mean", "sens_b_mean", "delta_sens"} <= set(conf.columns) and e3.sens_a_mean.notna().all()
    e4 = conf[conf.family == "E4"].set_index("architecture")
    assert (e4.margin == 0.02).all() and (e4.test == "one_sided_less").all()
    assert abs(e4.loc["ResNet18-1D", "delta"]) < 1e-12 and bool(e4.loc["ResNet18-1D", "reject_h0"])   # NI holds
    assert e4.loc["ResNet18-1D", "ci_hi"] < 0.02
    assert e4.loc["BiMamba-2", "delta"] > 0.02 and not bool(e4.loc["BiMamba-2", "reject_h0"])        # NI fails
    assert e4.loc["BiMamba-2", "p_raw"] > 0.5
    summ = pd.read_csv(out / "phase9b2_external_summary.csv")
    sens = pd.read_csv(out / "phase9b2_external_sensitivity.csv")
    assert len(summ) == len(sens) == 18
    assert {"oracle_georgia_far_mean", "blind_routed_sens_MI_mean", "cal_alpha_macro_mean", "cal_beta_macro_mean",
            "ece_macro_mean", "mean_p_HYP_mean", "prev_STTC_mean"} <= set(summ.columns)
    assert int(summ.n_mean.iloc[0]) == 540 and int(sens.n_mean.iloc[0]) == 600
    assert sens.prev_STTC_mean.iloc[0] > summ.prev_STTC_mean.iloc[0]
    for f in ("confirmatory", "summary", "sensitivity"):
        assert (out / f"phase9b2_external_{f}.md").read_text(encoding="utf-8").startswith("# Phase 9B.2")
    real = {p.name: p.read_bytes() for p in (ROOT / "results" / "tables").glob("phase9b2_external_*")}
    with pytest.raises(SystemExit, match="results/tables"):        # synthetic outputs never reach results/tables
        st.main(["--in-dir", str(d), "--n-boot", "300"])
    # the real Georgia tables (Phase 9B.2) are left byte-identical by the refused synthetic call
    assert {p.name: p.read_bytes() for p in (ROOT / "results" / "tables").glob("phase9b2_external_*")} == real


SQI_READY = (ROOT / "results" / "sqi" / "blind_sqi_estimator.joblib").exists() and \
    (ROOT / "results" / "sqi" / "fold9_snr_thresholds.json").exists()


@pytest.mark.skipif(not SQI_READY, reason="needs results/sqi artifacts (python -m experiments.train_blind_sqi)")
def test_georgia_harness_end_to_end_on_synthetic_wfdb(tmp_path, monkeypatch):
    import wfdb
    from experiments import eval_external_georgia as eg
    from src.data import external_seal as es
    from src.data.ptbxl import LEADS
    data = tmp_path / "wfdb"
    data.mkdir()
    rng = np.random.default_rng(0)
    dx = ["426783006", "164873001", "426783006,59118001", "164865005,428750005", "164889003",
          "426783006,164934002", "426783006"]                       # 6th: TAb -> R5 only; 7th: short
    for i, d in enumerate(dx):
        T = 5000 if i < 6 else 3000                                  # last record: 6 s -> excluded (short)
        beat = np.repeat(_ecg_like(1, T=T // 5, seed=i)[0], 5, axis=1).T.astype(np.float64)   # (T, 12) ~500 Hz
        sig = beat + 0.01 * rng.standard_normal(beat.shape)
        wfdb.wrsamp(f"E{i:05d}", fs=500, units=["mV"] * 12, sig_name=list(LEADS), p_signal=sig, fmt=["16"] * 12,
                    adc_gain=[1000.0] * 12, baseline=[0] * 12, comments=["Age: 50", "Sex: Male", f"Dx: {d}"],
                    write_dir=str(data))
    monkeypatch.setattr(es, "_git", lambda: {"commit": "synthetic", "dirty": False})
    run = ROOT / "results" / "runs" / "final_tcn_noise_aware_bce_s42"
    log, out = tmp_path / "ext.log", tmp_path / "out"
    rc = eg.main(["--data-dir", str(data), "--allow-external-eval", "--synthetic-test", "--audit-log", str(log),
                  "--out", str(out), "--runs", str(run)])
    assert rc == 0
    res = json.loads((out / "external_metrics.json").read_text(encoding="utf-8"))
    assert res["cohort"] == {"n_headers": 7, "short": 1, "zero_mapped": 1, "bad_leads": 0, "longer_than_10s": 0,
                             "n_included": 4, "n_included_broad_sttc": 5, "zero_mapped_primary_only": 1}
    assert set(res["locks"]) == {"frozen_artifacts"}            # official tables are checked in real mode only
    c = np.load(out / "cohort.npz")
    assert c["in_primary"].tolist() == [True, True, True, True, False] and c["y_broad"][4, 2] == 1
    z = np.load(out / "preds" / f"{run.name}.npz")
    assert z["probs__mixed_-6dB"].shape == (5, 5) and z["thr_routed__mixed_-6dB"].shape == (5, 5)
    assert z["thr_clean"].shape == (5,)
    r = res["runs"][run.name]
    assert set(r) == set(eg.CONDITIONS) and "blind_routed" in r["mixed_-6dB"] and "oracle_georgia" in r["clean"]
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1
    assert _sha(AUDIT_LOG) == AUDIT_SHA256


# ------------------------------------------------------------------------------------------- audit identity
def test_fold10_audit_log_and_record_byte_identical():
    assert _sha(AUDIT_LOG) == AUDIT_SHA256 and _sha(AUDIT_RECORD) == AUDIT_SHA256
    assert len(AUDIT_LOG.read_bytes().splitlines()) == 1


# ------------------------------------------------------------------------------------------- Phase 9B.2 (D-65)
EXT_RECORD = ROOT / "docs" / "external_eval_audit_record.txt"
EXT_LOG = ROOT / "logs" / "external_eval_audit.log"
EXT_SHA256 = "834aceb72f0f495b04989f7124fdcfcb449f84d036c6a19daef4c0661c26f34e"
PROTOCOL_COMMIT = "a9d802c1ac494631e4da066a68ef1779a9b8528c"
TABLES = ROOT / "results" / "tables"


def test_external_audit_record_is_one_clean_entry_at_protocol_commit():
    """The single audited Georgia session: one line at the published protocol commit; the tracked copy is
    byte-identical to logs/ (when present); the Fold-10 audit log is untouched."""
    assert _sha(EXT_RECORD) == EXT_SHA256
    lines = EXT_RECORD.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert f"commit={PROTOCOL_COMMIT}" in lines[0] and "dataset=georgia_g12ec" in lines[0]
    if EXT_LOG.exists():                       # logs/ is git-ignored; a fresh clone only has the tracked copy
        assert EXT_LOG.read_bytes() == EXT_RECORD.read_bytes()
    assert _sha(AUDIT_LOG) == AUDIT_SHA256 and _sha(AUDIT_RECORD) == AUDIT_SHA256


def test_georgia_confirmatory_table_structure():
    from experiments.phase9b_external_stats import BOOT_SEED_9B, FAMILY_SIZES, N_BOOT_9B
    c = pd.read_csv(TABLES / "phase9b2_external_confirmatory.csv")
    assert len(c) == 17 and c.family.value_counts().to_dict() == FAMILY_SIZES
    assert (c.n_boot == N_BOOT_9B).all() and (c.boot_seed == BOOT_SEED_9B).all()
    assert np.allclose(c.delta, c.a_mean - c.b_mean, atol=2e-6)
    assert ((c.p_holm >= c.p_raw - 1e-9) & (c.p_holm <= 1)).all()
    assert (c.reject_h0 == (c.p_holm < 0.05)).all()


def test_georgia_six_model_table_matches_frozen_stats_summary():
    """tab6/fig6 inputs (both regimes) agree exactly with the locked stats script's noise-aware summary."""
    six = pd.read_csv(TABLES / "phase9b2_external_6models.csv")
    summ = pd.read_csv(TABLES / "phase9b2_external_summary.csv")
    assert len(six) == 6 * 2 * 3 and (six.n_seeds == 3).all()
    assert six[six.regime == "clean"].blind_routed_far_mean.isna().all()
    m = six[six.regime == "noise_aware"].merge(summ, on=["model", "condition"], suffixes=("", "_s"))
    assert len(m) == 18
    for col in ("clean_locked_far_mean", "clean_locked_far_sd", "blind_routed_far_mean", "oracle_georgia_far_mean",
                "auroc_macro_mean", "clean_locked_sens_macro_mean", "blind_routed_sens_macro_mean"):
        assert np.allclose(m[col], m[col + "_s"], atol=1e-6), col
    conf = pd.read_csv(TABLES / "phase9b2_external_confirmatory.csv").set_index("test_id")
    na6 = six[(six.regime == "noise_aware") & (six.condition == "mixed_-6dB")].set_index("model")
    assert abs(conf.loc["E2_far", "a_mean"] - na6.loc["bimamba2", "clean_locked_far_mean"]) < 1e-6


def test_georgia_cohort_accounting_is_consistent():
    coh = pd.read_csv(TABLES / "phase9b2_external_cohort.csv").set_index("key")["value"]
    n = {k: int(float(coh[k])) for k in ("n_headers", "short", "zero_mapped", "bad_leads", "n_included",
                                         "n_included_broad_sttc", "zero_mapped_primary_only")}
    assert n["n_headers"] == 10344
    assert n["n_headers"] - n["short"] - n["zero_mapped"] - n["bad_leads"] == n["n_included_broad_sttc"]
    assert n["n_included_broad_sttc"] - n["zero_mapped_primary_only"] == n["n_included"]
    assert coh["commit"] == PROTOCOL_COMMIT and coh["dataset"] == "georgia_g12ec"
    pos = sum(int(float(coh[f"n_pos_{c}"])) for c in ("NORM", "MI", "STTC", "CD", "HYP"))
    assert abs(pos / n["n_included"] - float(coh["n_labels_per_record_mean"])) < 1e-6


def test_tab6_cells_match_six_model_csv():
    from experiments.generate_phase7_artifacts import pm
    t = (TABLES / "latex" / "tab6_external_georgia.tex").read_text(encoding="utf-8")
    six = pd.read_csv(TABLES / "phase9b2_external_6models.csv")
    r = six[(six.model == "bimamba2") & (six.regime == "noise_aware") & (six.condition == "mixed_-6dB")].iloc[0]
    row = next(l for l in t.splitlines() if l.startswith("BiMamba-2 & NA"))
    for a, b in (("clean_locked_far_mean", "clean_locked_far_sd"), ("blind_routed_far_mean", "blind_routed_far_sd"),
                 ("oracle_georgia_far_mean", "oracle_georgia_far_sd")):
        assert pm(r[a], r[b]) in row
    assert row.count("&") == 12 and "tab:georgia" in t and "8064" in t


def test_fig6_and_tab6_are_separate_from_fold10_artifacts():
    import experiments.generate_phase7_artifacts as g
    assert len(g.FIGURES) == 5 and len(g.TEX) == 5           # Fold-10 artifact lists unchanged
    assert g.FIGURES_9B == ("fig6_external_georgia",) and g.TEX_9B == ("tab6_external_georgia",)
    for ext in ("pdf", "png"):
        assert (ROOT / "results" / "figures" / f"fig6_external_georgia.{ext}").stat().st_size > 10_000
    src = Path(g.__file__).read_text(encoding="utf-8")
    load_body = src.split("def load() ->", 1)[1].split("\ndef ", 1)[0]
    assert "phase9b2" not in load_body                         # fig1-fig5 / tab1-tab5 never read Georgia tables


def test_georgia_descriptive_tables_regenerate(tmp_path):
    """Re-derive the 6-model and cohort tables from the saved run outputs (git-ignored; present locally)."""
    from experiments import phase9b_external_tables as pt
    if not (pt.IN_DIR / "external_metrics.json").exists():
        pytest.skip("results/external/georgia not present (fresh clone)")
    pt.main(["--in-dir", str(pt.IN_DIR), "--out", str(tmp_path)])
    a = pd.read_csv(tmp_path / "phase9b2_external_6models.csv")
    b = pd.read_csv(TABLES / "phase9b2_external_6models.csv")
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-6)
    ca = pd.read_csv(tmp_path / "phase9b2_external_cohort.csv").set_index("key")["value"]
    cb = pd.read_csv(TABLES / "phase9b2_external_cohort.csv").set_index("key")["value"]
    shared = [k for k in cb.index if k != "peak_gpu_memory_used_mib_nvidia_smi"]
    assert (ca[shared].astype(str) == cb[shared].astype(str)).all()

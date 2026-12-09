"""Phase 9B.1 (draft D-64): blind SQI features, SNR routing, data isolation, Georgia harness, external seal,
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


def test_georgia_cli_refuses_without_flag_or_verified_tables(tmp_path):
    from experiments.eval_external_georgia import main
    from src.data.external_seal import ExternalSealError
    with pytest.raises(SystemExit):                       # real mode: table hash still null -> refuse
        main(["--data-dir", str(tmp_path), "--allow-external-eval"])
    with pytest.raises(ExternalSealError):                # flag missing -> refuse before any data access
        main(["--data-dir", str(tmp_path), "--synthetic-test", "--audit-log", str(tmp_path / "a.log")])
    with pytest.raises(SystemExit):                       # custom audit log only in synthetic mode
        main(["--data-dir", str(tmp_path), "--allow-external-eval", "--audit-log", str(tmp_path / "a.log")])
    assert _sha(AUDIT_LOG) == AUDIT_SHA256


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
    dx = ["426783006", "164873001", "426783006,59118001", "164865005,428750005", "164889003", "426783006"]
    for i, d in enumerate(dx):
        T = 5000 if i < 5 else 3000                                  # last record: 6 s -> excluded (short)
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
    assert res["cohort"] == {"n_headers": 6, "short": 1, "zero_mapped": 1, "bad_leads": 0, "longer_than_10s": 0,
                             "n_included": 4}
    r = res["runs"][run.name]
    assert set(r) == set(eg.CONDITIONS) and "blind_routed" in r["mixed_-6dB"] and "oracle_georgia" in r["clean"]
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1
    assert _sha(AUDIT_LOG) == AUDIT_SHA256


# ------------------------------------------------------------------------------------------- audit identity
def test_fold10_audit_log_and_record_byte_identical():
    assert _sha(AUDIT_LOG) == AUDIT_SHA256 and _sha(AUDIT_RECORD) == AUDIT_SHA256
    assert len(AUDIT_LOG.read_bytes().splitlines()) == 1

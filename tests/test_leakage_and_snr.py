"""Phase 1 leakage and SNR verification tests.

1. Zero patient_id overlap across folds 1-8 / 9 / 10.
2. Zero temporal overlap (and >= 30 s guard) between NSTDB train / val / test partitions.
3. Einthoven / Goldberger consistency of synthesized 12-lead noise.
4. Realized SNR within 0.01 dB of target for every grid level.
Plus: dataset pairing, deterministic eval noise, resampler anti-aliasing.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.data.noise_injector import (FS_NSTDB, FS_TARGET, GUARD_S, NOISE_TYPES, PARTITION_FILE,
                                     SNR_GRID_DB, NoiseBank, compute_partitions, condition_seed,
                                     electrodes_to_leads, mix_at_snr, realized_snr_db,
                                     resample_partition, synth_12lead_noise)
from src.data.ptbxl import PTBXL_DIR, SPLIT_FOLDS, load_metadata, load_scp_statements, superclass_labels

HAVE_PTBXL = (PTBXL_DIR / "ptbxl_database.csv").exists()
needs_ptbxl = pytest.mark.skipif(not HAVE_PTBXL, reason="PTB-XL not downloaded")


@pytest.fixture(scope="module")
def bank() -> NoiseBank:
    return NoiseBank.load()


@pytest.fixture(scope="module")
def meta():
    return load_metadata()


# ------------------------------------------------------------------ 1. patient disjointness
@needs_ptbxl
def test_patient_disjoint_folds(meta):
    pats = {s: set(meta.loc[meta["strat_fold"].isin(f), "patient_id"]) for s, f in SPLIT_FOLDS.items()}
    assert len(pats["train"] & pats["val"]) == 0
    assert len(pats["train"] & pats["test"]) == 0
    assert len(pats["val"] & pats["test"]) == 0
    assert sum(meta["strat_fold"].isin(f).sum() for f in SPLIT_FOLDS.values()) == len(meta)


@needs_ptbxl
def test_record_count(meta):
    assert len(meta) == 21799


# ------------------------------------------------------------------ 2. noise partitions
def test_partition_file_disjoint_with_guard():
    info = json.loads(PARTITION_FILE.read_text()) if PARTITION_FILE.exists() else None
    if info is None:
        pytest.skip("partition file not written yet")
    for nt in NOISE_TYPES:
        p = info["records"][nt]["partitions"]
        fs = info["records"][nt]["fs"]
        (a0, b0), (a1, b1), (a2, b2) = p["train"], p["val"], p["test"]
        assert a0 == 0 and b2 == info["records"][nt]["n_samples"]
        assert b0 <= a1 and b1 <= a2, "partitions overlap"
        assert a1 - b0 >= GUARD_S * fs and a2 - b1 >= GUARD_S * fs, "guard gap too small"
        idx = [set(range(a, b)) for a, b in (p["train"], p["val"], p["test"])]
        assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])


def test_compute_partitions_fractions():
    p = compute_partitions(650000, FS_NSTDB)
    assert p["train"] == (0, 455000)
    assert p["val"] == (455000 + 10800, 552500)
    assert p["test"] == (552500 + 10800, 650000)


def test_bank_partitions_do_not_share_samples(bank):
    """Resampled partitions must contain no identical 1 s windows across splits (sanity check that
    the bank really holds different time ranges)."""
    for nt in NOISE_TYPES:
        tr, va, te = (bank.data[nt][s][:, 0] for s in ("train", "val", "test"))
        w = FS_TARGET
        sig = lambda a: {np.round(a[i:i + w], 3).tobytes() for i in range(0, len(a) - w, w)}
        s_tr, s_va, s_te = sig(tr), sig(va), sig(te)
        assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)


def test_bank_lengths(bank):
    for nt in NOISE_TYPES:
        for s, (a, b) in bank.partitions["records"][nt]["partitions"].items():
            expected = int(np.ceil((b - a) * 5 / 18)) - 2 * FS_TARGET
            assert abs(bank.data[nt][s].shape[0] - expected) <= 1


# ------------------------------------------------------------------ 3. lead algebra
@pytest.mark.parametrize("noise_type", list(NOISE_TYPES) + ["mixed"])
@pytest.mark.parametrize("rho", [0.0, 0.5])
def test_einthoven_goldberger(bank, noise_type, rho):
    rng = np.random.default_rng(123)
    for _ in range(20):
        n = synth_12lead_noise(bank, rng, noise_type, "test", 1000, rho)
        I, II, III, aVR, aVL, aVF = n[:6]
        assert np.max(np.abs(III - (II - I))) < 1e-5
        assert np.max(np.abs(aVR + aVL + aVF)) < 1e-5


def test_projection_matches_definitions():
    rng = np.random.default_rng(0)
    e = rng.standard_normal((9, 50))
    L = electrodes_to_leads(e)
    ra, la, ll = e[0], e[1], e[2]
    np.testing.assert_allclose(L[0], la - ra)
    np.testing.assert_allclose(L[1], ll - ra)
    np.testing.assert_allclose(L[3], ra - (la + ll) / 2)
    np.testing.assert_allclose(L[6], e[3] - (ra + la + ll) / 3)


# ------------------------------------------------------------------ 4. SNR accuracy
@pytest.mark.parametrize("snr", SNR_GRID_DB)
@pytest.mark.parametrize("noise_type", list(NOISE_TYPES) + ["mixed"])
def test_realized_snr_synthetic_clean(bank, snr, noise_type):
    rng = np.random.default_rng(7)
    t = np.arange(1000) / 100.0
    clean = np.stack([np.sin(2 * np.pi * 1.2 * t * (k + 1)) * (0.5 + 0.1 * k) + 0.3 for k in range(12)]).astype(np.float32)
    n = synth_12lead_noise(bank, rng, noise_type, "val", 1000)
    noisy, _ = mix_at_snr(clean, n, snr)
    assert abs(realized_snr_db(clean, noisy) - snr) < 0.01


@needs_ptbxl
@pytest.mark.parametrize("snr", SNR_GRID_DB)
def test_realized_snr_real_ptbxl(bank, snr):
    from src.data.ptbxl import load_signal_cache
    try:
        x, _ = load_signal_cache()
    except FileNotFoundError:
        pytest.skip("signal cache not built")
    rng = np.random.default_rng(11)
    for i in rng.choice(len(x), 25, replace=False):
        clean = np.asarray(x[i])
        for nt in list(NOISE_TYPES) + ["mixed"]:
            n = synth_12lead_noise(bank, rng, nt, "test", 1000)
            noisy, _ = mix_at_snr(clean, n, snr)
            assert abs(realized_snr_db(clean, noisy) - snr) < 0.01


# ------------------------------------------------------------------ dataset pairing & determinism
@needs_ptbxl
def test_dataset_split_pairing_and_determinism(bank, meta):
    """Pairing + determinism checked on Fold 9 (and train). Fold 10 stays sealed (Phase 2 guard):
    constructing the test split without --allow-sealed-test must raise."""
    from src.data.dataset import PTBXLNoiseDataset
    from src.data.ptbxl import load_signal_cache
    from src.data.seal import SealedTestError
    try:
        x, ids = load_signal_cache()
    except FileNotFoundError:
        pytest.skip("signal cache not built")
    y = superclass_labels(meta, load_scp_statements())
    ds_val = PTBXLNoiseDataset(x, ids, meta, y, "val", bank, "em", 0.0)
    ds_tr = PTBXLNoiseDataset(x, ids, meta, y, "train", bank, train_noise_prob=1.0)
    assert ds_val.noise_split == "val" and ds_tr.noise_split == "train"
    assert set(meta.loc[ds_val.ids, "strat_fold"]) == {9}
    assert set(meta.loc[ds_tr.ids, "strat_fold"]) <= set(range(1, 9))
    with pytest.raises(SealedTestError):
        PTBXLNoiseDataset(x, ids, meta, y, "test", bank, "em", 0.0)
    a1, _ = ds_val[3]
    a2, _ = PTBXLNoiseDataset(x, ids, meta, y, "val", bank, "em", 0.0)[3]
    assert np.array_equal(a1.numpy(), a2.numpy()), "eval noise not deterministic"
    b, _ = PTBXLNoiseDataset(x, ids, meta, y, "val", bank, "em", 6.0)[3]
    assert not np.array_equal(a1.numpy(), b.numpy())
    assert condition_seed(1, "em", 0.0) != condition_seed(1, "ma", 0.0)


# ------------------------------------------------------------------ anti-aliasing
def test_resampler_suppresses_70hz():
    t = np.arange(36000) / FS_NSTDB
    tone = np.sin(2 * np.pi * 70.0 * t)[:, None]
    ref = np.sin(2 * np.pi * 10.0 * t)[:, None]
    out_tone = resample_partition(tone)
    out_ref = resample_partition(ref)
    atten_db = 20 * np.log10(np.std(out_ref) / np.std(out_tone))
    assert atten_db >= 40.0, f"only {atten_db:.1f} dB suppression"

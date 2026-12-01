import numpy as np
import pytest

from src.data.filters import bandpass_notch


def test_bandpass_removes_baseline_and_keeps_qrs_band():
    fs = 100
    t = np.arange(1000) / fs
    drift = np.sin(2 * np.pi * 0.1 * t)
    sig = np.sin(2 * np.pi * 10 * t)
    y = bandpass_notch(np.stack([drift, sig]), fs)
    assert np.std(y[0]) < 0.05
    assert abs(np.std(y[1]) - np.std(sig)) < 0.02


def test_notch_at_nyquist_rejected():
    with pytest.raises(ValueError):
        bandpass_notch(np.zeros((1, 1000)), 100, notch_hz=50.0)

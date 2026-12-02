"""Classical zero-phase preprocessing: 4th-order Butterworth band-pass, 0.5-40 Hz at fs = 100 Hz.

Applied per record and per lead (along the last axis) AFTER noise mixing and BEFORE z-scoring,
only when the `bandpass` flag is on; cached raw arrays are never modified.

At 100 Hz the Nyquist frequency is 50 Hz, so a 50 Hz mains notch is not possible; the notch is
reserved for the Phase 7 500 Hz check (decision D-16). `notch_hz` is validated against Nyquist.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

BANDPASS_LOW_HZ = 0.5
BANDPASS_HIGH_HZ = 40.0
BANDPASS_ORDER = 4


@lru_cache(maxsize=8)
def _sos(fs: float, low: float, high: float, order: int) -> np.ndarray:
    nyq = fs / 2.0
    if not 0 < low < high < nyq:
        raise ValueError(f"band {low}-{high} Hz invalid for fs={fs}")
    return butter(order, [low / nyq, high / nyq], btype="band", output="sos")


def bandpass(x: np.ndarray, fs: float = 100.0, low: float = BANDPASS_LOW_HZ, high: float = BANDPASS_HIGH_HZ,
             order: int = BANDPASS_ORDER) -> np.ndarray:
    """Zero-phase band-pass along the last axis; returns a new float32 array (input untouched)."""
    y = sosfiltfilt(_sos(float(fs), float(low), float(high), int(order)), np.asarray(x, dtype=np.float64), axis=-1)
    return y.astype(np.float32)


def bandpass_notch(x: np.ndarray, fs: float, low: float = BANDPASS_LOW_HZ, high: float = BANDPASS_HIGH_HZ,
                   order: int = BANDPASS_ORDER, notch_hz: float | None = None, notch_q: float = 30.0) -> np.ndarray:
    y = bandpass(x, fs, low, high, order).astype(np.float64)
    if notch_hz is not None:
        nyq = fs / 2.0
        if not 0 < notch_hz < nyq:
            raise ValueError(f"notch {notch_hz} Hz not below Nyquist {nyq} Hz")
        b, a = iirnotch(notch_hz, notch_q, fs=fs)
        y = filtfilt(b, a, y, axis=-1)
    return y.astype(np.float32)

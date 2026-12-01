"""Classical zero-phase preprocessing for the band-pass + notch ablation (applied AFTER noise mixing).

Note for 100 Hz data: Nyquist is 50 Hz, so a 50 Hz mains notch cannot be applied (the frequency is
at Nyquist and any mains content was already removed or aliased by the dataset's own
downsampling). A notch is only meaningful at 500 Hz, or for 60 Hz mains which aliases to 40 Hz at
100 Hz sampling. `notch_hz` is therefore validated against Nyquist.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt


def bandpass_notch(x: np.ndarray, fs: float, low: float = 0.5, high: float = 40.0, order: int = 4,
                   notch_hz: float | None = None, notch_q: float = 30.0) -> np.ndarray:
    """Zero-phase Butterworth band-pass (+ optional notch) along the last axis."""
    nyq = fs / 2.0
    if not 0 < low < high < nyq:
        raise ValueError(f"band {low}-{high} Hz invalid for fs={fs}")
    sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    y = sosfiltfilt(sos, x, axis=-1)
    if notch_hz is not None:
        if not 0 < notch_hz < nyq:
            raise ValueError(f"notch {notch_hz} Hz not below Nyquist {nyq} Hz")
        b, a = iirnotch(notch_hz, notch_q, fs=fs)
        y = filtfilt(b, a, y, axis=-1)
    return y.astype(np.float32)

"""Reference-free 12-lead signal-quality features (Phase 9B.1).

Input: the RECEIVED waveform only, x of shape (N, 12, T) at 100 Hz (any amplitude unit). No clean reference.
Every feature is scale-invariant (ratios, normalised moments, fractions), so a different ADC gain or unit
(e.g. an external cohort) does not shift the features.

Per lead (computed after per-lead mean removal), then aggregated over the 12 leads by median, IQR, min and max:
  spectral band fractions (log10): <0.5 Hz (baseline wander), 0.5-5, 5-15 (QRS), 0.5-40 (diagnostic),
    25-50 (high-frequency muscle / electrode motion), 40-50 Hz; normalised spectral entropy;
    log10 power ratio 25-50 Hz / 5-15 Hz
  roughness: log10 RMS(first difference)/SD, log10 RMS(second difference)/SD, log10 line length/(T*SD),
    MAD(first difference)/RMS(first difference)
  shape: excess kurtosis, skewness, log10 peak-to-peak/SD
  rhythm: maximum normalised autocorrelation at lags 0.3-2.0 s (beat periodicity)
  artefacts: flatline fraction (|diff| < 1e-3 SD), saturation fraction (samples at the lead's max or min)
"""
from __future__ import annotations

import numpy as np

FS = 100.0
EPS = 1e-12
BANDS = {"lf": (0.0, 0.5), "low": (0.5, 5.0), "qrs": (5.0, 15.0), "diag": (0.5, 40.0), "hf": (25.0, 50.01),
         "vhf": (40.0, 50.01)}
PER_LEAD = ([f"logfrac_{b}" for b in BANDS] + ["spec_entropy", "log_hf_qrs", "log_d1", "log_d2", "log_linelen",
            "mad_d1", "kurtosis", "skewness", "log_p2p", "autocorr_max", "flat_frac", "sat_frac"])
AGGS = ("med", "iqr", "min", "max")
FEATURE_NAMES = [f"{f}__{a}" for f in PER_LEAD for a in AGGS]
LAG_MIN, LAG_MAX = 0.3, 2.0     # seconds (30-200 bpm)


def _per_lead(x: np.ndarray, fs: float = FS) -> np.ndarray:
    """x: (n, 12, T) float -> (n, 12, len(PER_LEAD))."""
    x = np.asarray(x, dtype=np.float64)
    n, L, T = x.shape
    x = x - x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1)
    sd_safe = np.maximum(sd, EPS)
    spec = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    freq = np.fft.rfftfreq(T, d=1.0 / fs)
    spec[..., 0] = 0.0                                   # mean removed; drop DC bin
    total = spec.sum(axis=-1) + EPS
    feats = []
    band_p = {}
    for b, (lo, hi) in BANDS.items():
        m = (freq > 0) & (freq >= lo) & (freq < hi)
        band_p[b] = spec[..., m].sum(axis=-1)
        feats.append(np.log10(band_p[b] / total + 1e-8))
    pn = spec[..., 1:] / total[..., None]
    ent = -(pn * np.log(pn + EPS)).sum(axis=-1) / np.log(pn.shape[-1])
    feats.append(ent)
    feats.append(np.log10((band_p["hf"] + 1e-8 * total) / (band_p["qrs"] + 1e-8 * total)))
    d1 = np.diff(x, axis=-1)
    d2 = np.diff(d1, axis=-1)
    rms_d1 = np.sqrt((d1 ** 2).mean(axis=-1))
    feats.append(np.log10(rms_d1 / sd_safe + 1e-8))
    feats.append(np.log10(np.sqrt((d2 ** 2).mean(axis=-1)) / sd_safe + 1e-8))
    feats.append(np.log10(np.abs(d1).sum(axis=-1) / (T * sd_safe) + 1e-8))
    mad_d1 = np.median(np.abs(d1 - np.median(d1, axis=-1, keepdims=True)), axis=-1)
    feats.append(mad_d1 / np.maximum(rms_d1, EPS))
    z = x / sd_safe[..., None]
    feats.append((z ** 4).mean(axis=-1) - 3.0)
    feats.append((z ** 3).mean(axis=-1))
    feats.append(np.log10((x.max(axis=-1) - x.min(axis=-1)) / sd_safe + 1e-8))
    # beat periodicity: normalised autocorrelation via zero-padded FFT
    nfft = 1 << int(np.ceil(np.log2(2 * T)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, n=nfft, axis=-1)) ** 2, n=nfft, axis=-1)[..., :T]
    ac = ac / np.maximum(ac[..., :1], EPS)
    a, b = int(LAG_MIN * fs), int(LAG_MAX * fs)
    feats.append(ac[..., a:b + 1].max(axis=-1))
    feats.append((np.abs(d1) < 1e-3 * sd_safe[..., None]).mean(axis=-1))
    mx, mn = x.max(axis=-1, keepdims=True), x.min(axis=-1, keepdims=True)
    tol = 1e-6 * np.maximum(mx - mn, EPS)
    feats.append(((np.abs(x - mx) <= tol) | (np.abs(x - mn) <= tol)).mean(axis=-1))
    out = np.stack(feats, axis=-1)
    flat = sd < 1e-9                                      # an all-constant lead carries no information
    if flat.any():
        out[flat] = np.nan
    return out


def extract_features(x: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """(N, 12, T) received waveforms -> (N, len(FEATURE_NAMES)) float32. Constant leads are ignored in the
    cross-lead aggregation; a record with all leads constant gets the flatline/saturation extremes."""
    x = np.asarray(x)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or x.shape[1] != 12:
        raise ValueError(f"expected (N, 12, T), got {x.shape}")
    out = np.empty((x.shape[0], len(FEATURE_NAMES)), dtype=np.float32)
    for s in range(0, x.shape[0], chunk):
        f = _per_lead(x[s:s + chunk])                      # (n, 12, F)
        allflat = np.isnan(f).all(axis=(1, 2))
        if allflat.any():
            f[allflat] = 0.0
            f[allflat, :, PER_LEAD.index("flat_frac")] = 1.0
            f[allflat, :, PER_LEAD.index("sat_frac")] = 1.0
        q25, q50, q75 = np.nanpercentile(f, [25, 50, 75], axis=1)
        agg = np.stack([q50, q75 - q25, np.nanmin(f, axis=1), np.nanmax(f, axis=1)], axis=-1)  # (n, F, 4)
        out[s:s + chunk] = agg.reshape(agg.shape[0], -1).astype(np.float32)
    return out

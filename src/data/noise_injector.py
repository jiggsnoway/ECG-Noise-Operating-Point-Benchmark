"""Leak-free, physically consistent NSTDB noise injection for 12-lead ECG.

Pipeline (see docs/signal_processing_protocol.md):
  1. Temporal partition of each 360 Hz NSTDB record into train / val / test with 30 s guard
     gaps, BEFORE resampling.
  2. Each partition resampled independently 360 -> 100 Hz (polyphase, up=5, down=18,
     Kaiser window), edges trimmed by 1 s.
  3. Nine electrode-level segments (RA, LA, LL, V1..V6) drawn from one partition and projected
     into the 12 standard leads (Einthoven, Goldberger, Wilson central terminal).
  4. One scalar gain per 12-lead record so that 10*log10(P_signal / P_noise) == target SNR,
     with powers averaged over all 12 leads and the clean signal mean-removed per lead.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
NSTDB_DIR = ROOT / "data" / "raw" / "nstdb"
PARTITION_FILE = ROOT / "data" / "splits" / "nstdb_partitions.json"

NOISE_TYPES = ("bw", "ma", "em")
SPLITS = ("train", "val", "test")
SNR_GRID_DB = (-6.0, 0.0, 6.0, 12.0, 18.0, 24.0)

FS_NSTDB = 360
FS_TARGET = 100
UP, DOWN = 5, 18  # 360 * 5 / 18 = 100
KAISER_BETA = 5.0
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
GUARD_S = 30.0
EDGE_TRIM_S = 1.0

ELECTRODES = ("RA", "LA", "LL", "V1", "V2", "V3", "V4", "V5", "V6")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


# ----------------------------------------------------------------------------- partitions
def compute_partitions(n_samples: int, fs: int = FS_NSTDB) -> dict[str, tuple[int, int]]:
    """Half-open [start, end) sample ranges at the ORIGINAL sampling rate."""
    guard = int(round(GUARD_S * fs))
    train_end = int(np.floor(TRAIN_FRAC * n_samples))
    val_end = int(np.floor((TRAIN_FRAC + VAL_FRAC) * n_samples))
    parts = {
        "train": (0, train_end),
        "val": (train_end + guard, val_end),
        "test": (val_end + guard, n_samples),
    }
    for s, (a, b) in parts.items():
        if b <= a:
            raise ValueError(f"empty partition {s}")
    return parts


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_partition_file(nstdb_dir: Path = NSTDB_DIR, out: Path = PARTITION_FILE) -> dict:
    import wfdb

    info = {"fs_original": FS_NSTDB, "guard_s": GUARD_S, "train_frac": TRAIN_FRAC,
            "val_frac": VAL_FRAC, "records": {}}
    for nt in NOISE_TYPES:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="rdheader is deprecated", category=DeprecationWarning)
            hdr = wfdb.rdheader(str(nstdb_dir / nt))
        info["records"][nt] = {
            "n_samples": int(hdr.sig_len),
            "fs": int(hdr.fs),
            "n_channels": int(hdr.n_sig),
            "dat_sha256": _sha256(nstdb_dir / f"{nt}.dat"),
            "partitions": compute_partitions(int(hdr.sig_len), int(hdr.fs)),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2))
    return info


# ----------------------------------------------------------------------------- resampling
def resample_partition(x: np.ndarray) -> np.ndarray:
    """x: (T, C) at 360 Hz -> (T', C) at 100 Hz, edges trimmed. Mean removed per channel first
    so the FIR does not ring on a DC step at the segment boundary."""
    x = x.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = resample_poly(x, UP, DOWN, axis=0, window=("kaiser", KAISER_BETA))
    trim = int(round(EDGE_TRIM_S * FS_TARGET))
    return y[trim:-trim].astype(np.float32)


# ----------------------------------------------------------------------------- noise bank
@dataclass
class NoiseBank:
    """data[noise_type][split] -> float32 array (T, 2) at 100 Hz."""
    data: dict[str, dict[str, np.ndarray]]
    partitions: dict

    @classmethod
    def load(cls, nstdb_dir: Path = NSTDB_DIR, partition_file: Path = PARTITION_FILE) -> "NoiseBank":
        import wfdb

        if not partition_file.exists():
            write_partition_file(nstdb_dir, partition_file)
        parts = json.loads(partition_file.read_text())
        data: dict[str, dict[str, np.ndarray]] = {}
        for nt in NOISE_TYPES:
            rec_info = parts["records"][nt]
            if _sha256(nstdb_dir / f"{nt}.dat") != rec_info["dat_sha256"]:
                raise RuntimeError(f"{nt}.dat hash differs from partition file")
            # Gain is 0 in the NSTDB noise headers (uncalibrated) -> use raw ADC units.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="rdrecord is deprecated", category=DeprecationWarning)
                rec = wfdb.rdrecord(str(nstdb_dir / nt), physical=False)
            raw = rec.d_signal.astype(np.float32)
            data[nt] = {}
            for split in SPLITS:
                a, b = rec_info["partitions"][split]
                data[nt][split] = resample_partition(raw[a:b])
        return cls(data=data, partitions=parts)

    def segment(self, rng: np.random.Generator, noise_type: str, split: str, length: int) -> np.ndarray:
        """One mean-removed segment (length,) from a random channel and offset of one partition."""
        src = self.data[noise_type][split]
        ch = int(rng.integers(src.shape[1]))
        start = int(rng.integers(0, src.shape[0] - length + 1))
        seg = src[start:start + length, ch].astype(np.float64)
        return seg - seg.mean()


# ----------------------------------------------------------------------------- lead projection
def electrodes_to_leads(e: np.ndarray) -> np.ndarray:
    """e: (..., 9, T) in ELECTRODES order -> (..., 12, T) in LEADS order."""
    ra, la, ll = e[..., 0, :], e[..., 1, :], e[..., 2, :]
    v = e[..., 3:9, :]
    wct = (ra + la + ll) / 3.0
    limb = np.stack([
        la - ra,                 # I
        ll - ra,                 # II
        ll - la,                 # III
        ra - (la + ll) / 2.0,    # aVR
        la - (ra + ll) / 2.0,    # aVL
        ll - (ra + la) / 2.0,    # aVF
    ], axis=-2)
    prec = v - wct[..., None, :]
    return np.concatenate([limb, prec], axis=-2)


def synth_12lead_noise(bank: NoiseBank, rng: np.random.Generator, noise_type: str, split: str,
                       length: int = 1000, rho: float = 0.0) -> np.ndarray:
    """12-lead noise (12, length). noise_type in NOISE_TYPES or 'mixed' (equal-power bw+ma+em).

    rho > 0 adds a shared component to all electrodes: e_k = sqrt(1-rho) u_k + sqrt(rho) s.
    """
    if noise_type == "mixed":
        parts = []
        for nt in NOISE_TYPES:
            n = synth_12lead_noise(bank, rng, nt, split, length, rho)
            parts.append(n / np.sqrt(np.mean(n ** 2) + 1e-12))
        return np.sum(parts, axis=0)
    e = np.stack([bank.segment(rng, noise_type, split, length) for _ in ELECTRODES])
    e = e / (e.std(axis=1, keepdims=True) + 1e-12)  # equalise electrode source power
    if rho > 0:
        s = bank.segment(rng, noise_type, split, length)
        s = s / (s.std() + 1e-12)
        e = np.sqrt(1 - rho) * e + np.sqrt(rho) * s[None, :]
    return electrodes_to_leads(e)


# ----------------------------------------------------------------------------- SNR
def signal_power(x: np.ndarray) -> float:
    """Mean power over all leads and samples after per-lead mean removal. x: (12, T)."""
    xc = x - x.mean(axis=-1, keepdims=True)
    return float(np.mean(xc.astype(np.float64) ** 2))


def realized_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    n = (noisy.astype(np.float64) - clean.astype(np.float64))
    return 10.0 * np.log10(signal_power(clean) / float(np.mean(n ** 2)))


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> tuple[np.ndarray, float]:
    """Return (clean + a*noise, a) with a single scalar gain over all 12 leads."""
    p_x = signal_power(clean)
    p_n = float(np.mean(noise.astype(np.float64) ** 2))
    if p_x <= 0 or p_n <= 0:
        raise ValueError("zero signal or noise power")
    a = np.sqrt(p_x / (p_n * 10.0 ** (snr_db / 10.0)))
    noisy = clean.astype(np.float64) + a * noise.astype(np.float64)
    return noisy.astype(np.float32), float(a)


# ----------------------------------------------------------------------------- deterministic seeding
def condition_seed(record_id: int, noise_type: str, snr_db: float, base_seed: int = 0) -> int:
    key = f"{int(record_id)}|{noise_type}|{float(snr_db):.3f}|{int(base_seed)}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")

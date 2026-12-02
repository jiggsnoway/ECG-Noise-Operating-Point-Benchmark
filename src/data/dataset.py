"""PyTorch dataset: PTB-XL 100 Hz + leak-free NSTDB noise.

- train split: on-the-fly noise from the TRAIN noise partition (random type / SNR).
- val / test splits: one fixed condition per dataset instance. `snr_db` is either a float or the
  string "cycle" (record i gets SNR_GRID_DB[i % 6], i = position in ecg_id order; this is the
  "mixed-SNR Fold 9" set). Noise for each record is seeded by (record_id, noise_type, snr, base_seed),
  so every model sees bit-identical corrupted waveforms.
- Fold 10 is sealed: split="test" raises SealedTestError unless allow_sealed_test=True.
- bandpass=True applies the zero-phase 0.5-40 Hz filter after mixing and before z-scoring
  (cached arrays are never modified).
Noise partition pairing: train folds <-> train noise, fold 9 <-> val noise, fold 10 <-> test noise.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from src.preprocessing.filters import bandpass as _bandpass

from .noise_injector import NOISE_TYPES, SNR_GRID_DB, NoiseBank, condition_seed, mix_at_snr, synth_12lead_noise
from .ptbxl import SPLIT_FOLDS, SUPERCLASSES
from .seal import require_test_access


def zscore(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    s = x.std(axis=-1, keepdims=True)
    return ((x - m) / (s + eps)).astype(np.float32)


class PTBXLNoiseDataset(Dataset):
    def __init__(self, signals, signal_ids: np.ndarray, meta, labels, split: str,
                 noise_bank: NoiseBank | None = None, noise_type: str | None = None,
                 snr_db: float | str | None = None, train_noise_prob: float = 0.0,
                 train_noise_types: tuple[str, ...] = NOISE_TYPES + ("mixed",),
                 train_snr_range: tuple[float, float] = (-6.0, 24.0), rho: float = 0.0,
                 base_seed: int = 0, drop_unlabelled: bool = True, normalize: bool = True,
                 bandpass: bool = False, allow_sealed_test: bool = False):
        if split not in SPLIT_FOLDS:
            raise ValueError(split)
        if split == "test":
            require_test_access(allow_sealed_test, context=f"PTBXLNoiseDataset(test, {noise_type}, {snr_db})")
        self.split = split
        folds = SPLIT_FOLDS[split]
        sel = meta.index[meta["strat_fold"].isin(folds)].sort_values()
        if drop_unlabelled:
            sel = sel[labels.loc[sel, SUPERCLASSES].sum(axis=1).values > 0]
        pos = {int(e): i for i, e in enumerate(signal_ids)}
        self.ids = np.asarray(sel, dtype=np.int64)
        self.rows = np.array([pos[int(e)] for e in self.ids], dtype=np.int64)
        self.y = labels.loc[sel, SUPERCLASSES].values.astype(np.float32)
        self.patient_ids = meta.loc[sel, "patient_id"].values
        self.signals = signals
        self.bank = noise_bank
        self.noise_type = noise_type
        self.snr_db = snr_db
        self.train_noise_prob = train_noise_prob
        self.train_noise_types = tuple(train_noise_types)
        self.train_snr_range = tuple(train_snr_range)
        self.rho = rho
        self.base_seed = base_seed
        self.normalize = normalize
        self.bandpass = bandpass
        self._rng = np.random.default_rng(base_seed)
        if split != "train" and noise_type is not None and (noise_bank is None or snr_db is None):
            raise ValueError("eval noise needs noise_bank and snr_db")

    @property
    def noise_split(self) -> str:
        return self.split  # train->train, val->val, test->test (enforced pairing)

    def __len__(self) -> int:
        return len(self.ids)

    def snr_for(self, i: int) -> float:
        if isinstance(self.snr_db, str):
            if self.snr_db != "cycle":
                raise ValueError(self.snr_db)
            return float(SNR_GRID_DB[i % len(SNR_GRID_DB)])
        return float(self.snr_db)

    def corrupt(self, i: int, x: np.ndarray) -> np.ndarray:
        rid = int(self.ids[i])
        if self.split == "train":
            if self.bank is None or self._rng.random() >= self.train_noise_prob:
                return x
            rng = self._rng
            nt = self.train_noise_types[int(rng.integers(len(self.train_noise_types)))]
            snr = float(rng.uniform(*self.train_snr_range))
        else:
            if self.noise_type is None:
                return x
            nt, snr = self.noise_type, self.snr_for(i)
            rng = np.random.default_rng(condition_seed(rid, nt, snr, self.base_seed))
        n = synth_12lead_noise(self.bank, rng, nt, self.noise_split, x.shape[-1], self.rho)
        noisy, _ = mix_at_snr(x, n, snr)
        return noisy

    def __getitem__(self, i: int):
        x = np.asarray(self.signals[self.rows[i]], dtype=np.float32)
        x = self.corrupt(i, x)
        if self.bandpass:
            x = _bandpass(x, fs=100.0)
        if self.normalize:
            x = zscore(x)
        return torch.from_numpy(x), torch.from_numpy(self.y[i])


def worker_init_fn(worker_id: int) -> None:
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    ds._rng = np.random.default_rng([ds.base_seed, worker_id, torch.initial_seed() % (2**32)])

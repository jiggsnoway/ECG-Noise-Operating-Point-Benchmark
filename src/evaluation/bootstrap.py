"""Patient-level bootstrap (resampling unit = patient_id, never record_id)."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

N_BOOT = 1000


class PatientBootstrap:
    """Draws patients with replacement; every drawn patient contributes ALL of its records
    (repeated as many times as the patient was drawn)."""

    def __init__(self, patient_ids: np.ndarray, n_boot: int = N_BOOT, seed: int = 0):
        codes, uniq = pd.factorize(np.asarray(patient_ids))
        self.codes = codes
        self.n_patients = len(uniq)
        self.n_boot = n_boot
        self.seed = seed
        order = np.argsort(codes, kind="stable")
        self._order = order
        counts = np.bincount(codes, minlength=self.n_patients)
        self._starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self._counts = counts

    def indices(self):
        """Yield record-index arrays, one per bootstrap replicate (deterministic for a seed)."""
        rng = np.random.default_rng(self.seed)
        for _ in range(self.n_boot):
            draw = rng.integers(0, self.n_patients, self.n_patients)
            reps = np.bincount(draw, minlength=self.n_patients)        # times each patient drawn
            rec_weight = reps[self.codes]                              # same for all records of a patient
            yield np.repeat(np.arange(len(self.codes)), rec_weight)

    def ci(self, stat: Callable[[np.ndarray], float], alpha: float = 0.05) -> dict:
        vals = np.array([stat(ix) for ix in self.indices()], dtype=np.float64)
        ok = vals[np.isfinite(vals)]
        if len(ok) == 0:
            return {"lo": float("nan"), "hi": float("nan"), "sd": float("nan"), "n_valid": 0}
        return {"lo": float(np.percentile(ok, 100 * alpha / 2)),
                "hi": float(np.percentile(ok, 100 * (1 - alpha / 2))),
                "sd": float(ok.std(ddof=1)) if len(ok) > 1 else float("nan"),
                "n_valid": int(len(ok))}

    def replicate_matrix(self, stat_vec: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Run a vector-valued statistic on every replicate -> (n_boot, k)."""
        return np.stack([np.asarray(stat_vec(ix), dtype=np.float64) for ix in self.indices()])

"""Effective per-lead SNR implied by the single-gain 12-lead SNR definition (Fold 9, val noise).

Writes results/tables/phase1_per_lead_snr.csv: median and IQR of per-lead SNR minus target SNR.
Usage: python -m experiments.per_lead_snr
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.noise_injector import NOISE_TYPES, NoiseBank, condition_seed, mix_at_snr, synth_12lead_noise
from src.data.ptbxl import LEADS, load_metadata, load_signal_cache

ROOT = Path(__file__).resolve().parents[1]


def main(n_records: int = 400, snr: float = 0.0):
    meta = load_metadata()
    x, ids = load_signal_cache()
    pos = {int(e): i for i, e in enumerate(ids)}
    val_ids = meta.index[meta["strat_fold"] == 9].values[:n_records]
    bank = NoiseBank.load()
    rows = []
    for nt in list(NOISE_TYPES) + ["mixed"]:
        d = []
        for rid in val_ids:
            clean = np.asarray(x[pos[int(rid)]], dtype=np.float64)
            rng = np.random.default_rng(condition_seed(int(rid), nt, snr))
            n = synth_12lead_noise(bank, rng, nt, "val", clean.shape[1])
            noisy, _ = mix_at_snr(clean, n, snr)
            nn_ = noisy - clean
            xc = clean - clean.mean(-1, keepdims=True)
            d.append(10 * np.log10((xc ** 2).mean(-1) / (nn_ ** 2).mean(-1)) - snr)
        d = np.array(d)
        for li, lead in enumerate(LEADS):
            q = np.percentile(d[:, li], [25, 50, 75])
            rows.append({"noise": nt, "lead": lead, "median_offset_db": round(q[1], 2),
                         "q25": round(q[0], 2), "q75": round(q[2], 2)})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "tables" / "phase1_per_lead_snr.csv"
    df.to_csv(out, index=False)
    print(df.pivot(index="lead", columns="noise", values="median_offset_db").loc[list(LEADS)])


if __name__ == "__main__":
    main()

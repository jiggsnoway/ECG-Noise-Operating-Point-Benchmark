"""Phase 1D sanity figures.

results/figures/phase1_noise_sanity.png  - Lead II and V2 of one Fold-10 record: clean vs em / ma at
                                            12, 0, -6 dB (test-partition noise, deterministic seed).
results/figures/phase1_distributions.png - superclass counts per fold + Fold-10 native quality flags.

Usage: python -m experiments.phase1_figures
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.noise_injector import NoiseBank, condition_seed, mix_at_snr, synth_12lead_noise
from src.data.ptbxl import (LEADS, QUALITY_COLS, SUPERCLASSES, load_metadata, load_scp_statements,
                            load_signal_cache, quality_flags, superclass_labels)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"

# Validated default categorical order (dataviz reference palette, light mode), slots 1-5.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
})


def noise_sanity(meta, x, ids):
    bank = NoiseBank.load()
    pos = {int(e): i for i, e in enumerate(ids)}
    test = meta[(meta["strat_fold"] == 10)]
    labels = superclass_labels(meta, load_scp_statements())
    # first Fold-10 NORM record without native quality flags (cleanest illustration)
    q = quality_flags(meta)
    cand = test.index[(labels.loc[test.index, "NORM"] == 1).values & (~q.loc[test.index, "any_quality_flag"]).values]
    rid = int(cand[0])
    clean = np.asarray(x[pos[rid]])
    t = np.arange(clean.shape[1]) / 100.0
    leads = [LEADS.index("II"), LEADS.index("V2")]
    conds = [("clean", None)] + [(nt, s) for nt in ("em", "ma") for s in (12.0, 0.0, -6.0)]
    fig, axes = plt.subplots(len(conds), 2, figsize=(10, 11), sharex=True)
    for r, (nt, snr) in enumerate(conds):
        if nt == "clean":
            sig, title = clean, "clean"
        else:
            rng = np.random.default_rng(condition_seed(rid, nt, snr))
            n = synth_12lead_noise(bank, rng, nt, "test", clean.shape[1])
            sig, _ = mix_at_snr(clean, n, snr)
            title = f"{nt} {snr:+.0f} dB"
        for c, li in enumerate(leads):
            ax = axes[r, c]
            if nt != "clean":
                ax.plot(t, clean[li], color=GRID, lw=1.0, zorder=1)
            ax.plot(t, sig[li], color=SERIES[0] if nt in ("clean", "em") else SERIES[1], lw=0.9, zorder=2)
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set_ylabel(f"{title}\nmV", color=INK2, fontsize=8)
            if r == 0:
                ax.set_title(f"Lead {LEADS[li]}", color=INK, loc="left", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.suptitle(f"PTB-XL ecg_id {rid} (Fold 10) with frozen test-partition NSTDB noise\n"
                 "grey = clean reference; SNR = 12-lead record-level power, single gain",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "phase1_noise_sanity.png", dpi=200)
    plt.close(fig)
    return rid


def distributions(meta):
    y = superclass_labels(meta, load_scp_statements())
    lab = y.sum(axis=1) > 0
    by_fold = y[lab].groupby(meta.loc[lab, "strat_fold"]).sum()[SUPERCLASSES]
    q = quality_flags(meta)
    t10 = (meta["strat_fold"] == 10) & lab
    qc = {c: int(q.loc[t10, c].sum()) for c in QUALITY_COLS + ["any_quality_flag"]}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    folds = by_fold.index.values
    w = 0.16
    for k, c in enumerate(SUPERCLASSES):
        a1.bar(folds + (k - 2) * (w + 0.01), by_fold[c].values, width=w, color=SERIES[k], label=c,
               edgecolor=SURF, linewidth=0.6)
    a1.set_xticks(folds, [f"{f}\n{'train' if f <= 8 else ('val' if f == 9 else 'test')}" for f in folds])
    a1.set_ylabel("records (multi-label)")
    a1.set_title("Superclass counts per strat_fold (labelled records)", loc="left", color=INK, fontsize=10)
    a1.grid(axis="y", color=GRID, lw=0.5)
    a1.set_axisbelow(True)
    a1.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))

    names = list(qc)
    vals = [qc[k] for k in names]
    a2.barh(range(len(names)), vals, color=SERIES[0], height=0.6)
    a2.set_yticks(range(len(names)), [n.replace("_", " ") for n in names])
    a2.invert_yaxis()
    for i, v in enumerate(vals):
        a2.text(v, i, f" {v}", va="center", color=INK, fontsize=8)
    a2.set_xlabel("records")
    a2.set_title(f"Fold 10 native quality flags (n = {int(t10.sum())})", loc="left", color=INK, fontsize=10)
    a2.grid(axis="x", color=GRID, lw=0.5)
    a2.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "phase1_distributions.png", dpi=200)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()
    x, ids = load_signal_cache()
    rid = noise_sanity(meta, x, ids)
    distributions(meta)
    print(f"figures written (sanity record {rid})")


if __name__ == "__main__":
    main()

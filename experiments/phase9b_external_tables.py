"""Phase 9B.2 descriptive tables (D-65): Georgia G12EC per-architecture summary for BOTH regimes + cohort accounting.

Read-only over the saved outputs of the single audited run of experiments/eval_external_georgia.py
(results/external/georgia/{external_metrics.json, cohort.npz, preds/*.npz}, loaded exactly as in
experiments/phase9b_external_stats.py); never builds a dataset or runs a model. The
confirmatory E1-E4 analysis stays in experiments/phase9b_external_stats.py (frozen at d64-protocol-lock); this
script only adds the clean-trained rows needed for tab6/fig6 and the cohort sample accounting.

Outputs (results/tables/):
  phase9b2_external_6models.csv  model x regime x condition, mean and SD over seeds 42/123/456 of macro AUROC
                                 (5 classes), clean-locked FAR + realised sensitivity, blind-routed FAR + sensitivity
                                 (noise-aware runs only), Georgia oracle FAR@95% (iso-sensitivity, in-sample)
  phase9b2_external_cohort.csv   key, value: header count, exclusions, evaluated records, prevalences, runtime,
                                 blind-SNR summary per condition, optional peak GPU memory (--vram-log)
Usage: python -m experiments.phase9b_external_tables [--vram-log logs/phase9b2_vram.log]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ptbxl import SUPERCLASSES  # noqa: E402

IN_DIR = ROOT / "results" / "external" / "georgia"
TABLES = ROOT / "results" / "tables"
MODELS = ("resnet1d18", "bilstm", "tcn", "transformer1d", "s4d", "bimamba2")
REGIMES = ("clean", "noise_aware")
SEEDS = (42, 123, 456)
CONDS = ("clean", "mixed_+0dB", "mixed_-6dB")
POLICIES = ("clean_locked", "blind_routed", "oracle_georgia")


def per_seed_rows(cohort: dict, runs: dict) -> pd.DataFrame:
    """Same inputs and arithmetic as phase9b_external_stats.summary_table (saved float32 probabilities cast to
    float64, stored thresholds), so every tab6/fig6 value agrees with the confirmatory and summary tables."""
    from src.evaluation.metrics import auprc
    from src.evaluation.phase6 import w_auroc
    from src.evaluation.thresholding import lock_thresholds
    from src.sqi.routing import rates
    mask = cohort["in_primary"].astype(bool)
    y = cohort["y"][mask].astype(int)
    rows = []
    for m in MODELS:
        for reg in REGIMES:
            for s in SEEDS:
                r = runs[(m, reg, s)]
                for cond in CONDS:
                    p = r[f"probs__{cond}"][mask].astype(np.float64)
                    orc = lock_thresholds(y, p)
                    pols = {"clean_locked": r["thr_clean"], "oracle_georgia": np.array([orc[c] for c in SUPERCLASSES])}
                    if f"thr_routed__{cond}" in r:
                        pols["blind_routed"] = r[f"thr_routed__{cond}"][mask]
                    row = {"model": m, "regime": reg, "condition": cond, "seed": s,
                           "auroc_macro": float(np.mean([w_auroc(y[:, j], p[:, j], np.ones(len(y)))
                                                         for j in range(len(SUPERCLASSES))])),
                           "auprc_macro": float(np.mean([auprc(y[:, j], p[:, j])
                                                         for j in range(len(SUPERCLASSES))]))}
                    for pol in POLICIES:
                        if pol not in pols:
                            continue
                        rr = rates(y, p, pols[pol])
                        row[f"{pol}_far"] = rr["far"]
                        row[f"{pol}_sens_macro"] = rr["sens_path_macro"]
                        row.update({f"{pol}_sens_{c}": rr[f"sens_{c}"] for c in SUPERCLASSES})
                    rows.append(row)
    return pd.DataFrame(rows)


def six_models(cohort: dict, runs: dict) -> pd.DataFrame:
    ps = per_seed_rows(cohort, runs)
    num = [c for c in ps.columns if c not in ("model", "regime", "condition", "seed")]
    g = ps.groupby(["model", "regime", "condition"], sort=False)[num]
    n = g.size().rename("n_seeds")
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).join(n).reset_index()
    if not (out["n_seeds"] == len(SEEDS)).all():
        raise ValueError("every arm must have all three seeds")
    return out


def peak_vram_mib(path: Path | None) -> float | None:
    if path is None or not Path(path).exists():
        return None
    vals = []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        tok = line.strip().split(",")[-1].strip().split(" ")[0]
        try:
            vals.append(float(tok))
        except ValueError:
            continue
    return max(vals) if vals else None


def cohort_table(metrics: dict, cohort: dict, vram: float | None) -> pd.DataFrame:
    rep = metrics["cohort"]
    inp = cohort["in_primary"].astype(bool)
    y = cohort["y"][inp]
    kv = [("dataset", metrics["dataset"]), ("commit", metrics["commit"]),
          ("noise_partition", metrics["noise_partition"])]
    kv += [(k, rep[k]) for k in ("n_headers", "longer_than_10s", "short", "zero_mapped", "bad_leads",
                                 "n_included", "n_included_broad_sttc", "zero_mapped_primary_only")]
    kv += [(f"n_pos_{c}", int(y[:, j].sum())) for j, c in enumerate(SUPERCLASSES)]
    kv += [(f"prev_{c}", float(y[:, j].mean())) for j, c in enumerate(SUPERCLASSES)]
    kv += [("n_labels_per_record_mean", float(y.sum(1).mean()))]
    for c in CONDS:
        s = cohort[f"snr_hat__{c}"][inp].astype(np.float64)
        kv += [(f"snr_hat_mean__{c}", float(s.mean())), (f"snr_hat_median__{c}", float(np.median(s))),
               (f"snr_hat_frac_below_24__{c}", float((s < 24).mean()))]
    kv += [("eval_seconds", metrics["seconds"]), ("n_runs", len(metrics["runs"]))]
    if vram is not None:
        kv += [("peak_gpu_memory_used_mib_nvidia_smi", vram)]
    return pd.DataFrame(kv, columns=["key", "value"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in-dir", type=Path, default=IN_DIR)
    ap.add_argument("--out", type=Path, default=TABLES)
    ap.add_argument("--vram-log", type=Path, default=None)
    a = ap.parse_args(argv)
    from experiments.phase9b_external_stats import load_inputs
    metrics, cohort, runs = load_inputs(a.in_dir)
    if metrics.get("dataset") != "georgia_g12ec" and a.out.resolve() == TABLES.resolve():
        raise SystemExit("non-Georgia outputs must not be written to results/tables")
    a.out.mkdir(parents=True, exist_ok=True)
    six_models(cohort, runs).to_csv(a.out / "phase9b2_external_6models.csv", index=False, float_format="%.6f")
    cohort_table(metrics, cohort, peak_vram_mib(a.vram_log)).to_csv(a.out / "phase9b2_external_cohort.csv",
                                                                      index=False)
    print(f"wrote {a.out / 'phase9b2_external_6models.csv'} and phase9b2_external_cohort.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())

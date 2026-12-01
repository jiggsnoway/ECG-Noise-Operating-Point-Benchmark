"""Verify PTB-XL / NSTDB downloads, audit labels, folds and native quality flags.

Writes results/tables/phase1_data_audit.json and results/tables/phase1_superclass_by_fold.csv,
and builds the 100 Hz signal cache (data/processed/ptbxl_100hz.npy) if missing.

Usage: python -m src.data.verify_data
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .noise_injector import NOISE_TYPES, NSTDB_DIR, PARTITION_FILE, write_partition_file
from .ptbxl import (PROCESSED, PTBXL_DIR, QUALITY_COLS, SUPERCLASSES, build_signal_cache,
                    load_metadata, load_scp_statements, quality_flags, superclass_labels)

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"


def split_name(fold: int) -> str:
    return "train" if fold <= 8 else ("val" if fold == 9 else "test")


def main() -> None:
    import wfdb

    TABLES.mkdir(parents=True, exist_ok=True)
    audit: dict = {}

    # ---------------- PTB-XL metadata
    df = load_metadata()
    scp = load_scp_statements()
    audit["ptbxl_n_records"] = int(len(df))
    audit["ptbxl_n_patients"] = int(df["patient_id"].nunique())
    audit["ptbxl_records100_hea_files"] = int(len(list((PTBXL_DIR / "records100").rglob("*.hea"))))
    audit["strat_fold_counts"] = {int(k): int(v) for k, v in df["strat_fold"].value_counts().sort_index().items()}

    # patient disjointness across train / val / test
    sp = df["strat_fold"].map(split_name)
    pats = {s: set(df.loc[sp == s, "patient_id"]) for s in ("train", "val", "test")}
    audit["patient_overlap"] = {
        "train_val": len(pats["train"] & pats["val"]),
        "train_test": len(pats["train"] & pats["test"]),
        "val_test": len(pats["val"] & pats["test"]),
    }

    # ---------------- labels
    y = superclass_labels(df, scp)
    audit["superclass_counts_all"] = {c: int(y[c].sum()) for c in SUPERCLASSES}
    audit["page_reported_counts"] = {"NORM": 9514, "MI": 5469, "STTC": 5235, "CD": 4898, "HYP": 2649}
    unl = y.sum(axis=1) == 0
    audit["n_without_superclass"] = int(unl.sum())
    audit["n_labelled"] = int((~unl).sum())
    lab = ~unl
    audit["split_sizes_labelled"] = {s: int(((sp == s) & lab).sum()) for s in ("train", "val", "test")}
    audit["label_cardinality_mean"] = float(y[lab].sum(axis=1).mean())

    by_fold = y[lab].groupby(df.loc[lab, "strat_fold"]).sum()
    by_fold["n_records"] = lab.groupby(df["strat_fold"]).sum()
    by_fold.to_csv(TABLES / "phase1_superclass_by_fold.csv")

    # ---------------- native quality metadata
    q = quality_flags(df)
    audit["quality_value_examples"] = {
        c: [str(v) for v in df[c].dropna().astype(str).unique()[:8]] for c in QUALITY_COLS
    }
    audit["quality_flag_counts_all"] = {c: int(q[c].sum()) for c in q.columns}
    for s in ("train", "val", "test"):
        m = (sp == s) & lab
        audit[f"quality_flag_counts_{s}_labelled"] = {c: int(q.loc[m, c].sum()) for c in q.columns}
    test_lab = (sp == "test") & lab
    audit["fold10_labelled_total"] = int(test_lab.sum())
    audit["fold10_flag_combinations"] = {
        "+".join([c for c in QUALITY_COLS if row[c]]) or "none": int(n)
        for row, n in [(dict(zip(QUALITY_COLS, k)), v) for k, v in
                       q.loc[test_lab, QUALITY_COLS].value_counts().items()]
    }
    audit["fold10_flagged_by_superclass"] = {
        c: int((q.loc[test_lab, "any_quality_flag"] & (y.loc[test_lab, c] == 1)).sum()) for c in SUPERCLASSES
    }
    for c in ("extra_beats", "pacemaker"):
        audit[f"{c}_nonempty_all"] = int((df[c].notna() & (df[c].astype(str).str.strip() != "")).sum())
    q.to_csv(TABLES / "phase1_quality_flags.csv")

    # ---------------- header checks on a sample of records100
    rng = np.random.default_rng(0)
    sample = rng.choice(df.index.values, 50, replace=False)
    fs_set, len_set, names_set, units_set = set(), set(), set(), set()
    for e in sample:
        h = wfdb.rdheader(str(PTBXL_DIR / df.loc[e, "filename_lr"]))
        fs_set.add(h.fs); len_set.add(h.sig_len); names_set.add(tuple(h.sig_name)); units_set.add(tuple(h.units))
    audit["records100_header_sample"] = {
        "fs": sorted(fs_set), "sig_len": sorted(len_set),
        "sig_names": [list(n) for n in names_set], "units": [list(u) for u in units_set],
    }

    # ---------------- NSTDB
    nst = {}
    for nt in NOISE_TYPES:
        h = wfdb.rdheader(str(NSTDB_DIR / nt))
        nst[nt] = {"fs": h.fs, "n_sig": h.n_sig, "sig_len": h.sig_len,
                   "duration_s": h.sig_len / h.fs, "sig_name": h.sig_name, "adc_gain": list(h.adc_gain)}
    audit["nstdb"] = nst
    audit["nstdb_partitions"] = write_partition_file()["records"] if not PARTITION_FILE.exists() else \
        json.loads(PARTITION_FILE.read_text())["records"]

    # ---------------- signal cache
    cache = PROCESSED / "ptbxl_100hz.npy"
    if not cache.exists():
        build_signal_cache(df)
    x = np.load(cache, mmap_mode="r")
    audit["signal_cache_shape"] = list(x.shape)
    audit["signal_cache_nan_free"] = bool(np.isfinite(x[:500]).all())
    amp = np.abs(np.asarray(x[:500])).max(axis=(1, 2))
    audit["signal_abs_max_mV_first500_median"] = float(np.median(amp))

    (TABLES / "phase1_data_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    print(json.dumps({k: audit[k] for k in [
        "ptbxl_n_records", "ptbxl_n_patients", "ptbxl_records100_hea_files", "patient_overlap",
        "superclass_counts_all", "n_without_superclass", "split_sizes_labelled",
        "quality_flag_counts_test_labelled", "fold10_labelled_total", "records100_header_sample",
        "signal_cache_shape"]}, indent=2, default=str))


if __name__ == "__main__":
    main()

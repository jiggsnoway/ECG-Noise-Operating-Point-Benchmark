"""Data/split parity manifest for cloud runs (Phase 4A, D-50).

`compute_split_checksums()` fingerprints everything a training run consumes, from the local Phase 1
data, so that a cloud machine that re-downloads PTB-XL + NSTDB can prove bit-for-bit parity *before*
epoch 1:

  * PTB-XL train (folds 1-8) and val (fold 9): sorted labelled record IDs, patient IDs, superclass target
    matrix, and the cached 100 Hz signal rows those splits read;
  * NSTDB: the resampled 100 Hz noise arrays of the train and val partitions (bw / ma / em);
  * Fold-9 reference waveforms: a fixed set of records passed through the full evaluation pipeline
    (12-lead noise synthesis, SNR mixing, optional band-pass, z-score), as the model sees them.

Fold 10 is never touched: no test-split dataset is built and no fold-10 signal row is read; the NSTDB
test partition is not fingerprinted.

Each array gets a SHA-256 of its raw bytes (exact check) plus summary statistics (shape, dtype, sum,
sum of squares, abs max). If a hash differs, the statistics show how large the difference is, so a
last-bit platform difference can be told apart from a real data error.

  python -m src.data.split_checksums --write cloud/split_checksums.json     # local, from Phase 1 data
  python -m src.data.split_checksums --verify cloud/split_checksums.json    # cloud, before training
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 1
PARITY_SPLITS = ("train", "val")          # never "test" (Fold 10 sealed)
REF_RECORDS = 8                           # first N Fold-9 records (sorted ecg_id) used as references
REF_CONDITIONS = [                        # (name, noise_type, snr, bandpass)
    ("clean", None, None, False),
    ("mixed_-6dB", "mixed", -6.0, False),
    ("mixed_+0dB", "mixed", 0.0, False),
    ("bw_+6dB", "bw", 6.0, False),
    ("ma_+12dB", "ma", 12.0, False),
    ("em_+24dB", "em", 24.0, False),
    ("mixed_snr", "mixed", "cycle", False),
    ("mixed_-6dB_bp", "mixed", -6.0, True),
]


def fingerprint(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    f = a.astype(np.float64, copy=False)
    return {"sha256": hashlib.sha256(a.tobytes()).hexdigest(), "shape": list(a.shape), "dtype": str(a.dtype),
            "sum": float(f.sum()), "sumsq": float((f * f).sum()), "absmax": float(np.abs(f).max()) if a.size else 0.0}


def _rows_fingerprint(signals, rows: np.ndarray, chunk: int = 2048) -> dict:
    """SHA-256 over the signal rows in the given order, read in chunks (no full copy in memory)."""
    h = hashlib.sha256()
    s = ss = 0.0
    amax = 0.0
    for i in range(0, len(rows), chunk):
        blk = np.ascontiguousarray(np.asarray(signals[rows[i:i + chunk]], dtype=np.float32))
        h.update(blk.tobytes())
        f = blk.astype(np.float64)
        s += float(f.sum()); ss += float((f * f).sum()); amax = max(amax, float(np.abs(f).max()))
    return {"sha256": h.hexdigest(), "shape": [int(len(rows)), 12, 1000], "dtype": "float32",
            "sum": s, "sumsq": ss, "absmax": amax}


def _versions() -> dict:
    import pandas, scipy, wfdb  # noqa: E401
    import torch
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pandas.__version__, "wfdb": wfdb.__version__, "torch": torch.__version__}


def compute_split_checksums(n_ref: int = REF_RECORDS) -> dict:
    import pandas as pd

    from .dataset import PTBXLNoiseDataset
    from .noise_injector import NOISE_TYPES, NoiseBank
    from .ptbxl import PROCESSED, LazyMemmap, load_metadata, load_scp_statements, superclass_labels

    meta = load_metadata()
    labels = superclass_labels(meta, load_scp_statements())
    cache = PROCESSED / "ptbxl_100hz.npy"
    signals = LazyMemmap(cache)
    sig_ids = pd.read_csv(cache.with_suffix(".index.csv"))["ecg_id"].values
    out: dict = {"schema": SCHEMA, "ptbxl": {}, "nstdb": {}, "fold9_references": {}, "versions": _versions(),
                 "notes": "Fold 10 (test split) and the NSTDB test partition are never read or fingerprinted."}

    for split in PARITY_SPLITS:
        ds = PTBXLNoiseDataset(signals, sig_ids, meta, labels, split)
        out["ptbxl"][split] = {
            "n_records": int(len(ds)),
            "record_ids": fingerprint(ds.ids.astype(np.int64)),
            "patient_ids": fingerprint(np.asarray(ds.patient_ids, dtype=np.float64)),
            "targets": fingerprint(ds.y.astype(np.float32)),
            "signals": _rows_fingerprint(signals, ds.rows),
        }

    bank = NoiseBank.load()
    for nt in NOISE_TYPES:
        out["nstdb"][nt] = {split: fingerprint(bank.data[nt][split]) for split in PARITY_SPLITS}

    for name, nt, snr, bp in REF_CONDITIONS:
        ds = PTBXLNoiseDataset(signals, sig_ids, meta, labels, "val", bank if nt else None, nt, snr,
                               rho=0.0, base_seed=0, bandpass=bp)
        xs = np.stack([ds[i][0].numpy() for i in range(n_ref)]).astype(np.float32)
        out["fold9_references"][name] = {"record_ids": [int(e) for e in ds.ids[:n_ref]], **fingerprint(xs)}
    return out


def compare(expected: dict, actual: dict, rel_tol: float = 1e-6) -> dict:
    """Leaf-by-leaf comparison. Returns {"exact": bool, "near": bool, "mismatches": [...]}; `near` is True if
    every hash mismatch has identical shape/dtype and summary statistics within rel_tol."""
    mismatches = []

    def walk(e, a, path):
        if isinstance(e, dict) and "sha256" in e:
            if not isinstance(a, dict) or "sha256" not in a:
                mismatches.append({"path": path, "kind": "missing"})
                return
            if e["sha256"] != a["sha256"]:
                same_layout = e["shape"] == a["shape"] and e["dtype"] == a["dtype"]
                stats = {k: (e[k], a[k]) for k in ("sum", "sumsq", "absmax")}
                close = same_layout and all(abs(x - y) <= rel_tol * max(1.0, abs(x)) for x, y in stats.values())
                mismatches.append({"path": path, "kind": "hash", "near": close, "stats": stats,
                                   "shape": (e["shape"], a["shape"])})
            if e.get("record_ids") is not None and isinstance(e.get("record_ids"), list) \
                    and e["record_ids"] != a.get("record_ids"):
                mismatches.append({"path": path + "/record_ids", "kind": "value"})
            return
        if isinstance(e, dict):
            for k, v in e.items():
                if k in ("versions", "notes", "created", "source_commit"):
                    continue
                walk(v, a.get(k) if isinstance(a, dict) else None, f"{path}/{k}")
        elif e != a:
            mismatches.append({"path": path, "kind": "value", "expected": e, "actual": a})

    walk({k: v for k, v in expected.items() if k not in ("versions", "notes")}, actual, "")
    exact = not mismatches
    near = all(m.get("near", False) for m in mismatches)
    return {"exact": exact, "near": exact or near, "mismatches": mismatches}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", help="compute from local data and write the manifest JSON")
    g.add_argument("--verify", help="recompute and compare against this manifest JSON")
    ap.add_argument("--allow-near-parity", action="store_true",
                    help="accept hash mismatches whose summary statistics agree to 1e-6 (reported, not silent)")
    ap.add_argument("--report", help="write the comparison report JSON here")
    a = ap.parse_args(argv)
    if a.write:
        m = compute_split_checksums()
        Path(a.write).parent.mkdir(parents=True, exist_ok=True)
        Path(a.write).write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(f"wrote {a.write}")
        return 0
    expected = json.loads(Path(a.verify).read_text(encoding="utf-8"))
    actual = compute_split_checksums()
    rep = compare(expected, actual)
    rep["versions_expected"], rep["versions_actual"] = expected.get("versions"), actual.get("versions")
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    status = "EXACT" if rep["exact"] else ("NEAR (stats within 1e-6)" if rep["near"] else "MISMATCH")
    print(f"split parity: {status}; {len(rep['mismatches'])} mismatching leaves")
    for m in rep["mismatches"][:20]:
        print("  ", m)
    if rep["exact"] or (rep["near"] and a.allow_near_parity):
        return 0
    return 3


if __name__ == "__main__":
    raise SystemExit(main())

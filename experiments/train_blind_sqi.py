"""Phase 9B.1.1: train the reference-free blind SQI/SNR estimator (draft D-64). No Fold-10 access.

Data isolation:
  training   = PTB-XL Folds 1-8 (labelled records) x NSTDB TRAIN partition only;
  validation = PTB-XL Fold 9 x NSTDB VAL partition only, regenerated bit-identically to the stored Fold-9
               evaluation conditions (mixed noise, base_seed 0, rho 0; src/data/dataset.py seeding), so the
               per-ECG estimates line up with every run's stored val_preds.npz.
Training set: each Folds 1-8 record contributes 4 examples, seeded per (record, variant):
  clean (target = 30 dB sentinel); mixed bw+ma+em at a continuous SNR ~ U[-6, 24]; mixed at a discrete grid
  level in {-6, 0, 6, 12, 18, 24}; one single artifact (bw/ma/em, uniform) at SNR ~ U[-6, 24].
Model: scikit-learn HistGradientBoostingRegressor on src/sqi/features.py features; early stopping on a
  patient-disjoint 10 % of the Folds 1-8 patients (never Fold 9). Fold 9 is used only for reporting.
Outputs (results/sqi/): blind_sqi_estimator.joblib, blind_sqi_estimator_meta.json, fold9_pred_snr.npz;
  results/tables/phase9b1_val_blind_sqi_accuracy.{csv,md}. Feature caches go to results/sqi/cache/ (git-ignored).
Usage: python -m experiments.train_blind_sqi [--max-records N]   (N > 0 = smoke run, outputs to --out)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.noise_injector import NOISE_TYPES, SNR_GRID_DB, mix_at_snr, synth_12lead_noise  # noqa: E402
from src.sqi.features import FEATURE_NAMES, extract_features  # noqa: E402
from src.sqi.routing import CLEAN_SENTINEL_DB  # noqa: E402

OUT = ROOT / "results" / "sqi"
TABLES = ROOT / "results" / "tables"
SEED = 42
FOLD9_BASE_SEED = 0                    # configs/base_*.yaml noise.base_seed (shared by every stored Fold-9 run)
FOLD9_LEVELS = ("clean", 24.0, 18.0, 12.0, 6.0, 0.0, -6.0)
FOLD9_SINGLE = tuple((nt, s) for nt in NOISE_TYPES for s in (0.0, -6.0))
HGB_PARAMS = dict(loss="squared_error", learning_rate=0.05, max_iter=2000, max_leaf_nodes=31, min_samples_leaf=40,
                  l2_regularization=1.0, early_stopping=True, n_iter_no_change=50, random_state=SEED)


def cond_name(spec) -> str:
    if spec == "clean":
        return "clean"
    if isinstance(spec, tuple):
        return f"{spec[0]}_{int(spec[1]):+d}dB"
    return f"mixed_{int(spec):+d}dB"


def load_ptbxl():
    from src.data.noise_injector import NoiseBank
    from src.data.ptbxl import load_metadata, load_scp_statements, load_signal_cache, superclass_labels, SUPERCLASSES
    meta = load_metadata()
    labels = superclass_labels(meta, load_scp_statements())
    signals, ids = load_signal_cache()
    labelled = labels[SUPERCLASSES].sum(axis=1) > 0
    return meta, labels, labelled, signals, ids, NoiseBank.load()


def train_examples(signals, pos, rec_ids, bank, chunk: int = 2048):
    """Yield (features, targets, record_ids, variant) chunks for the Folds 1-8 training set (train noise only)."""
    variants = ("clean", "mixed_cont", "mixed_grid", "single")
    jobs = [(int(r), v) for r in rec_ids for v in range(len(variants))]
    for s in range(0, len(jobs), chunk):
        xs, ys, rs, vs = [], [], [], []
        for rid, v in jobs[s:s + chunk]:
            x = np.asarray(signals[pos[rid]], dtype=np.float32)
            rng = np.random.default_rng([SEED, rid, v])
            if variants[v] == "clean":
                y = CLEAN_SENTINEL_DB
            else:
                if variants[v] == "mixed_cont":
                    nt, y = "mixed", float(rng.uniform(-6.0, 24.0))
                elif variants[v] == "mixed_grid":
                    nt, y = "mixed", float(SNR_GRID_DB[int(rng.integers(len(SNR_GRID_DB)))])
                else:
                    nt, y = NOISE_TYPES[int(rng.integers(len(NOISE_TYPES)))], float(rng.uniform(-6.0, 24.0))
                n = synth_12lead_noise(bank, rng, nt, "train", x.shape[-1], 0.0)
                x, _ = mix_at_snr(x, n, y)
            xs.append(x), ys.append(y), rs.append(rid), vs.append(v)
        yield extract_features(np.stack(xs)), np.array(ys, np.float32), np.array(rs), np.array(vs)


def fold9_condition(meta, labels, signals, ids, bank, spec, max_records=None):
    """Received Fold-9 waveforms for one evaluation condition, identical to the stored-prediction inputs
    (PTBXLNoiseDataset, split='val', normalize=False: the same mixing, before the model's z-scoring)."""
    from src.data.dataset import PTBXLNoiseDataset
    if spec == "clean":
        nt, snr = None, None
    elif isinstance(spec, tuple):
        nt, snr = spec
    else:
        nt, snr = "mixed", float(spec)
    ds = PTBXLNoiseDataset(signals, ids, meta, labels, "val", bank if nt else None, nt, snr, rho=0.0,
                           base_seed=FOLD9_BASE_SEED, normalize=False)
    n = len(ds) if not max_records else min(len(ds), max_records)
    x = np.stack([ds[i][0].numpy() for i in range(n)])
    return x, ds.ids[:n], ds.patient_ids[:n]


def cached(path: Path, fn):
    if path.exists():
        d = np.load(path, allow_pickle=False)
        return {k: d[k] for k in d.files}
    out = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def summarize(y_true, y_pred) -> dict:
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {"mae_db": float(np.mean(np.abs(err))), "rmse_db": float(np.sqrt(np.mean(err ** 2))),
            "bias_db": float(np.mean(err)), "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "n": int(len(y_true))}


def latency_ms(model, x1: np.ndarray, reps: int = 300) -> dict:
    """Batch-1 CPU time for feature extraction + prediction on one received ECG (median, IQR)."""
    for _ in range(20):
        model.predict(extract_features(x1[None]))
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        model.predict(extract_features(x1[None]))
        t.append((time.perf_counter() - t0) * 1e3)
    t = np.array(t)
    return {"median_ms": float(np.median(t)), "q25_ms": float(np.percentile(t, 25)),
            "q75_ms": float(np.percentile(t, 75)), "reps": reps}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-records", type=int, default=0, help="smoke run: cap records per split")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    import joblib
    import sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor
    from src.utils.run_io import git_info

    out, smoke = a.out, a.max_records > 0
    cache = out / "cache"
    git = git_info()
    meta, labels, labelled, signals, ids, bank = load_ptbxl()
    pos = {int(e): i for i, e in enumerate(ids)}
    tr = meta.index[meta["strat_fold"].between(1, 8) & labelled.reindex(meta.index).values].sort_values()
    if smoke:
        tr = tr[:a.max_records]
    t0 = time.perf_counter()
    tag = f"_smoke{a.max_records}" if smoke else ""

    def build_train():
        parts = list(train_examples(signals, pos, tr, bank))
        return {k: np.concatenate([p[i] for p in parts]) for i, k in enumerate(("X", "y", "rid", "variant"))}
    trd = cached(cache / f"train_features{tag}.npz", build_train)
    t_train_feat = time.perf_counter() - t0

    # patient-disjoint early-stopping split inside Folds 1-8 (Fold 9 never used for fitting)
    pid = meta.loc[trd["rid"], "patient_id"].values
    upat = np.unique(pid)
    es_pat = set(np.random.default_rng(SEED).choice(upat, size=max(1, len(upat) // 10), replace=False).tolist())
    es = np.array([p in es_pat for p in pid])
    model = HistGradientBoostingRegressor(**HGB_PARAMS)
    t1 = time.perf_counter()
    model.fit(trd["X"][~es], trd["y"][~es], X_val=trd["X"][es], y_val=trd["y"][es])
    t_fit = time.perf_counter() - t1

    # Fold 9 (val noise), exact stored-evaluation inputs
    f9 = {}
    for spec in FOLD9_LEVELS + FOLD9_SINGLE:
        name = cond_name(spec)

        def build(spec=spec):
            x, rid, p = fold9_condition(meta, labels, signals, ids, bank, spec, a.max_records or None)
            return {"X": extract_features(x), "rid": rid, "pid": np.asarray(p, dtype=np.float64)}
        f9[name] = cached(cache / f"fold9_{name}{tag}.npz", build)
    rid0 = f9["clean"]["rid"]
    assert all(np.array_equal(v["rid"], rid0) for v in f9.values()), "Fold-9 record order differs across conditions"
    true_db = {cond_name(s): (CLEAN_SENTINEL_DB if s == "clean" else float(s if not isinstance(s, tuple) else s[1]))
               for s in FOLD9_LEVELS + FOLD9_SINGLE}
    pred = {k: model.predict(v["X"]).astype(np.float64) for k, v in f9.items()}

    rows = []
    lv_names = [cond_name(s) for s in FOLD9_LEVELS]
    yt = np.concatenate([np.full(len(pred[k]), true_db[k]) for k in lv_names])
    yp = np.concatenate([pred[k] for k in lv_names])
    overall = summarize(yt, yp)
    noisy = [k for k in lv_names if k != "clean"]
    overall_noisy = summarize(np.concatenate([np.full(len(pred[k]), true_db[k]) for k in noisy]),
                              np.concatenate([pred[k] for k in noisy]))
    for k in lv_names + [cond_name(s) for s in FOLD9_SINGLE]:
        s = summarize(np.full(len(pred[k]), true_db[k]), pred[k])
        rows.append({"condition": k, "true_snr_db": true_db[k], "pred_mean_db": float(pred[k].mean()),
                     "pred_sd_db": float(pred[k].std(ddof=1)), "mae_db": s["mae_db"], "bias_db": s["bias_db"],
                     "n": s["n"], "family": "single-artifact" if k.split("_")[0] in NOISE_TYPES else "mixed / clean"})
    acc = pd.DataFrame(rows)
    lat = latency_ms(model, fold9_condition(meta, labels, signals, ids, bank, -6.0, 1)[0][0])

    out.mkdir(parents=True, exist_ok=True)
    mpath = out / "blind_sqi_estimator.joblib"
    joblib.dump(model, mpath, compress=3)
    np.savez_compressed(out / "fold9_pred_snr.npz", record_ids=rid0, patient_ids=f9["clean"]["pid"],
                        **{f"pred__{k}": v.astype(np.float32) for k, v in pred.items()})
    meta_out = {
        "phase": "9B.1.1 (draft D-64)", "commit": git["commit"], "dirty": git["dirty"], "smoke": smoke,
        "model": "sklearn HistGradientBoostingRegressor", "sklearn": sklearn.__version__, "params": HGB_PARAMS,
        "n_iter": int(model.n_iter_), "features": FEATURE_NAMES, "n_features": len(FEATURE_NAMES),
        "train": {"folds": "1-8", "noise_partition": "train", "n_records": int(len(tr)),
                  "n_examples": int(len(trd["y"])), "n_early_stop_examples": int(es.sum()),
                  "early_stop": "patient-disjoint 10% of Folds 1-8 patients", "seed": SEED,
                  "variants": "clean (30 dB) | mixed U[-6,24] | mixed grid level | single bw/ma/em U[-6,24]"},
        "fold9": {"noise_partition": "val", "base_seed": FOLD9_BASE_SEED, "n_records": int(len(rid0)),
                  "overall_7_levels": overall, "overall_noisy_6_levels": overall_noisy},
        "clean_sentinel_db": CLEAN_SENTINEL_DB, "latency_cpu_batch1": lat,
        "seconds": {"train_features": round(t_train_feat, 1), "fit": round(t_fit, 1)},
        "joblib_sha256": hashlib.sha256(mpath.read_bytes()).hexdigest(), "joblib_bytes": mpath.stat().st_size,
    }
    (out / "blind_sqi_estimator_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    if not smoke:
        TABLES.mkdir(parents=True, exist_ok=True)
        acc.to_csv(TABLES / "phase9b1_val_blind_sqi_accuracy.csv", index=False)
        md = ["# Phase 9B.1 blind SQI/SNR estimator on Fold 9 (val NSTDB partition; trained on Folds 1-8, train "
              "partition)", "",
              f"Overall (clean = 30 dB sentinel + 6 mixed levels): MAE {overall['mae_db']:.2f} dB, RMSE "
              f"{overall['rmse_db']:.2f} dB, R2 {overall['r2']:.3f}, n = {overall['n']}. Noisy levels only: MAE "
              f"{overall_noisy['mae_db']:.2f} dB, R2 {overall_noisy['r2']:.3f}.",
              f"Batch-1 CPU latency (features + prediction): median {lat['median_ms']:.2f} ms "
              f"[{lat['q25_ms']:.2f}, {lat['q75_ms']:.2f}].", "",
              "| condition | true SNR (dB) | predicted mean ± SD (dB) | MAE (dB) | bias (dB) | n |", "|---|---|---|---|---|---|"]
        for r in rows:
            md.append(f"| {r['condition']} | {r['true_snr_db']:g} | {r['pred_mean_db']:.2f} ± {r['pred_sd_db']:.2f} | "
                      f"{r['mae_db']:.2f} | {r['bias_db']:+.2f} | {r['n']} |")
        (TABLES / "phase9b1_val_blind_sqi_accuracy.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"fold9": meta_out["fold9"], "latency": lat, "n_iter": meta_out["n_iter"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

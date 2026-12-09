"""Phase 9B.2 harness (built and synthetic-tested in 9B.1; draft D-64): zero-shot Georgia G12EC evaluation.

NOT RUN ON REAL DATA BEFORE PHASE 9B.2. Real evaluation requires: D-64 approved (2026-12-09) and the frozen
protocol commit pushed publicly; the explicit --allow-external-eval flag; a data directory with WFDB headers; and,
checked BEFORE the seal opens, (i) the official CinC 2020 dx_mapping CSVs matching official_table_sha256 in
configs/external/georgia_snomed_map.yaml with every map entry re-verified against them, and (ii) the SQI estimator
and Fold-9 SNR thresholds matching configs/external/phase9b_frozen_artifacts.yaml (and the estimator meta JSON).
Then a clean git tree, and exactly one line is appended to logs/external_eval_audit.log (never to the Fold-10 log).
Per-record outputs for experiments/phase9b_external_stats.py: <out>/cohort.npz (labels, R5 labels, primary mask,
blind SNR per condition) and <out>/preds/<run>.npz (probabilities per condition, clean-locked thresholds, per-ECG
blind-routed thresholds for noise-aware runs).

Pipeline (fixed before any Georgia data is seen):
  load    WFDB header + signal (.hea + .mat), physical units converted to mV, leads reordered to
          I, II, III, aVR, aVL, aVF, V1-V6 (case-insensitive); NaN -> 0 (as in the PTB-XL cache)
  window  records shorter than 10 s are EXCLUDED (counted); longer records use the FIRST 10 s
  resample  scipy resample_poly to 100 Hz (500 Hz: up=1, down=5) -> (12, 1000)
  labels  '#Dx:' SNOMED codes -> superclasses via the YAML (rules R1-R6); zero-mapped records excluded
  noise   clean (as recorded) / 0 dB / -6 dB mixed bw+ma+em from the NSTDB TEST partition only, same 9-electrode
          projection and single-gain 12-lead SNR as PTB-XL; seeded per (record name, condition, base_seed 0)
  model   the 36 core checkpoints (6 architectures x clean/noise-aware x 3 seeds), z-score per record and lead
          after mixing, bf16, no adaptation of any kind
  metrics per run x condition: clean-locked FAR (stored Fold-9 clean thresholds) + per-class sensitivity;
          blind-SQI-routed FAR + sensitivity (noise-aware runs; frozen results/sqi/fold9_snr_thresholds.json and
          the Folds-1-8 estimator); Georgia in-sample oracle FAR@95% (iso-sensitivity); AUROC; AUPRC;
          calibration intercept alpha, slope beta, ECE, mean predicted P; prevalence. Bootstrap unit = record
          (G12EC headers carry no patient identifier).
Outputs go to results/external/georgia/ (never results/runs/).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ptbxl import LEADS, SUPERCLASSES  # noqa: E402

MAP_YAML = ROOT / "configs" / "external" / "georgia_snomed_map.yaml"
FROZEN_LOCK = ROOT / "configs" / "external" / "phase9b_frozen_artifacts.yaml"
OUT = ROOT / "results" / "external" / "georgia"
RUNS = ROOT / "results" / "runs"
MODELS = ("resnet1d18", "bilstm", "tcn", "transformer1d", "s4d", "bimamba2")
REGIMES = ("clean", "noise_aware")
SEEDS = (42, 123, 456)
CONDITIONS = {"clean": None, "mixed_+0dB": 0.0, "mixed_-6dB": -6.0}
FS_TARGET, WINDOW_S = 100, 10.0
NOISE_PARTITION = "test"            # NSTDB test partition (independent of PTB-XL folds)
BASE_SEED = 0
DATASET = "georgia_g12ec"


# ------------------------------------------------------------------------------------------- labels
def load_map(path: Path = MAP_YAML) -> dict:
    import yaml
    m = yaml.safe_load(path.read_text(encoding="utf-8"))
    m["primary_map"] = {int(k): v for k, v in m["primary_map"].items()}
    m["zero_mapped"] = {int(k): v for k, v in m["zero_mapped"].items()}
    m["sensitivity_broad_sttc"] = [int(c) for c in m["sensitivity_broad_sttc"]]
    return m


def labels_from_codes(codes, smap: dict, broad_sttc: bool = False):
    """SNOMED code list -> (5,) int vector in SUPERCLASSES order, or None if the record is zero-mapped (R4)."""
    codes = {int(c) for c in codes}
    y = np.zeros(len(SUPERCLASSES), dtype=np.int8)
    for c in codes:
        e = smap["primary_map"].get(c)
        if e is not None:
            y[SUPERCLASSES.index(e["superclass"])] = 1
        if broad_sttc and c in smap["sensitivity_broad_sttc"]:
            y[SUPERCLASSES.index("STTC")] = 1
    if codes == {int(c) for c in smap["norm_proxy"]["codes"]}:
        y[SUPERCLASSES.index("NORM")] = 1
    return y if y.any() else None


class ProtocolLockError(RuntimeError):
    """A frozen D-64 input (official label tables, SNOMED map, SQI estimator, Fold-9 thresholds) does not match."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_official_tables(smap: dict, tables_dir: Path | None = None) -> dict:
    """Re-hash the official CinC 2020 dx_mapping CSVs against official_table_sha256 and re-verify every code,
    abbreviation and Dx name of the SNOMED map against them. Returns {file: sha256}; raises ProtocolLockError."""
    import pandas as pd
    ot = smap["official_tables"]
    want = ot.get("official_table_sha256")
    if not isinstance(want, dict) or set(want) != {"dx_mapping_scored.csv", "dx_mapping_unscored.csv"} or \
            not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in want.values()):
        raise ProtocolLockError(f"official_table_sha256 is missing or malformed: {want!r}")
    d = Path(tables_dir) if tables_dir is not None else ROOT / ot["tables_dir"]
    got = {}
    for fn, sha in want.items():
        if not (d / fn).exists():
            raise ProtocolLockError(f"official table {d / fn} not found")
        got[fn] = _sha256(d / fn)
        if got[fn] != sha:
            raise ProtocolLockError(f"{fn}: sha256 {got[fn]} != locked {sha}")
    t = pd.concat([pd.read_csv(d / "dx_mapping_scored.csv"), pd.read_csv(d / "dx_mapping_unscored.csv")])
    if len(t) != ot["scored_rows"] + ot["unscored_rows"] or not t["SNOMED CT Code"].is_unique:
        raise ProtocolLockError("official tables: unexpected row count or duplicate codes")
    t = t.set_index("SNOMED CT Code")
    for sec in ("primary_map", "zero_mapped"):
        for code, e in smap[sec].items():
            if int(code) not in t.index:
                raise ProtocolLockError(f"{sec} code {code} not in the official tables")
            r = t.loc[int(code)]
            if r["Abbreviation"] != e["abbr"] or r["Dx"] != e["dx"]:
                raise ProtocolLockError(f"{sec} {code}: ({e['abbr']}, {e['dx']}) != official "
                                        f"({r['Abbreviation']}, {r['Dx']})")
    for c in list(smap["sensitivity_broad_sttc"]) + list(smap["norm_proxy"]["codes"]):
        if int(c) not in t.index:
            raise ProtocolLockError(f"code {c} not in the official tables")
    return got


def verify_frozen_artifacts(lock_path: Path = FROZEN_LOCK, root: Path = ROOT) -> dict:
    """Frozen SQI estimator + Fold-9 SNR thresholds must match the committed lock (and the joblib must also match
    the digest the training run wrote into its meta JSON). Returns {path: sha256}; raises ProtocolLockError."""
    import yaml
    lock = yaml.safe_load(Path(lock_path).read_text(encoding="utf-8"))
    meta = json.loads((root / lock["meta_json"]).read_text(encoding="utf-8"))
    got = {}
    for rel, sha in lock["sha256"].items():
        f = root / rel
        if not f.exists():
            raise ProtocolLockError(f"frozen artifact {rel} not found")
        got[rel] = _sha256(f)
        if got[rel] != sha:
            raise ProtocolLockError(f"{rel}: sha256 {got[rel]} != locked {sha}")
    jl = "results/sqi/blind_sqi_estimator.joblib"
    if meta.get("joblib_sha256") != lock["sha256"][jl]:
        raise ProtocolLockError("estimator meta joblib_sha256 differs from the frozen lock")
    if meta.get("dirty") is not False or meta.get("commit") != lock["estimator_commit"]:
        raise ProtocolLockError("estimator meta is not from the locked clean commit")
    return got


def parse_dx(comments) -> list[int]:
    for line in comments or []:
        m = re.match(r"\s*Dx\s*:\s*(.*)$", line)
        if m:
            return [int(t) for t in re.split(r"[,\s]+", m.group(1).strip()) if t]
    return []


# ------------------------------------------------------------------------------------------- waveforms
def to_mv(sig: np.ndarray, units) -> np.ndarray:
    scale = np.array([1e-3 if str(u).lower() in ("uv", "µv", "microvolt") else 1.0 for u in units])
    return sig * scale[None, :]


def reorder_leads(sig: np.ndarray, names) -> np.ndarray:
    """(T, C) with header lead names -> (T, 12) in the project LEADS order (case-insensitive)."""
    up = [str(n).strip().upper() for n in names]
    try:
        idx = [up.index(l.upper()) for l in LEADS]
    except ValueError as e:
        raise ValueError(f"missing lead in {names}") from e
    return sig[:, idx]


def resample_to_100(sig: np.ndarray, fs: float) -> np.ndarray:
    """(T, 12) at fs -> (T', 12) at 100 Hz with scipy resample_poly (500 Hz: up 1, down 5)."""
    from scipy.signal import resample_poly
    fr = Fraction(FS_TARGET, int(round(fs))).limit_denominator(1000)
    if fr == 1:
        return sig.astype(np.float64)
    return resample_poly(sig.astype(np.float64), fr.numerator, fr.denominator, axis=0)


def prepare_waveform(sig: np.ndarray, fs: float, names, units):
    """Physical (T, C) record -> ((12, 1000) float32 in mV, status). status in {'ok', 'short'}."""
    n_win = int(round(WINDOW_S * fs))
    if sig.shape[0] < n_win:
        return None, "short"
    x = reorder_leads(to_mv(np.nan_to_num(sig[:n_win].astype(np.float64)), units), names)
    x = resample_to_100(x, fs)
    n100 = int(WINDOW_S * FS_TARGET)
    if x.shape[0] < n100:
        return None, "short"
    return x[:n100].T.astype(np.float32), "ok"


def load_record(hea_path: Path):
    import wfdb
    rec = wfdb.rdrecord(str(hea_path.with_suffix("")))
    return rec.p_signal, float(rec.fs), rec.sig_name, rec.units, parse_dx(rec.comments)


def load_cohort(data_dir: Path, smap: dict, max_records: int | None = None):
    """Union cohort of the primary map (R1-R4) and the R5 broad-STTC map. Returns
    dict(x (N,12,1000) mV, y (N,5) primary labels, y_broad (N,5), in_primary (N,) bool, names) + exclusion report.
    Primary analyses use in_primary records only; R5 uses every record with y_broad."""
    heas = sorted(Path(data_dir).rglob("*.hea"))
    if max_records:
        heas = heas[:max_records]
    xs, ys, yb, inp, names = [], [], [], [], []
    report = {"n_headers": len(heas), "short": [], "zero_mapped": [], "bad_leads": [], "longer_than_10s": 0}
    for h in heas:
        sig, fs, sn, units, codes = load_record(h)
        if sig.shape[0] > int(round(WINDOW_S * fs)):
            report["longer_than_10s"] += 1
        y = labels_from_codes(codes, smap)
        y_b = labels_from_codes(codes, smap, broad_sttc=True)
        if y_b is None:                       # zero-mapped under both maps (y_b is a superset of y)
            report["zero_mapped"].append(h.stem)
            continue
        try:
            x, st = prepare_waveform(sig, fs, sn, units)
        except ValueError:
            report["bad_leads"].append(h.stem)
            continue
        if st != "ok":
            report["short"].append(h.stem)
            continue
        xs.append(x), yb.append(y_b), names.append(h.stem)
        inp.append(y is not None)
        ys.append(y if y is not None else np.zeros(len(SUPERCLASSES), dtype=np.int8))
    report = {k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}
    report |= {"n_included": int(sum(inp)), "n_included_broad_sttc": len(xs),
               "zero_mapped_primary_only": int(len(xs) - sum(inp))}
    if not any(inp):
        raise RuntimeError("no evaluable records")
    return {"x": np.stack(xs), "y": np.stack(ys).astype(np.float32), "y_broad": np.stack(yb).astype(np.float32),
            "in_primary": np.array(inp, dtype=bool), "names": names}, report


# ------------------------------------------------------------------------------------------- noise
def record_seed(name: str, cond: str, base_seed: int = BASE_SEED) -> int:
    return int.from_bytes(hashlib.sha256(f"{name}|{cond}|{base_seed}".encode()).digest()[:8], "little")


def corrupt(x: np.ndarray, names, cond: str, bank) -> np.ndarray:
    from src.data.noise_injector import mix_at_snr, synth_12lead_noise
    snr = CONDITIONS[cond]
    if snr is None:
        return x.copy()
    out = np.empty_like(x)
    for i, (xi, nm) in enumerate(zip(x, names)):
        rng = np.random.default_rng(record_seed(nm, cond))
        n = synth_12lead_noise(bank, rng, "mixed", NOISE_PARTITION, xi.shape[-1], 0.0)
        out[i], _ = mix_at_snr(xi, n, snr)
    return out


# ------------------------------------------------------------------------------------------- metrics
def run_metrics(y, p, thr_clean, thr_routed=None) -> dict:
    from src.evaluation.metrics import auprc, auroc, calibration_intercept, calibration_slope, ece
    from src.evaluation.thresholding import lock_thresholds
    from src.sqi.routing import rates
    out = {"prevalence": {c: float(y[:, j].mean()) for j, c in enumerate(SUPERCLASSES)}}
    out["clean_locked"] = rates(y, p, thr_clean)
    if thr_routed is not None:
        out["blind_routed"] = rates(y, p, thr_routed)
    orc = lock_thresholds(y, p)
    out["oracle_georgia"] = rates(y, p, np.array([orc[c] for c in SUPERCLASSES]))
    for name, fn in (("auroc", auroc), ("auprc", auprc), ("cal_intercept", calibration_intercept),
                     ("cal_slope", calibration_slope), ("ece", ece)):
        out[name] = {c: float(fn(y[:, j].astype(int), p[:, j])) for j, c in enumerate(SUPERCLASSES)}
    out["mean_p"] = {c: float(p[:, j].mean()) for j, c in enumerate(SUPERCLASSES)}
    return out


def core_runs():
    return [RUNS / f"final_{m}_{r}_bce_s{s}" for m in MODELS for r in REGIMES for s in SEEDS]


# ------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--allow-external-eval", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--runs", nargs="*", type=Path, default=None, help="default: the 36 core runs")
    ap.add_argument("--synthetic-test", action="store_true",
                    help="harness self-test on synthetic records only: allows a null table hash and a custom "
                         "--audit-log; never valid for real G12EC data")
    ap.add_argument("--audit-log", type=Path, default=None)
    a = ap.parse_args(argv)
    from src.data.external_seal import begin_external_session, end_external_session, require_external_access

    smap = load_map()
    if a.allow_external_eval is not True:     # refuse before any lock check, data access or audit write
        from src.data.external_seal import ExternalSealError
        raise ExternalSealError("pass --allow-external-eval explicitly")
    if not a.synthetic_test and a.audit_log is not None:
        raise SystemExit("--audit-log is only allowed with --synthetic-test")
    # protocol locks are checked BEFORE the seal opens, so a mismatch never consumes an audited session
    if not a.data_dir.is_dir() or next(a.data_dir.rglob("*.hea"), None) is None:
        raise SystemExit(f"no WFDB headers under {a.data_dir}; refusing before opening the external seal")
    locks = {"frozen_artifacts": verify_frozen_artifacts()}
    if not a.synthetic_test:
        locks["official_tables"] = verify_official_tables(smap)
    git = begin_external_session(a.allow_external_eval, DATASET if not a.synthetic_test else "synthetic_test",
                                 context=f"experiments.eval_external_georgia data_dir={a.data_dir.name}",
                                 audit_log=a.audit_log)
    try:
        require_external_access(DATASET if not a.synthetic_test else "synthetic_test")
        return _evaluate(a, smap, git, locks)
    finally:
        end_external_session()


def _evaluate(a, smap, git, locks) -> int:
    import joblib
    import torch
    import yaml
    from experiments.eval_test_fold10 import load_model, predict
    from src.data.dataset import zscore
    from src.data.noise_injector import NoiseBank
    from src.sqi.features import extract_features
    from src.sqi.routing import LEVELS, route_thresholds
    from src.utils.precision import resolve_precision
    from src.utils.seed import seed_everything

    t0 = time.perf_counter()
    cohort, report = load_cohort(a.data_dir, smap, a.max_records or None)
    bank = NoiseBank.load()
    xs = {c: corrupt(cohort["x"], cohort["names"], c, bank) for c in CONDITIONS}
    est = joblib.load(ROOT / "results" / "sqi" / "blind_sqi_estimator.joblib")
    snr_hat = {c: est.predict(extract_features(x)) for c, x in xs.items()}
    frozen = json.loads((ROOT / "results" / "sqi" / "fold9_snr_thresholds.json").read_text(encoding="utf-8"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prec = resolve_precision("bf16", dev)
    xt = {c: torch.from_numpy(np.stack([zscore(r) for r in x])) for c, x in xs.items()}
    inp = cohort["in_primary"]
    y = cohort["y"][inp]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "preds").mkdir(exist_ok=True)
    dataset = DATASET if not a.synthetic_test else "synthetic_test"
    np.savez_compressed(a.out / "cohort.npz", names=np.array(cohort["names"]), y=cohort["y"], y_broad=cohort["y_broad"],
                        in_primary=inp, **{f"snr_hat__{c}": v.astype(np.float32) for c, v in snr_hat.items()})
    results = {}
    for run in (a.runs or core_runs()):
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        seed_everything(int(cfg["experiment"]["seed"]), True)
        model = load_model(run, cfg, dev)
        thr = json.loads((run / "thresholds_fold9.json").read_text(encoding="utf-8"))
        thr_clean = np.array([thr["clean_fold9"]["thresholds"][c] for c in SUPERCLASSES])
        grid = frozen["runs"].get(run.name)
        tgrid = None if grid is None else np.array([[grid[f"{lv:g}"][c] for c in SUPERCLASSES] for lv in LEVELS])
        results[run.name] = {}
        save = {"thr_clean": thr_clean}
        for c in CONDITIONS:
            p = 1.0 / (1.0 + np.exp(-predict(model, xt[c], prec, dev).astype(np.float64)))
            routed = None if tgrid is None else route_thresholds(tgrid, snr_hat[c], "interp")
            results[run.name][c] = run_metrics(y, p[inp], thr_clean, None if routed is None else routed[inp])
            save[f"probs__{c}"] = p.astype(np.float32)
            if routed is not None:
                save[f"thr_routed__{c}"] = routed
        np.savez_compressed(a.out / "preds" / f"{run.name}.npz", **save)
        del model
    summary = {"dataset": dataset, "commit": git["commit"], "locks": locks,
               "cohort": report, "noise_partition": NOISE_PARTITION, "conditions": list(CONDITIONS),
               "snr_hat_mean": {c: float(v[inp].mean()) for c, v in snr_hat.items()},
               "seconds": round(time.perf_counter() - t0, 1), "runs": results}
    (a.out / "external_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"cohort": report, "n_runs": len(results), "out": str(a.out)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

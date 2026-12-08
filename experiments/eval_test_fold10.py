"""Phase 6 frozen-threshold inference (D-60). Fold 10 is evaluated ONLY with --split test --allow-sealed-test.

For every run in the 51-run inventory (36 core `final_*` + 15 ablation `ablation_*`), loads the frozen `best.pt`,
predicts every evaluation condition of the run's own config (clean, mixed_snr, mixed SNR grid, the band-passed
`*_bp` conditions) plus the PTB-XL native-noisy subset mask, and writes, next to the untouched Fold-9 files:
  test_preds.npz     same schema as val_preds.npz
  test_metrics.json  same schema as val_metrics.json, computed with the FROZEN thresholds_fold9.json
                     (no re-locking, no bootstrap here: Phase 6 CIs come from experiments/phase6_stats.py)
Fold-10 noise comes from the NSTDB TEST partition only (dataset split pairing: test folds <-> test noise).
--include-single-noise adds bw / ma / em at 0 and -6 dB for the 18 core noise-aware runs.

Guards (in this order; nothing touches Fold 10 or the audit log before all of them pass):
  1. --split test without --allow-sealed-test -> exit 2 (SealedTestError), no data loaded, no audit entry.
  2. inventory: all 51 runs present with the 7 files, env_meta dirty false, 3 threshold policies -> else exit 3.
  3. git working tree clean (dirty false) -> else exit 3.
  4. exactly ONE audit entry for the whole invocation (src.data.seal.begin_test_session).
Resume-safe: a run whose test_metrics.json already parses and whose test_preds.npz holds every condition is skipped.

Pre-unlock dry run (no seal involvement): --split val re-runs the same inference path on Fold 9 and checks the
predictions against the stored val_preds.npz (writes nothing into run directories).

Usage:
  python -m experiments.eval_test_fold10 --inventory-only
  python -m experiments.eval_test_fold10 --split val --runs final_resnet1d18_noise_aware_bce_s42 --max-records 256
  python -m experiments.eval_test_fold10 --split test --allow-sealed-test [--include-single-noise]   (Phase 6B only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_ablation import ABLATIONS, run_id as ablation_run_id  # noqa: E402
from src.evaluation.phase6_plan import MODELS, SEEDS  # noqa: E402

REGIMES = ("clean", "noise_aware")
ABLATION_MODELS = {"fa_loss": ("resnet1d18", "tcn", "bimamba2"), "bandpass_train": ("resnet1d18", "tcn")}
RUN_FILES_P6 = ("config.yaml", "env_meta.json", "train_history.csv", "val_preds.npz", "thresholds_fold9.json",
                "val_metrics.json", "best.pt")
POLICIES_REQUIRED = ("clean_fold9", "mixed_snr_fold9", "clean_fold9_bp")
SINGLE_NOISE = tuple((nt, s) for nt in ("bw", "ma", "em") for s in (0.0, -6.0))
TEST_FILES = ("test_preds.npz", "test_metrics.json")


# ============================================================================ inventory
def core_ids() -> list[str]:
    return [f"final_{m}_{r}_bce_s{s}" for m in MODELS for r in REGIMES for s in SEEDS]


def ablation_ids() -> list[str]:
    return [ablation_run_id(m, ab, s) for ab in ABLATIONS for m in ABLATION_MODELS[ab] for s in SEEDS]


def inventory_ids() -> list[str]:
    return core_ids() + ablation_ids()


def single_noise_ids() -> list[str]:
    return [f"final_{m}_noise_aware_bce_s{s}" for m in MODELS for s in SEEDS]


def check_run(d: Path) -> list[str]:
    probs = []
    if not d.is_dir():
        return [f"{d.name}: missing directory"]
    for f in RUN_FILES_P6:
        if not (d / f).exists() or (d / f).stat().st_size == 0:
            probs.append(f"{d.name}: missing/empty {f}")
    if probs:
        return probs
    meta = json.loads((d / "env_meta.json").read_text(encoding="utf-8"))
    if meta.get("dirty") is not False:
        probs.append(f"{d.name}: env_meta dirty={meta.get('dirty')}")
    if len(str(meta.get("commit", ""))) != 40:
        probs.append(f"{d.name}: env_meta commit not a full hash")
    if meta.get("precision", "bf16") != "bf16":
        probs.append(f"{d.name}: precision {meta.get('precision')}")
    thr = json.loads((d / "thresholds_fold9.json").read_text(encoding="utf-8"))
    for pol in POLICIES_REQUIRED:
        if pol not in thr or len(thr[pol].get("thresholds", {})) != 5:
            probs.append(f"{d.name}: thresholds_fold9.json lacks {pol}")
    return probs


def inventory(runs_root: Path) -> tuple[list[str], list[str]]:
    ids = inventory_ids()
    problems = [p for rid in ids for p in check_run(Path(runs_root) / rid)]
    return ids, problems


# ============================================================================ conditions
def snr_tag(s: float) -> str:
    return f"mixed_{int(s):+d}dB"


def conditions_for(cfg: dict, single_noise: bool = False) -> dict[str, tuple]:
    """Same condition set (and names) as Trainer.evaluate_fold9, optionally + single-artifact conditions."""
    ev = cfg["eval"]
    conds: dict[str, tuple] = {"clean": (None, None, False), "mixed_snr": ("mixed", "cycle", False)}
    for s in ev["snr_grid"]:
        conds[snr_tag(s)] = ("mixed", float(s), False)
    for base in ev.get("bandpass_conditions", []):
        nt, snr, _ = conds[base]
        conds[f"{base}_bp"] = (nt, snr, True)
    if single_noise:
        for nt, s in SINGLE_NOISE:
            conds[f"{nt}_{int(s):+d}dB"] = (nt, float(s), False)
    return conds


class ConditionCache:
    """Materialises each condition once (noise is seeded per record, so every run sees identical inputs)."""

    def __init__(self, split: str, max_records: int | None = None, base_seed: int = 0, rho: float = 0.0):
        from src.data.noise_injector import NoiseBank
        from src.data.ptbxl import PROCESSED, LazyMemmap, load_metadata, load_scp_statements, quality_flags, \
            superclass_labels
        import pandas as pd
        self.split, self.max_records, self.base_seed, self.rho = split, max_records, base_seed, rho
        self.meta = load_metadata()
        self.labels = superclass_labels(self.meta, load_scp_statements())
        cache = PROCESSED / "ptbxl_100hz.npy"
        self.signals = LazyMemmap(cache)
        self.sig_ids = pd.read_csv(cache.with_suffix(".index.csv"))["ecg_id"].values
        self.bank = NoiseBank.load()
        self._qf = quality_flags(self.meta)
        self.store: dict[tuple, tuple] = {}
        self.build_seconds: dict[str, float] = {}

    def dataset(self, nt, snr, bp):
        from src.data.dataset import PTBXLNoiseDataset
        return PTBXLNoiseDataset(self.signals, self.sig_ids, self.meta, self.labels, self.split,
                                 self.bank if nt else None, nt, snr, rho=self.rho, base_seed=self.base_seed,
                                 bandpass=bp, allow_sealed_test=(self.split == "test"))

    def get(self, name: str, spec: tuple):
        import torch
        if spec not in self.store:
            t0 = time.perf_counter()
            ds = self.dataset(*spec)
            n = len(ds) if self.max_records is None else min(len(ds), self.max_records)
            xs, ys = zip(*(ds[i] for i in range(n)))
            self.store[spec] = (torch.stack(xs), torch.stack(ys), ds.ids[:n], ds.patient_ids[:n])
            self.build_seconds[name] = round(time.perf_counter() - t0, 2)
        return self.store[spec]

    def native_noisy(self, ids) -> np.ndarray:
        return self._qf.loc[ids, "any_quality_flag"].values.astype(bool)


# ============================================================================ inference
def load_model(run: Path, cfg: dict, device):
    import os
    import torch
    from src.models.registry import build_model
    name = cfg["model"]["name"]
    kw = dict(cfg["models"].get(name, {}))
    if name == "bimamba2":
        kw["ssm_backend"] = os.environ.get("ECG_SSM_BACKEND") or kw.get("ssm_backend", "pytorch")
    model = build_model(name, **kw).to(device)
    state = torch.load(run / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict(model, x, precision, device, batch: int = 256) -> np.ndarray:
    import torch
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = x[i:i + batch].to(device, non_blocking=True)
            with precision.autocast():
                outs.append(model(xb).float().cpu())
    return torch.cat(outs).numpy()


def run_conditions(run: Path, cache: ConditionCache, single_noise: bool) -> tuple[dict, dict, dict]:
    import torch
    import yaml
    from src.utils.precision import resolve_precision
    from src.utils.seed import seed_everything
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["experiment"]["seed"])
    seed_everything(seed, True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = resolve_precision("bf16", device)
    model = load_model(run, cfg, device)
    preds, timings, ref = {}, {}, None
    for name, spec in conditions_for(cfg, single_noise).items():
        t0 = time.perf_counter()
        x, y, ids, pids = cache.get(name, spec)
        logits = predict(model, x, precision, device)
        preds[name] = {"logits": logits, "probs": 1 / (1 + np.exp(-logits))}
        if ref is None:
            ref = (ids, pids, y.numpy())
        assert np.array_equal(ref[0], ids) and np.array_equal(ref[2], y.numpy())
        timings[name] = round(time.perf_counter() - t0, 2)
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return preds, timings, {"ids": ref[0], "pids": ref[1], "y": ref[2], "cfg": cfg}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_outputs_complete(run: Path, expected_conds) -> bool:
    try:
        tm = json.loads((run / "test_metrics.json").read_text(encoding="utf-8"))
        z = np.load(run / "test_preds.npz", allow_pickle=False)
        have = {str(c) for c in z["conditions"]}
        return bool(tm.get("conditions")) and set(expected_conds) <= have
    except Exception:
        return False


def write_test_outputs(run: Path, preds: dict, info: dict, cache: ConditionCache, git: dict) -> dict:
    from src.evaluation.report import build_val_metrics
    from src.utils.run_io import load_val_preds, read_json, save_val_preds, write_json
    thr_path = run / "thresholds_fold9.json"
    before = sha256(thr_path)
    save_val_preds(run, info["ids"], info["pids"], info["y"], preds,
                   subsets={"native_noisy": cache.native_noisy(info["ids"])}, filename="test_preds.npz")
    tp = load_val_preds(run, "test_preds.npz")       # metrics from the stored file (single source of truth)
    thr = read_json(thr_path)                        # FROZEN Fold-9 thresholds
    ev = info["cfg"]["eval"]
    tm = build_val_metrics(tp, thr, ci_conditions=(),
                           subset_conditions=tuple(ev.get("subset_conditions", ["clean"])))
    assert sha256(thr_path) == before, "thresholds_fold9.json changed"
    tm["provenance"] = {"split": "test", "folds": [10], "noise_partition": "nstdb test",
                        "thresholds": "thresholds_fold9.json (frozen, not re-locked)",
                        "thresholds_sha256": before, "eval_commit": git["commit"], "eval_dirty": git["dirty"],
                        "train_commit": read_json(run / "env_meta.json")["commit"], "precision": "bf16",
                        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    write_json(run / "test_metrics.json", tm)
    return tm


def dry_run_compare(run: Path, preds: dict, info: dict) -> dict:
    """Fold-9 replay: max |prob difference| per condition against the stored val_preds.npz rows."""
    from src.utils.run_io import load_val_preds
    vp = load_val_preds(run)
    n = len(info["ids"])
    assert np.array_equal(vp["record_ids"][:n], info["ids"])
    return {c: float(np.max(np.abs(vp["preds"][c]["probs"][:n] - preds[c]["probs"]))) for c in preds
            if c in vp["preds"]}


# ============================================================================ main
def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--allow-sealed-test", action="store_true", default=False)
    ap.add_argument("--inventory-only", action="store_true", help="check the 51-run inventory and exit")
    ap.add_argument("--runs", nargs="+", help="subset of run ids (default: all 51)")
    ap.add_argument("--include-single-noise", action="store_true",
                    help="bw/ma/em at 0 and -6 dB for the 18 core noise-aware runs")
    ap.add_argument("--max-records", type=int, help="dry-run/tests only: first N records per condition")
    ap.add_argument("--runs-root", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--report", help="dry-run: write the comparison summary JSON here")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    from src.data import seal
    from src.utils.run_io import git_info
    runs_root = Path(a.runs_root)

    if a.split == "test" and not a.inventory_only and a.allow_sealed_test is not True:
        try:
            seal.require_test_access(False, context="experiments.eval_test_fold10")
        except seal.SealedTestError as e:
            print(f"REFUSED: {e}", flush=True)
            return 2

    ids, problems = inventory(runs_root)
    print(f"inventory: {len(ids)} runs expected (36 core + 15 ablation); problems: {len(problems)}", flush=True)
    for p in problems:
        print(f"  {p}", flush=True)
    if a.inventory_only:
        return 0 if not problems else 3
    if a.split == "test":
        if a.max_records is not None:
            print("REFUSED: --max-records is a dry-run option", flush=True)
            return 3
        if problems:
            print("REFUSED: inventory incomplete", flush=True)
            return 3
        git = git_info()
        if git.get("dirty") is not False:
            print(f"REFUSED: git tree not clean (dirty={git.get('dirty')})", flush=True)
            return 3
    else:
        git = git_info()

    targets = a.runs or ids
    unknown = [r for r in targets if r not in ids]
    if unknown:
        print(f"REFUSED: not in the Phase 6 inventory: {unknown}", flush=True)
        return 3
    sn_ids = set(single_noise_ids()) if a.include_single_noise else set()

    if a.split == "test":
        seal.begin_test_session(True, context=f"experiments.eval_test_fold10 runs={len(targets)} "
                                              f"single_noise={a.include_single_noise} commit={git['commit']}")
    cache = ConditionCache(a.split, a.max_records)
    report, t_all = {}, time.perf_counter()
    try:
        for rid in targets:
            run = runs_root / rid
            if a.split == "test":
                import yaml
                cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
                if test_outputs_complete(run, conditions_for(cfg, rid in sn_ids)):
                    print(f"[skip] {rid} (test outputs complete)", flush=True)
                    continue
            t0 = time.perf_counter()
            preds, timings, info = run_conditions(run, cache, rid in sn_ids)
            if a.split == "test":
                write_test_outputs(run, preds, info, cache, git)
                report[rid] = {"seconds": round(time.perf_counter() - t0, 1), "conditions": len(preds)}
            else:
                diffs = dry_run_compare(run, preds, info)
                report[rid] = {"seconds": round(time.perf_counter() - t0, 1), "max_abs_prob_diff": diffs,
                               "n_records": int(len(info["ids"]))}
            print(f"[done] {rid} {report[rid]['seconds']} s", flush=True)
    finally:
        if a.split == "test":
            seal.end_test_session()
    summary = {"split": a.split, "runs": report, "condition_build_seconds": cache.build_seconds,
               "total_seconds": round(time.perf_counter() - t_all, 1), "commit": git.get("commit")}
    if a.report:
        Path(a.report).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

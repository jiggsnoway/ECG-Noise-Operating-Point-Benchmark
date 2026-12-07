"""Resume-safe driver for the Phase 5 deterministic ablation runs (D-58; Fold 9 evaluation only, Fold 10 sealed).

Ablations (each changes exactly one key of the frozen tuned config; configs/ablations/, scripts/make_ablation_configs.py):
  fa_loss         noise_aware regime, experiment.loss = fa_asymmetric  -> run id ablation_<model>_noise_aware_fa_s<seed>
  bandpass_train  clean regime, data.bandpass_train = true             -> run id ablation_<model>_clean_bp_s<seed>

The 'ablation_' prefix keeps these runs out of every core table (aggregate_val / compare_baselines read final_* only).
Same mechanics as run_final: verified runs are skipped, one subprocess per run (exit code checked), per-run logs in
logs/ablation_<...>.log, keep-awake guard for the whole batch.

Usage: python -m experiments.run_ablation --models resnet1d18 tcn --ablations fa_loss bandpass_train [--seeds 42 123 456]
       python -m experiments.run_ablation --models bimamba2 --ablations fa_loss          (Phase 5B, D-59)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHORT = {"resnet1d18": "resnet18", "tcn": "tcn", "transformer1d": "transformer1d", "bilstm": "bilstm",
         "s4d": "s4d", "bimamba2": "bimamba2"}
CORE_SEEDS = (42, 123, 456)
ABLATIONS = {
    "fa_loss": {"regime": "noise_aware", "tag": "fa", "key": ("experiment", "loss"),
                "from": "bce", "to": "fa_asymmetric"},
    "bandpass_train": {"regime": "clean", "tag": "bp", "key": ("data", "bandpass_train"),
                       "from": False, "to": True},
}


def ablation_config_path(model: str, ablation: str) -> Path:
    s = ABLATIONS[ablation]
    return ROOT / "configs" / "ablations" / f"{SHORT[model]}_{s['regime']}_{s['tag']}.yaml"


def run_id(model: str, ablation: str, seed: int) -> str:
    s = ABLATIONS[ablation]
    return f"ablation_{model}_{s['regime']}_{s['tag']}_s{seed}"


def plan(models, ablations, seeds) -> list[tuple[str, Path]]:
    out = []
    for ab in ablations:
        for m in models:
            cfg = ablation_config_path(m, ab)
            if not cfg.exists():
                raise FileNotFoundError(f"ablation config missing: {cfg}")
            out += [(run_id(m, ab, s), cfg, m, s) for s in seeds]
    return out


def _run_all(jobs, RUNS, is_run_verified) -> list:
    summary = []
    for rid, cfg, model, seed in jobs:
        if is_run_verified(RUNS / rid):
            print(f"[skip] {rid} (verified val_metrics.json present)", flush=True)
            summary.append((rid, "skipped", 0, 0.0))
            continue
        log = ROOT / "logs" / f"{rid}.log"
        cmd = [sys.executable, "-u", "-m", "experiments.train", "--config", str(cfg.relative_to(ROOT).as_posix()),
               "--model", model, "--seed", str(seed), "--exp-id", rid, "--skip-if-complete"]
        print(f"[run ] {rid} -> {log.name}", flush=True)
        t0 = time.perf_counter()
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        dt = time.perf_counter() - t0
        ok = rc == 0 and is_run_verified(RUNS / rid)
        print(f"[{'done' if ok else 'FAIL'}] {rid} exit={rc} {dt / 60:.1f} min", flush=True)
        summary.append((rid, "ok" if ok else "FAILED", rc, dt))
    return summary


def main(argv=None) -> int:
    from src.utils.run_io import RUNS, is_run_verified
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, choices=sorted(SHORT))
    ap.add_argument("--ablations", nargs="+", required=True, choices=sorted(ABLATIONS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(CORE_SEEDS))
    a = ap.parse_args(argv)
    jobs = plan(a.models, a.ablations, a.seeds)
    from src.utils.keep_awake import keep_awake
    with keep_awake(f"ablation runs {' '.join(a.models)}"):
        summary = _run_all(jobs, RUNS, is_run_verified)
    print("\nSUMMARY")
    for rid, st, rc, dt in summary:
        print(f"  {rid:45s} {st:8s} exit={rc} {dt / 60:6.1f} min")
    return 0 if all(s in ("ok", "skipped") for _, s, _, _ in summary) else 1


if __name__ == "__main__":
    sys.exit(main())

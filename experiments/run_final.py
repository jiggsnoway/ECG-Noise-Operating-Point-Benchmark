"""Resume-safe driver for the deterministic final runs (Fold 9 evaluation only; Fold 10 sealed).

For each (regime, seed): run id = final_<model>_<regime>_<loss>_s<seed>, config = configs/tuned/<short>_<regime>.yaml.
A run whose directory already holds a verified val_metrics.json is skipped; an incomplete directory is
quarantined to results/runs/_incomplete/ and re-run. Each run is a separate Python process (clean GPU
state, exit code checked), logged to logs/final_<run id>.log.

Usage: python -m experiments.run_final --model resnet1d18 [--seeds 42 123 456] [--regime {clean,noise_aware,all}]
  --regime clean / noise_aware runs one regime's 3 seeds (chunked execution, D-57); both chunks must launch from the
  same clean commit. --regimes clean noise_aware (list form) is kept for backward compatibility.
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


def main(argv=None) -> int:
    from src.utils.run_io import RUNS, is_run_verified
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(CORE_SEEDS))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--regime", choices=["clean", "noise_aware", "all"], default=None,
                   help="default all (clean, then noise_aware)")
    g.add_argument("--regimes", nargs="+", choices=["clean", "noise_aware"], default=None)
    ap.add_argument("--loss", default="bce")
    a = ap.parse_args(argv)
    a.regimes = resolve_regimes(a.regime, a.regimes)
    from src.utils.keep_awake import keep_awake
    with keep_awake(f"final runs {a.model}"):   # Modern Standby suspended the 3A-2 batch; see src/utils/keep_awake.py
        summary = _run_all(a, RUNS, is_run_verified)
    print("\nSUMMARY")
    for rid, st, rc, dt in summary:
        print(f"  {rid:45s} {st:8s} exit={rc} {dt / 60:6.1f} min")
    return 0 if all(s in ("ok", "skipped") for _, s, _, _ in summary) else 1


def resolve_regimes(regime: str | None, regimes: list[str] | None) -> list[str]:
    if regimes:
        return list(regimes)
    return ["clean", "noise_aware"] if regime in (None, "all") else [regime]


def _run_all(a, RUNS, is_run_verified) -> list:
    summary = []
    for regime in a.regimes:
        cfg = ROOT / "configs" / "tuned" / f"{SHORT[a.model]}_{regime}.yaml"
        if not cfg.exists():
            raise FileNotFoundError(f"tuned config missing: {cfg}")
        for seed in a.seeds:
            rid = f"final_{a.model}_{regime}_{a.loss}_s{seed}"
            if is_run_verified(RUNS / rid):
                print(f"[skip] {rid} (verified val_metrics.json present)", flush=True)
                summary.append((rid, "skipped", 0, 0.0))
                continue
            log = ROOT / "logs" / f"final_{rid.removeprefix('final_')}.log"
            cmd = [sys.executable, "-u", "-m", "experiments.train", "--config", str(cfg.relative_to(ROOT)),
                   "--model", a.model, "--seed", str(seed), "--loss", a.loss, "--exp-id", rid, "--skip-if-complete"]
            print(f"[run ] {rid} -> {log.name}", flush=True)
            t0 = time.perf_counter()
            with open(log, "w", encoding="utf-8") as f:
                rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
            dt = time.perf_counter() - t0
            ok = rc == 0 and is_run_verified(RUNS / rid)
            print(f"[{'done' if ok else 'FAIL'}] {rid} exit={rc} {dt / 60:.1f} min", flush=True)
            summary.append((rid, "ok" if ok else "FAILED", rc, dt))
    return summary


if __name__ == "__main__":
    sys.exit(main())

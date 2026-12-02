"""Train one model and evaluate it on Fold 9 (Fold 10 stays sealed).

Examples:
  python -m experiments.train --config configs/base_noise_aware.yaml --model resnet1d18 --seed 42
  python -m experiments.train --config configs/base_noise_aware.yaml --model bimamba2 --epochs 1 --smoke-test

--eval-split test is refused unless --allow-sealed-test is given (not used before Phase 6).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ENGINE_VERSION = 3  # 3 = Phase 3A-1 (clean_fold9_bp policy, native-noisy subset, HPO trial mode)


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--loss", choices=["bce", "fa_asymmetric"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--n-boot", type=int)
    ap.add_argument("--max-train-batches", type=int, help="debug/tests only: cap batches per epoch")
    ap.add_argument("--smoke-test", action="store_true", help="save under results/runs/smoke_<exp_id>/")
    ap.add_argument("--hpo-trial", action="store_true",
                    help="HPO trial: cudnn.benchmark=True, <= 15 epochs, no final 12-condition eval / bootstraps; "
                         "writes hpo_result.json (best Fold-9 selection macro-AUROC + wall-clock)")
    ap.add_argument("--exp-id", help="fixed run id (no timestamp); enables resume-safe skipping")
    ap.add_argument("--skip-if-complete", action="store_true",
                    help="with --exp-id: skip if the run dir already holds a verified val_metrics.json")
    ap.add_argument("--eval-split", choices=["val", "test"], default="val")
    ap.add_argument("--allow-sealed-test", action="store_true", default=False)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse(argv)
    from src.data.seal import require_test_access
    if args.eval_split == "test":
        require_test_access(args.allow_sealed_test, context="experiments.train --eval-split test")
        raise SystemExit("Fold 10 evaluation is not implemented before Phase 6.")

    cfg = load_config(args.config)
    if args.model: cfg["model"]["name"] = args.model
    if args.seed is not None: cfg["experiment"]["seed"] = args.seed
    if args.loss: cfg["experiment"]["loss"] = args.loss
    if args.epochs is not None: cfg["optim"]["epochs"] = args.epochs
    if args.workers is not None: cfg["data"]["num_workers"] = args.workers
    if args.n_boot is not None: cfg["eval"]["n_boot"] = args.n_boot
    if args.max_train_batches is not None: cfg["data"]["max_train_batches"] = args.max_train_batches
    if args.smoke_test:
        cfg["optim"]["warmup_epochs"] = min(cfg["optim"]["warmup_epochs"], 1)
        cfg["save_checkpoint"] = False
    cfg["smoke_test"] = bool(args.smoke_test)
    cfg["hpo_trial"] = bool(args.hpo_trial)
    cfg["engine_version"] = ENGINE_VERSION
    cfg["source_config"] = str(Path(args.config).as_posix())

    from src.training.trainer import Trainer
    from src.utils.run_io import RUNS, is_run_verified, make_exp_id, quarantine_incomplete, run_dir
    e = cfg["experiment"]
    if args.exp_id:
        exp_id = args.exp_id
        existing = RUNS / exp_id
        if existing.exists():
            if is_run_verified(existing) and args.skip_if_complete:
                print(f"skip: {exp_id} already has a verified val_metrics.json", flush=True)
                return 0
            print(f"quarantined incomplete run -> {quarantine_incomplete(existing)}", flush=True)
    else:
        prefix = "hpo" if args.hpo_trial else None
        exp_id = make_exp_id(cfg["model"]["name"], e["regime"], e["loss"], int(e["seed"]), args.smoke_test, prefix)
    out = run_dir(exp_id)
    cfg["exp_id"] = exp_id
    print(f"run dir: {out}", flush=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = Trainer(cfg, out).run()
    fw = [w for w in caught if issubclass(w.category, FutureWarning)]
    for w in caught:
        print(f"WARNING captured: {w.category.__name__}: {w.message} ({Path(w.filename).name}:{w.lineno})", flush=True)
    print(f"done: {res} | FutureWarnings={len(fw)} | warnings={len(caught)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

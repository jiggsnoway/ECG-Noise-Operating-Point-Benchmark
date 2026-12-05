"""Bounded, resume-safe, model-agnostic HPO on Fold 9 (Fold 10 is never touched).

Two stages per architecture (decision D-20, identical budget for every architecture):
  1. noise_aware : N trials (default 10) over lr, weight_decay, dropout, warmup_epochs, min_lr_ratio
                   TPE sampler (first 5 trials random), median pruning from epoch 6 (epochs 1-5 protected).
  2. clean       : M trials (default 4) regularisation check. lr / warmup / min_lr fixed to the stage-1 winner;
                   weight_decay and dropout tuned; trial 0 = the stage-1 winner's (wd, dropout) so the clean
                   regime always evaluates the noise-tuned configuration as one candidate.
Each trial = HPO trial mode (cudnn.benchmark=True, <= 15 epochs, no final eval / bootstraps), seed 42.
Objective = best Fold-9 macro-AUROC on the regime's selection set (mixed-SNR for noise_aware, clean for clean).

Storage: results/hpo/<model>_<stage>.db (Optuna, resume-safe), trial logs results/hpo/<model>_hpo.csv,
per-trial dirs results/hpo/trials/<model>_<stage>_tNN/ (config.yaml, train_history.csv, hpo_result.json).
Winners: configs/tuned/<short>_noise_aware.yaml and configs/tuned/<short>_clean.yaml.

Usage:
  python -m experiments.hpo --model resnet1d18 --stage noise_aware --n-trials 10
  python -m experiments.hpo --model resnet1d18 --stage clean --n-trials 4
  python -m experiments.hpo --model resnet1d18 --project-final          # projection only (no --stage given)
  python -m experiments.hpo --model bimamba2                            # --stage all: 10 noise-aware, then 4 clean

Chunked execution (Phase 4B-2, D-57): --stop-after-trials N pauses a stage once its study holds >= N finished
(COMPLETE + PRUNED) trials; re-running the same command with a larger N (or without it) resumes the SAME study.
Tuned configs are written only when a stage reaches its full budget. The TPE sampler state is pickled after every
trial (results/hpo/<model>_<stage>_sampler.pkl, git-ignored; Optuna's documented resume method), so a resumed
study samples exactly what an uninterrupted session would have sampled.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import pickle
import sys
import time
from pathlib import Path

import optuna
import pandas as pd
import yaml
from optuna.trial import TrialState

ROOT = Path(__file__).resolve().parents[1]
HPO_DIR = ROOT / "results" / "hpo"
TUNED_DIR = ROOT / "configs" / "tuned"
HPO_SEED = 42
SAMPLER_SEED = 0
PRUNE_WARMUP_EPOCHS = 6      # MedianPruner(n_warmup_steps=6): no pruning decision before epoch 6
PRUNE_STARTUP_TRIALS = 3     # median needs >= 3 finished trials
TPE_STARTUP_TRIALS = 5
SHORT = {"resnet1d18": "resnet18", "tcn": "tcn", "transformer1d": "transformer1d", "bilstm": "bilstm",
         "s4d": "s4d", "bimamba2": "bimamba2"}
BASE = {"noise_aware": ROOT / "configs" / "base_noise_aware.yaml", "clean": ROOT / "configs" / "base_clean.yaml"}

# Search space (shared by all architectures; every model exposes a `dropout` kwarg).
SPACE = {
    "lr": ("log", 3e-4, 3e-3),
    "weight_decay": ("log", 1e-5, 1e-1),
    "dropout": ("float", 0.0, 0.3),
    "warmup_epochs": ("int", 0, 3),
    "min_lr_ratio": ("log", 1e-3, 1e-1),
}
CLEAN_TUNED = ("weight_decay", "dropout")


def load_yaml(p: Path) -> dict:
    with open(p, encoding="utf-8-sig") as f:
        return yaml.safe_load(f)


def suggest(trial: optuna.Trial, names) -> dict:
    out = {}
    for n in names:
        kind, lo, hi = SPACE[n]
        if kind == "log":
            out[n] = trial.suggest_float(n, lo, hi, log=True)
        elif kind == "float":
            out[n] = trial.suggest_float(n, lo, hi)
        else:
            out[n] = trial.suggest_int(n, lo, hi)
    return out


def apply_params(cfg: dict, model: str, params: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    for k in ("lr", "weight_decay", "warmup_epochs", "min_lr_ratio"):
        if k in params:
            cfg["optim"][k] = params[k]
    if "dropout" in params:
        cfg["models"].setdefault(model, {})["dropout"] = float(params["dropout"])
    return cfg


def sampler_path(model: str, stage: str) -> Path:
    return HPO_DIR / f"{model}_{stage}_sampler.pkl"


def save_sampler(study: optuna.Study, model: str, stage: str) -> None:
    """Persist the sampler (incl. its RNG state) after every trial, atomically."""
    p = sampler_path(model, stage)
    tmp = p.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(study.sampler, f)
    os.replace(tmp, p)


def study_for(model: str, stage: str) -> optuna.Study:
    HPO_DIR.mkdir(parents=True, exist_ok=True)
    db = HPO_DIR / f"{model}_{stage}.db"
    storage = f"sqlite:///{db.as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=SAMPLER_SEED, n_startup_trials=TPE_STARTUP_TRIALS)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=PRUNE_STARTUP_TRIALS, n_warmup_steps=PRUNE_WARMUP_EPOCHS)
    study = optuna.create_study(study_name=f"{model}_{stage}", storage=storage, direction="maximize",
                                sampler=sampler, pruner=pruner, load_if_exists=True)
    sp = sampler_path(model, stage)
    if sp.exists() and study.get_trials(deepcopy=False):     # resume: continue the saved sampler state
        with open(sp, "rb") as f:
            study.sampler = pickle.load(f)
    return study


def fail_stale_trials(study: optuna.Study) -> None:
    """Trials left RUNNING by an interrupted session are marked FAIL (they do not count toward the budget)."""
    for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study.tell(t.number, state=TrialState.FAIL)
        print(f"marked stale trial {t.number} as FAIL", flush=True)


def n_done(study: optuna.Study) -> int:
    return len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED)))


def run_trial(model: str, stage: str, cfg: dict, trial: optuna.Trial) -> float:
    from src.training.trainer import Trainer
    from src.utils.run_io import write_config

    out = HPO_DIR / "trials" / f"{model}_{stage}_t{trial.number:02d}"
    if out.exists():
        import shutil
        shutil.rmtree(out)  # only ever a previous FAILED/interrupted attempt of this same trial number
    out.mkdir(parents=True)
    cfg = copy.deepcopy(cfg)
    cfg["hpo_trial"] = True
    cfg["exp_id"] = out.name
    cfg["engine_version"] = 3
    cfg["experiment"]["seed"] = HPO_SEED
    cfg["model"]["name"] = model

    def cb(epoch: int, auroc: float):
        trial.report(auroc, epoch)
        if trial.should_prune():
            trial.set_user_attr("pruned_at_epoch", epoch)
            raise optuna.TrialPruned()

    t0 = time.perf_counter()
    trainer = Trainer(cfg, out, epoch_callback=cb)
    write_config(out, cfg)
    try:
        res = trainer.run()
    finally:
        trial.set_user_attr("wall_s", round(time.perf_counter() - t0, 1))
        trial.set_user_attr("gpu_temp_max_c", max(trainer.gpu_temps) if trainer.gpu_temps else None)
    trial.set_user_attr("best_epoch", res["best_epoch"])
    trial.set_user_attr("epochs_run", res["epochs_run"])
    trial.set_user_attr("peak_vram_gb", res["peak_vram_gb"])
    return float(res["best_val_macro_auroc"])


def write_csv(model: str) -> Path:
    rows = []
    for stage in ("noise_aware", "clean"):
        db = HPO_DIR / f"{model}_{stage}.db"
        if not db.exists():
            continue
        st = study_for(model, stage)
        for t in st.get_trials(deepcopy=False):
            hist = HPO_DIR / "trials" / f"{model}_{stage}_t{t.number:02d}" / "train_history.csv"
            last = int(pd.read_csv(hist)["epoch"].max()) if hist.exists() and hist.stat().st_size > 60 else None
            rows.append({"model": model, "stage": stage, "trial": t.number, "state": t.state.name,
                         "value_best_fold9_macro_auroc": t.value,
                         "last_reported_auroc": (t.intermediate_values[max(t.intermediate_values)]
                                                 if t.intermediate_values else None),
                         "epochs_run": t.user_attrs.get("epochs_run", last),
                         "pruned_at_epoch": t.user_attrs.get("pruned_at_epoch"),
                         "best_epoch": t.user_attrs.get("best_epoch"),
                         "wall_s": t.user_attrs.get("wall_s"), "gpu_temp_max_c": t.user_attrs.get("gpu_temp_max_c"),
                         "peak_vram_gb": t.user_attrs.get("peak_vram_gb"),
                         **{f"p_{k}": v for k, v in t.params.items()},
                         **{f"fixed_{k}": v for k, v in t.user_attrs.items() if k.startswith("fixed_")}})
    out = HPO_DIR / f"{model}_hpo.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def best_params(model: str, stage: str) -> dict:
    st = study_for(model, stage)
    return {**{k.replace("fixed_", ""): v for k, v in st.best_trial.user_attrs.items() if k.startswith("fixed_")},
            **st.best_trial.params}


def save_tuned(model: str, stage: str, params: dict, value: float) -> Path:
    cfg = apply_params(load_yaml(BASE[stage]), model, params)
    cfg["model"]["name"] = model
    cfg["tuning"] = {"stage": stage, "selected_params": params, "best_fold9_selection_macro_auroc": value,
                     "hpo_csv": f"results/hpo/{model}_hpo.csv", "hpo_seed": HPO_SEED,
                     "note": "HPO trials ran <= 15 epochs (cudnn.benchmark); final runs use optim.epochs with "
                             "early stopping, deterministic cuDNN."}
    TUNED_DIR.mkdir(parents=True, exist_ok=True)
    out = TUNED_DIR / f"{SHORT[model]}_{stage}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out


def run_stage(model: str, stage: str, n_trials: int, stop_after: int | None = None) -> bool:
    """Run a stage up to its budget (or pause at `stop_after` finished trials). Returns True if the stage is
    complete (tuned config written), False if paused."""
    if stage == "clean" and not (TUNED_DIR / f"{SHORT[model]}_noise_aware.yaml").exists():
        raise RuntimeError(f"clean stage needs the completed noise_aware stage of {model} "
                           "(configs/tuned/<short>_noise_aware.yaml is written only at its full budget)")
    base = load_yaml(BASE[stage])
    study = study_for(model, stage)
    fail_stale_trials(study)
    fixed: dict = {}
    names = list(SPACE)
    if stage == "clean":
        na = best_params(model, "noise_aware")
        fixed = {k: na[k] for k in SPACE if k not in CLEAN_TUNED}
        names = list(CLEAN_TUNED)
        if len(study.get_trials(deepcopy=False)) == 0:
            study.enqueue_trial({k: na[k] for k in CLEAN_TUNED})
    target = n_trials if stop_after is None else min(n_trials, stop_after)
    remaining = target - n_done(study)
    print(f"[{model}/{stage}] done {n_done(study)}/{n_trials}; running {max(0, remaining)} trial(s)"
          + (f" (chunk: stop after {target})" if target < n_trials else ""), flush=True)
    t_stage = time.perf_counter()
    while n_done(study) < target:
        trial = study.ask()
        params = suggest(trial, names)
        for k, v in fixed.items():
            trial.set_user_attr(f"fixed_{k}", v)
        cfg = apply_params(base, model, {**fixed, **params})
        try:
            val = run_trial(model, stage, cfg, trial)
            study.tell(trial, val)
            save_sampler(study, model, stage)
            print(f"  trial {trial.number}: COMPLETE auroc={val:.4f} params={params}", flush=True)
        except optuna.TrialPruned:
            study.tell(trial, state=TrialState.PRUNED)
            save_sampler(study, model, stage)
            print(f"  trial {trial.number}: PRUNED at epoch {trial.user_attrs.get('pruned_at_epoch')}", flush=True)
        except Exception as e:  # recorded as FAIL, not counted; re-raised so the problem is visible
            study.tell(trial, state=TrialState.FAIL)
            save_sampler(study, model, stage)
            write_csv(model)
            raise
        write_csv(model)
    print(f"[{model}/{stage}] stage wall-clock this session: {time.perf_counter() - t_stage:.0f} s", flush=True)
    if n_done(study) < n_trials:
        done = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        best = f"{max(t.value for t in done):.4f}" if done else "n/a"
        print(f"[{model}/{stage}] PAUSED at {n_done(study)}/{n_trials} finished trials (best so far {best}); "
              "no tuned config written. Re-run to resume the same study.", flush=True)
        return False
    bp = best_params(model, stage)
    path = save_tuned(model, stage, bp, study.best_value)
    print(f"[{model}/{stage}] best auroc={study.best_value:.4f} params={bp} -> {path}", flush=True)
    return True


def project_final(model: str, det_factor: float = 1.65, patience: int = 9, max_epochs: int = 50,
                  eval_overhead_s: float = 300.0, det_epoch_sec: float | None = None) -> None:
    """Projection for the 6 final runs from HPO epoch times. det_factor = deterministic / benchmark-mode epoch
    time (Phase 2 measurement for ResNet18: 12.2 s vs 7.4 s incl. validation). det_epoch_sec, if given, is a
    measured deterministic epoch time for this model (e.g. S4D 45.9 s, computational_feasibility.md §9.2) and
    replaces the scaled HPO median."""
    df = pd.read_csv(HPO_DIR / f"{model}_hpo.csv")
    ep = []
    for _, r in df.iterrows():
        h = HPO_DIR / "trials" / f"{model}_{r['stage']}_t{int(r['trial']):02d}" / "train_history.csv"
        if h.exists():
            e = pd.read_csv(h)["epoch_sec"]
            ep += list(e.iloc[1:])  # drop epoch 1 (worker start-up)
    hpo_med = float(pd.Series(ep).median())
    sec = det_epoch_sec if det_epoch_sec else hpo_med * det_factor
    print(f"[{model}] HPO median epoch {hpo_med:.1f} s (benchmark mode, epochs >= 2); deterministic epoch used: "
          f"{sec:.1f} s ({'measured' if det_epoch_sec else f'x{det_factor} ResNet18 factor'})", flush=True)
    done = df[df["state"] == "COMPLETE"]
    be = float(done["best_epoch"].median()) if len(done) else max_epochs
    exp_epochs = min(max_epochs, be + patience)  # rough: finals use warmup + ReduceLROnPlateau (D-38), early stop 9, max 50 (D-44)
    per_run_exp = exp_epochs * sec + 30 + eval_overhead_s
    per_run_max = max_epochs * sec + 30 + eval_overhead_s
    print(f"[{model}] projected deterministic epoch ~{sec:.1f} s; per run expected ~{per_run_exp / 60:.1f} min "
          f"(~{exp_epochs:.0f} epochs) / max {per_run_max / 60:.1f} min; 6 runs expected ~{6 * per_run_exp / 3600:.2f} h, "
          f"max {6 * per_run_max / 3600:.2f} h", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", choices=["noise_aware", "clean", "all"],
                    help="default: all (noise_aware then clean); omitted together with --project-final = "
                         "projection only")
    ap.add_argument("--n-trials", type=int, help="budget of a single stage (default 10 noise_aware / 4 clean)")
    ap.add_argument("--stop-after-trials", type=int,
                    help="pause the stage once its study has >= N finished (COMPLETE + PRUNED) trials")
    ap.add_argument("--project-final", action="store_true")
    ap.add_argument("--det-epoch-sec", type=float, help="measured deterministic epoch time for the projection")
    a = ap.parse_args(argv)
    if a.stage is None:
        a.stage = None if a.project_final else "all"
    if a.stage == "all" and a.n_trials:
        ap.error("--n-trials applies to a single stage; --stage all uses the protocol budget 10 + 4")
    if a.stop_after_trials is not None and a.stop_after_trials < 1:
        ap.error("--stop-after-trials must be >= 1")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if a.stage:
        from src.utils.keep_awake import keep_awake
        stages = ["noise_aware", "clean"] if a.stage == "all" else [a.stage]
        with keep_awake(f"HPO {a.model}/{a.stage}"):
            for st in stages:
                n = a.n_trials or (10 if st == "noise_aware" else 4)
                if not run_stage(a.model, st, n, a.stop_after_trials):
                    break                    # paused: the next stage needs this one complete
    if a.project_final:
        project_final(a.model, det_epoch_sec=a.det_epoch_sec)
    return 0


if __name__ == "__main__":
    sys.exit(main())

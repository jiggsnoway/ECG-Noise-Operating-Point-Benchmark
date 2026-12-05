# Phase 4B-1a Report: S4D bounded HPO (local RTX 4050)

**Date:** 2026-12-05 · **Status:** complete. Stopped before Phase 4B-1b; no S4D final run was started.
**Fold 10 sealed:** `--allow-sealed-test` was never passed, and `logs/test_unlock_audit.log` does not exist.
**Decisions:** D-53 (Phase 4A gate decisions) and D-54 (Phase 4B placement and split) in `docs/decision_log.md`.
**Code commit for the HPO:** `97dc9e1`. The tree was clean at launch and 144 tests passed.

Source of every number below:
- `results/hpo/s4d_hpo.csv`
- `results/hpo/trials/s4d_*/{train_history.csv,hpo_result.json,config.yaml}`
- `logs/hpo_s4d.log` (git-ignored)
- Windows System event log

## 1. Protocol (identical to the four Phase 3 baselines)
- **Search space** (`experiments/hpo.py`, unchanged since Phase 3A):

  | Parameter | Range |
  |---|---|
  | lr | log 3e-4 to 3e-3 |
  | weight_decay | log 1e-5 to 1e-1 |
  | dropout | 0 to 0.3 |
  | warmup_epochs | integer 0 to 3 |
  | min_lr_ratio | log 1e-3 to 1e-1 |

- **Trial budget:** 10 noise-aware trials, then 4 clean trials. The clean stage tunes only weight_decay and dropout, with the other three fixed to the noise-aware winner. Its first trial is enqueued with that winner's values.
- **Training:** ≤ 15-epoch cosine trials. TPE sampler (seed 0, 5 start-up trials). MedianPruner with 3 start-up trials and no decision before epoch 6.
- **Selection:** HPO seed 42. Selection metric is Fold-9 macro AUROC on the `mixed_snr` condition.
- **Model:** fused S4D layer (D-48), 1,575,173 parameters. Precision bf16 (`config.yaml`: `precision.name: bf16`, `matches_protocol: true`).
- **What the tuned configs carry into the finals:**
  - `epochs: 50`;
  - `scheduler: reduce_on_plateau`, with factor 0.5, patience 3, threshold 1e-4 (relative) and min_lr 1e-6;
  - `early_stopping.patience: 9`.

## 2. Results
| Stage | Trials completed / pruned | Best Fold-9 macro AUROC | Selected hyperparameters |
|---|---|---|---|
| Noise-aware | 5 / 5 (pruned at epochs 6, 8, 8, 7, 8) | **0.9022** (trial 5, best epoch 15) | lr 7.01e-4, weight_decay 1.01e-3, dropout 0.190, warmup_epochs 0, min_lr_ratio 0.0159 |
| Clean | 4 / 0 | **0.9041** (trial 3, best epoch 7) | weight_decay 4.95e-4, dropout 0.194. lr, warmup and min_lr_ratio fixed as in the noise-aware row |

- **Search-space boundaries:**
  - `warmup_epochs = 0` sits on the lower edge of its integer range (0 to 3). ResNet18 also chose 0; Bi-LSTM and the Transformer chose 3; TCN chose 1.
  - Every continuous parameter is inside its range.
  - lr 7.0e-4 sits 0.37 decades above the lower edge and 0.63 below the upper.
- **Flat landscape:**
  - The five completed noise-aware trials span 0.9007 to 0.9022, a gap of 0.0015.
  - The four clean trials span 0.9036 to 0.9041.
- **Clean models peak early:**
  - All clean trials peaked at epoch 6 or 7 and ended 15 epochs at 0.887 to 0.891.
  - Noise-aware trials peaked at epoch 12 to 15; three of five peaked at the 15-epoch cap.

Tuned configs: `configs/tuned/s4d_noise_aware.yaml`, `configs/tuned/s4d_clean.yaml`. Trial table: `results/hpo/s4d_hpo.csv`.

## 3. Cost, thermals and standby check
- **Wall-clock: 2.48 h in total** (12:33:29 to 15:02:14).
  - Noise-aware stage: 5,762 s.
  - Clean stage: 3,154 s.
- **Epoch time:**
  - Epochs 2 onward: median 48.5 s, range 45.8 to 52.0 s, over 158 epochs.
  - Epoch 1: 67.6 to 86.4 s (data-loader start-up and cuDNN benchmark).
- **Peak VRAM:** 1.22 GB (completed trials).
- **GPU temperature:**
  - Idle before launch: 42 °C.
  - Per-trial mean: 49.8 to 51.5 °C.
  - Per-trial maximum: 50 to 53 °C.
- **Standby check: no stalls.**
  - No epoch from epoch 2 onward exceeded 52.0 s.
  - Trial wall times add up to within 8 s (noise-aware) and 7 s (clean) of each stage's wall-clock, so no gap between trials.
  - The System log shows Kernel-Power 506 ×3 and 507 ×2 in the window (display-idle Modern Standby entries). No epoch was inflated, so training ran through them, as in 3B-1 and 3B-2.
  - The app keep-awake hold and `src/utils/keep_awake.py` were both active.

## 4. Projection for Phase 4B-1b (6 deterministic finals)
`experiments.hpo --project-final --det-epoch-sec 45.9` uses S4D's measured deterministic epoch from `computational_feasibility.md` §9.2, not the ResNet18 factor.
- Expected epochs: median best epoch of the completed trials (12) plus the patience of 9 = about 21 per run.
- **Per run:** expected ~21.6 min, maximum 43.8 min (50 epochs).
- **6 runs:** expected ~2.16 h, maximum 4.38 h.
- **Caveat:** that median mixes the two regimes. Noise-aware trials were still improving at the 15-epoch cap, so noise-aware finals will likely run longer than 21 epochs and clean finals shorter. A realistic planning range is about 2.2 to 3.3 h, with 4.4 h as the hard ceiling. That range is an estimate, not a measurement.

## 5. Gate checks
- `logs/test_unlock_audit.log`: absent.
- No run was written to `results/runs/`. HPO trials live in `results/hpo/trials/s4d_*`; checkpoints are not kept.
- The tuned configs, HPO CSV, trial files, this report and `PROJECT_STATUS.md` are committed together. The Optuna DB and `logs/*.log` are git-ignored (CLAUDE.md rule 9).

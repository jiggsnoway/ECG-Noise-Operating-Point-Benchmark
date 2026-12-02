# Phase 2 Report — Training / Evaluation Engine, Fold-9 Thresholding, DataLoader Fix, Smoke Test

**Date:** 2026-12-02 · **Status:** complete, stopped at gate. No HPO and no multi-epoch training were run. **Fold 10 stayed sealed**: no unlock was ever recorded (`logs/test_unlock_audit.log` does not exist).

## What was built
| Component | File(s) |
|---|---|
| Metrics: per-class + macro AUROC, AUPRC, F1, Brier, ECE (15 bins), calibration slope and intercept (IRLS on clipped logits), FAR@95%Sens + achieved sensitivity | `src/evaluation/metrics.py` |
| Fold-9 threshold locking (largest τ with sens ≥ 0.95; tie-safe), `clean_fold9` + `mixed_snr_fold9` policies, threshold bootstrap | `src/evaluation/thresholding.py` |
| Patient-level bootstrap (resampling unit = `patient_id`, 1,000 resamples) | `src/evaluation/bootstrap.py` |
| Threshold / metric JSON builders (pure functions of `val_preds.npz`) | `src/evaluation/report.py` |
| Zero-phase 4th-order Butterworth 0.5–40 Hz (SOS + `sosfiltfilt`), toggled per dataset | `src/preprocessing/filters.py` |
| Fold-10 seal (`--allow-sealed-test`, strict `is True`, audit log) | `src/data/seal.py`, `src/data/dataset.py`, `experiments/train.py` |
| Run store (6 files per run) | `src/utils/run_io.py` |
| Trainer: bf16 `torch.amp.autocast` (no GradScaler), AdamW, warmup + cosine, grad clipping, early stopping on the Fold-9 macro-AUROC of the regime's selection set, deterministic seeding | `src/training/trainer.py`, `src/utils/seed.py` |
| Losses: BCE, false-alarm-aware asymmetric focal | `src/training/losses.py` |
| CLI with `--smoke-test` (→ `results/runs/smoke_<exp_id>/`) | `experiments/train.py` |
| Configs for all 6 architectures | `configs/base_clean.yaml`, `configs/base_noise_aware.yaml` |

## 1. pytest
**95 passed, 0 failed, 0 skipped** (`logs/pytest_phase2.log`): `test_leakage_and_snr.py` 47, `test_models.py` 15, `test_filters.py` 2, `test_phase2_engine.py` 31.

## 2. Windows exit-code-9 root cause (D-28)
`0xC0000409` crash at interpreter shutdown, caused by **cuDNN LSTM inter-layer dropout state**. The low byte of `0xC0000409` is 9, which is the code the job runner reported. DataLoader workers were not involved. Fixed by stacking single-layer LSTMs with an explicit `nn.Dropout` (same parameter count). Full evidence: `logs/phase2_exit_crash_evidence.txt`. After the fix, the exact command that had crashed 3 of 3 times exits 0, and both smoke CLIs exit 0.

## 3. Smoke tests (noise-aware, seed 42)
| | ResNet18-1D (2 epochs) | BiMamba-2 (1 epoch) |
|---|---|---|
| Exit code | 0 | 0 |
| FutureWarnings / warnings captured | 0 / 0 | 0 / 0 |
| Epoch time | ep1 31.9 s (incl. one-off worker start-up), ep2 12.2 s | 172.8 s (train 160.2 s) |
| Fold-9 eval (12 conditions) | 66 s | 130 s |
| Wall clock (incl. 1,000-resample bootstraps) | 201.7 s | 399.6 s |
| Peak VRAM (train) | 0.12 GB | 3.13 GB |
| 6 run files | all present, non-empty | all present, non-empty |
| Round-trip (recompute == stored JSON, ≤ 1e-6) | pass | — |

Smoke metrics come from 1–2-epoch models and are **not results**.

## 4. HYP Fold-9 threshold bootstrap (1,000 patient-level resamples, n_pos = 268)
| Run | Policy | τ | 95% CI | Width | Relative width |
|---|---|---|---|---|---|
| ResNet18 | clean_fold9 | 0.0200 | [0.0141, 0.0260] | 0.0119 | 60% |
| ResNet18 | mixed_snr_fold9 | 0.0206 | [0.0145, 0.0368] | 0.0223 | 108% |
| BiMamba-2 | clean_fold9 | 0.0373 | [0.0336, 0.0396] | 0.0060 | 16% |
| BiMamba-2 | mixed_snr_fold9 | 0.0341 | [0.0321, 0.0379] | 0.0058 | 17% |

## 5. Issues and recommendations before Phase 3
1. **Thresholds do not transfer from unfiltered to band-passed input.** On smoke models at −6 dB, band-pass at inference raised AUROC (ResNet 0.863 → 0.871; BiMamba-2 0.841 → 0.862) but also raised FAR@95 with clean-locked thresholds (0.728 → 0.788; 0.657 → 0.800), because sensitivity jumped to ~0.99 (score shift). Recommendation: treat the classical filter as a full pipeline. Add a `clean_fold9_bp` threshold policy, locked on band-passed Fold 9, for every filtered condition; for the filter baseline, also train a `bandpass_train=True` variant of the clean regime.
2. **Direction of threshold drift.** Under noise, achieved sensitivity rose above 0.95 and FAR rose with it. On these smoke models, drift inflated false alarms rather than misses. This is the effect H4 tests.
3. **HYP threshold uncertainty.** The relative 95% CI width of the HYP threshold reached 108% (ResNet, mixed-SNR policy). Recommendation for Phase 6: propagate threshold uncertainty into the test FAR CI by re-locking the threshold inside each Fold-9 bootstrap replicate, not only resampling Fold 10.
4. **HPO trial mode.** Skip the 12-condition final evaluation and the bootstraps in HPO trials (saves 2.5–4 min per trial, ≈ 10–16 h over the HPO budget).
5. **Determinism cost.** Deterministic cuDNN roughly doubles conv-model epoch time. Proposal: HPO trials run with `cudnn.benchmark=True` (non-deterministic, faster); the 72 final 3-seed runs run deterministic.
6. **Timing variability.** Repeated benchmarks varied up to ~2× for fast models (thermal state / background apps). Keep the laptop plugged in and close GPU-using apps during Phase 3.
7. Sanity check only: 2-epoch ResNet18 already reaches clean Fold-9 macro-AUROC 0.891, on track towards the published ~0.92–0.93 range.

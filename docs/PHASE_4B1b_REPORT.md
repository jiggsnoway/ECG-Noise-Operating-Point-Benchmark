# Phase 4B-1b Report: S4D 6 deterministic final runs (local RTX 4050)

**Date:** 2026-12-05 · **Status:** complete. Stopped before Phase 4B-2; BiMamba-2 was not started.
**Fold 10 sealed:** `--allow-sealed-test` was never passed, and `logs/test_unlock_audit.log` does not exist.

Sources (no number below is hand-computed):
- `results/runs/final_s4d_*/{env_meta.json,train_history.csv,val_metrics.json}`
- `results/tables/phase4b1_{val,train,sens}_s4d.csv`, `phase4b1_val_s4d_summary.md`
- `results/tables/phase4b1_val_5models.{csv,md}`
- Windows System event log

## 1. Provenance and verification
- **Batch:** `python -m experiments.run_final --model s4d`, launched on commit `1776f9d` with a clean tree. Nothing in the repo was touched during the batch.
- **All six runs passed every check:**
  - exit 0 and status `ok`;
  - all 7 files present (`config.yaml`, `env_meta.json`, `train_history.csv`, `val_preds.npz`, `thresholds_fold9.json`, `val_metrics.json`, `best.pt`);
  - `env_meta.json` shows commit `1776f9d27a10594709aa99cf9eb8d7812a57883a` with `dirty: false`.
- **Configuration recorded in `env_meta.json`:**
  - precision `bf16`, which matches the protocol;
  - `ssm_backend` null (S4D has no backend switch);
  - scheduler `reduce_on_plateau`.
- **Tests:** pytest passed in full (§6).

## 2. Cost, thermals and standby check
- **Batch wall-clock: 115.3 min** (17:14:39 to 19:10:00). The six per-run times add up to the same 115.3 min, so there was no gap between runs.
- **Epoch time:**
  - Epochs 2 onward: median 47.0 s, range 45.9 to 47.6 s, over 118 epochs.
  - Epoch 1: 63.3 to 66.0 s (data-loader start-up).
  - The full 16-condition Fold-9 evaluation took 83 to 86 s per run.
- **Peak VRAM:** 1.215 GB in every run.
- **GPU temperature:** per-run mean 49.6 to 50.7 °C, per-run maximum 50 to 52 °C.
- **Standby check: no stalls.**
  - No epoch from epoch 2 onward exceeded 47.6 s.
  - The System log shows one display-idle Kernel-Power 506/507 pair (17:17:19 to 17:17:39, 20 s) early in clean s42. No epoch slowed down.
  - The script keep-awake guard and the app keep-awake hold were both active.
- **Against the Phase 4B-1a projection:** the forecast was 2.16 h expected (range 2.2 to 3.3 h, ceiling 4.38 h); the measured time was 1.92 h.

## 3. Training dynamics (`phase4b1_train_s4d.csv`)
| Run | Epochs run | Best epoch | LR cuts at epoch | Final LR | Best Fold-9 sel. AUROC |
|---|---|---|---|---|---|
| clean s42 | 15 | 6 | 10, 14 | 1.75e-4 | 0.9028 |
| clean s123 | 18 | 9 | 13, 17 | 1.75e-4 | 0.9025 |
| clean s456 | 19 | 10 | 14, 18 | 1.75e-4 | 0.9036 |
| noise-aware s42 | 27 | 18 | 16, 22, 26 | 8.77e-5 | 0.9005 |
| noise-aware s123 | 22 | 13 | 17, 21 | 1.75e-4 | 0.8987 |
| noise-aware s456 | 23 | 14 | 18, 22 | 1.75e-4 | 0.8996 |

- Every run stopped early. The longest ran 27 epochs, so no run came near the 50-epoch cap.
- The peak LR was 7.01e-4 (warmup 0).
- **Clean S4D overfits quickly.**
  - Training loss fell to 0.04 to 0.10.
  - Validation loss bottomed at about 0.32 at the best epoch and ended at 0.49 to 0.65.
  - The noise-aware runs overfit less: final training loss 0.12 to 0.15, final validation loss 0.38 to 0.44.

## 4. Five-model Fold-9 comparison
The full table, with all band-passed views and per-class blocks, is `results/tables/phase4b1_val_5models.md`. Values are mean over 3 seeds; ± standard deviation is in the source table. FAR is FAR@95%Sens, macro over MI/STTC/CD/HYP, at locked `clean_fold9` thresholds unless marked.

### Clean-trained models
| Metric | ResNet18 | TCN | Transformer | Bi-LSTM | S4D |
|---|---|---|---|---|---|
| Clean AUROC | 0.9056 | **0.9118** | 0.8969 | 0.9093 | 0.9030 |
| 0 dB / −6 dB AUROC | 0.8556 / 0.7770 | **0.8679 / 0.7819** | 0.8392 / 0.7486 | 0.8545 / 0.7550 | 0.8262 / 0.7055 |
| Clean / 0 dB / −6 dB FAR | 0.415 / 0.676 / 0.852 | 0.391 / 0.804 / 0.955 | 0.442 / 0.701 / 0.899 | 0.408 / 0.658 / 0.893 | 0.415 / 0.650 / 0.726 |
| BP 0 / −6 dB FAR, `clean_fold9_bp` thr | 0.652 / 0.816 | 0.704 / 0.916 | 0.724 / 0.920 | 0.552 / 0.791 | 0.741 / 0.910 |
| Cal. slope, clean / −6 dB | 0.77 / 1.09 | 0.80 / 1.54 | 0.77 / 0.74 | 0.79 / 0.88 | 0.74 / **0.55** |
| ECE, clean / −6 dB | 0.045 / 0.174 | 0.041 / 0.168 | 0.044 / 0.159 | 0.043 / 0.164 | 0.048 / 0.170 |
| Native-noisy AUROC / FAR | 0.903 / 0.421 | 0.907 / 0.410 | 0.888 / 0.460 | 0.901 / 0.419 | 0.894 / 0.427 |

### Noise-aware models
| Metric | ResNet18 | TCN | Transformer | Bi-LSTM | S4D |
|---|---|---|---|---|---|
| Clean AUROC | 0.9062 | 0.9114 | 0.9042 | **0.9129** | 0.9081 |
| 0 dB / −6 dB AUROC | 0.8958 / 0.8780 | **0.9012 / 0.8853** | 0.8838 / 0.8502 | 0.8983 / 0.8806 | 0.8944 / 0.8750 |
| Clean / 0 dB / −6 dB FAR | 0.401 / 0.449 / 0.563 | 0.389 / 0.470 / 0.617 | 0.414 / 0.505 / 0.627 | 0.383 / 0.463 / 0.597 | 0.406 / 0.471 / 0.586 |
| BP 0 / −6 dB FAR, `clean_fold9_bp` thr | 0.463 / 0.601 | 0.452 / 0.600 | 0.532 / 0.687 | 0.451 / 0.605 | 0.460 / 0.603 |
| Cal. slope, clean / −6 dB | 0.83 / 1.09 | 0.78 / 1.14 | 0.77 / 0.93 | 0.75 / 0.94 | 0.69 / 0.85 |
| ECE, clean / −6 dB | 0.043 / 0.049 | 0.041 / 0.041 | 0.035 / 0.035 | 0.046 / 0.051 | 0.049 / 0.050 |
| Native-noisy AUROC / FAR | 0.906 / 0.399 | 0.907 / 0.396 | 0.899 / 0.423 | 0.908 / 0.383 | 0.904 / 0.406 |

**Band-passed views (D-46).** Per-class sensitivity at the band-passed views is in the two D-46 blocks of `phase4b1_val_5models.md`. For clean-trained S4D at band-passed −6 dB with `clean_fold9_bp` thresholds:
- NORM sensitivity is 0.126 ± 0.138 and HYP 0.896.
- MI, STTC and CD are all ≥ 0.996.
- So the band-passed FAR of 0.910 comes with near-total loss of NORM.
- Noise-aware S4D keeps every class at ≥ 0.948 at band-passed −6 dB.

## 5. S4D per-class sensitivity at locked `clean_fold9` thresholds (`phase4b1_sens_s4d.csv`)
| Regime | View | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|
| clean | clean | 0.951 | 0.951 | 0.951 | 0.952 | 0.952 |
| clean | 0 dB | 0.749 ± 0.134 | 0.985 | 0.954 ± 0.059 | 0.948 | 0.820 ± 0.060 |
| clean | −6 dB | 0.448 ± 0.253 | 0.994 | **0.879 ± 0.137** | **0.925 ± 0.029** | **0.607 ± 0.146** |
| noise-aware | clean | 0.951 | 0.950 | 0.951 | 0.952 | 0.952 |
| noise-aware | 0 dB | 0.962 | 0.949 | 0.961 | 0.952 | 0.957 |
| noise-aware | −6 dB | 0.963 | 0.961 | 0.970 | 0.945 | 0.971 |

## 6. Verification
- **pytest: 144 passed, 0 failed, 0 skipped** (`logs/pytest_4b1b.log`, 216 s). The round-trip test checked the newest final run, `final_s4d_noise_aware_bce_s456`.
- **Test fix during this phase.** The first post-batch run failed one test (143 passed, 1 failed): `test_cloud_runner_guards`.
  - It assumed `configs/tuned/s4d_*.yaml` did not exist. Since 4B-1a committed them, the cloud runner correctly hit its next guard, which refuses tuned configs that are not in the bundle, and the expected message no longer matched.
  - The test now uses a temporary root and checks both guards (configs missing, and configs present but not bundled). No pipeline code changed.
  - The test was edited after the batch had exited, so all six runs keep `1776f9d` with `dirty: false`.
- `logs/test_unlock_audit.log`: absent.
- No final run of any other model was created or changed.

## 7. Findings before Phase 4B-2
1. **Clean-trained S4D is the most noise-fragile of the five models in AUROC.**
   - Its 0 dB and −6 dB AUROC (0.826 and 0.706) are the lowest of the five.
   - It has the largest seed spread (−6 dB standard deviation 0.026).
   - It also overfits fastest (§3).
2. **Its low clean-trained −6 dB FAR (0.726, the lowest of the five) does not mean robustness.** Other clean-trained models fire on noise: MI, STTC and CD sensitivity rise to ≥ 0.97 and NORM collapses. Clean-trained S4D instead loses sensitivity on disease classes:
   - STTC 0.879 and CD 0.925, both below the 0.95 operating point;
   - HYP 0.607.
   Fewer alarms come from missed disease, which is exactly the case D-40 guards against.
3. **Calibration under noise: clean-trained S4D drifts over-confident, like the Transformer but further.**
   - −6 dB calibration slope 0.55 ± 0.22 (seeds 0.77 / 0.56 / 0.33), against Transformer 0.74 and TCN 1.54 (under-confident).
   - This adds to the D-47 Phase 6 calibration-drift analysis.
4. **Band-pass filtering at inference helps clean-trained S4D's AUROC but not its alarm rate.**
   - −6 dB AUROC goes from 0.706 to 0.777, but FAR goes from 0.726 to 0.910 with NORM at 0.126.
   - Filtering removes the "silence" behaviour but not the false alarms.
5. **Noise-aware training brings S4D into the baseline pack, not ahead of it.**
   - Clean AUROC 0.908: third, behind Bi-LSTM 0.913 and TCN 0.911.
   - −6 dB AUROC 0.875: fourth, ahead of the Transformer only.
   - −6 dB FAR 0.586: second, behind ResNet18 0.563. S4D's seed standard deviation (0.059) is larger than the gaps to its neighbours.
   - Per-class sensitivity holds at ≥ 0.945 at −6 dB.
   - This is the first SSM data point. Whether a selective SSM (BiMamba-2) changes the picture is the Phase 4B-2 question.
6. **Cost:** a 47 s epoch and 1.2 GB VRAM give a 1.9 h batch, the longest of the five so far.
   - ResNet18 took 44.6 min, the Transformer 64.3 min and Bi-LSTM 84.3 min.
   - TCN's batch time was inflated by standby, but its median epoch was 19–24 s.

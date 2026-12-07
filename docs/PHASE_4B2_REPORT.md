# Phase 4B-2.3 / 4B-2.4 Report: BiMamba-2 6 deterministic final runs and the 6-model Fold-9 comparison

**Dates:** 2026-12-06 (4B-2.3, clean) and 2026-12-07 (4B-2.4, noise-aware) · **Status:** complete. Phase 4 ends here; no Phase 5 work was started.
**Fold 10 sealed:** `--allow-sealed-test` was never passed, and `logs/test_unlock_audit.log` does not exist.
**All numbers are Fold-9 validation observations** (Fold 9 is also the threshold-locking and early-stopping fold). They are not test results; Fold 10 is evaluated only in Phase 6.

Sources (no number below is hand-computed):
- `results/runs/final_bimamba2_*/{env_meta.json,train_history.csv,val_metrics.json}`
- `results/tables/phase4b2_{val,train,sens}_bimamba2.csv`, `phase4b2_val_bimamba2_summary.md`, `phase4b2_sens_bimamba2.md`
- `results/tables/phase4_val_6models.{csv,md}` (`experiments.compare_baselines` over the six per-model tables); −6 dB calibration slopes from the six per-model `*_val_*.csv` tables
- Windows System event log
- HPO: `docs/PHASE_4B2_HPO_REPORT.md`

## 1. Provenance and verification
- **Two batches from one commit (D-57):** `run_final --model bimamba2 --regime clean`, then `--regime noise_aware`, both launched on `6fc8ff5` with an empty `git status --porcelain`. Nothing in the repo was created or changed from the first launch until the second batch had exited.
- **All six runs passed every check:** exit 0, status `ok`; all 7 files; `env_meta.json` shows commit `6fc8ff5d5f9e1480dd1abd95ef5159197294cb02` with `dirty: false`, precision `bf16`, `ssm_backend: pytorch`, torch 2.11.0+cu128, RTX 4050, scheduler `reduce_on_plateau`.
- **Metric round trip:** for each clean run, thresholds and metrics recomputed in memory from `val_preds.npz` matched `thresholds_fold9.json` and `val_metrics.json` exactly (max |diff| 0; criterion ≤ 1e-6). The pytest round trip covers the newest run, `final_bimamba2_noise_aware_bce_s456` (§6).

## 2. Cost, thermals and standby check
| | Clean batch (4B-2.3) | Noise-aware batch (4B-2.4) |
|---|---|---|
| Window | 2026-12-06 18:50:10 – 21:31:09 | 2026-12-07 15:06:46 – 18:21:07 |
| Batch wall-clock | 161.0 min | 194.4 min |
| Per-run wall-clock | 61.7 / 52.6 / 45.4 min | 65.2 / 65.3 / 62.4 min |
| Deterministic epoch, epochs ≥ 2: median (range) | 157.9 s (152.0–278.6) | 153.5 s (151.0–161.1) |
| Epoch 1 | 174–240 s | 169–173 s |
| Fold-9 evaluation (16 conditions) per run | 192–233 s | 155–185 s |
| Peak VRAM | 3.131 GB | 3.131 GB |
| GPU temperature, per-run mean / max | 52.6–56.7 / 56–59 °C | 49.8–50.6 / 51–52 °C |

- Run wall times add up to within 1.3 min (clean) and 1.5 min (noise-aware) of the batch wall-clock: no gaps between runs.
- **Standby: no stalls.** The System log shows Modern Standby (display-off) periods during both batches: 19:42–19:45, 19:50–20:35 and 21:13–21:21 (clean); 15:21–17:09, 17:15–17:19, 17:24–17:39 and 18:18–18:19 (noise-aware). Epochs inside them ran at the normal 151–158 s. The script keep-awake guard and the app keep-awake hold were both active.
- **Slow epochs in the clean batch (timing only):** clean s42 epochs 3–16 took 180–279 s and clean s123 epochs 1–3 took 209–240 s, overlapping interactive laptop use (Windows Settings at 19:19) and Windows Update downloads (19:32–19:43). Undisturbed deterministic epochs were 152–158 s. Training is deterministic, so results do not depend on speed.
- **BiMamba-2 vs S4D cost:** deterministic epoch ~153 s vs 47.0 s (3.3×), VRAM 3.13 vs 1.22 GB, 6 finals 5.9 h vs 1.9 h.

## 3. Training dynamics (`phase4b2_train_bimamba2.csv`)
Peak LR 1.33e-3, 3 warmup epochs (both regimes).

| Run | Epochs run | Best epoch | LR cuts after epoch | Final LR | Best Fold-9 selection AUROC |
|---|---|---|---|---|---|
| clean s42 | 16 | 7 | 11, 15 | 3.32e-4 | 0.9069 |
| clean s123 | 17 | 8 | 12, 16 | 3.32e-4 | 0.9069 |
| clean s456 | 15 | 6 | 10, 14 | 3.32e-4 | 0.9074 |
| noise-aware s42 | 24 | 15 | 19, 23 | 3.32e-4 | 0.9024 |
| noise-aware s123 | 24 | 15 | 14, 19, 23 | 1.66e-4 | 0.9005 |
| noise-aware s456 | 22 | 13 | 12, 17, 21 | 1.66e-4 | 0.9026 |

- Every run stopped early; the longest ran 24 of 50 epochs.
- **Clean BiMamba-2 overfits fast:** final training loss 0.04–0.06; validation loss from ~0.30 at the best epoch to 0.52–0.59. Noise-aware runs overfit less: final training loss 0.13–0.16, validation loss 0.32 at best and 0.37–0.42 at the end.

## 4. Six-model Fold-9 comparison (`phase4_val_6models.md`)
Mean over 3 seeds (± SD in the source table). FAR = FAR@95%Sens, macro over MI/STTC/CD/HYP, at locked `clean_fold9` thresholds unless marked; BP = 0.5–40 Hz band-pass at inference.

### Clean-trained
| Metric | ResNet18-1D | TCN | 1D-Transformer | Bi-LSTM | S4D | BiMamba-2 |
|---|---|---|---|---|---|---|
| Clean AUROC | 0.9056 | **0.9118** | 0.8969 | 0.9093 | 0.9030 | 0.9071 |
| 0 dB / −6 dB AUROC | 0.8556 / 0.7770 | **0.8679 / 0.7819** | 0.8392 / 0.7486 | 0.8545 / 0.7550 | 0.8262 / 0.7055 | 0.8566 / 0.7638 |
| Clean / 0 dB / −6 dB FAR | 0.415 / 0.676 / 0.852 | 0.391 / 0.804 / 0.955 | 0.442 / 0.701 / 0.899 | 0.408 / 0.658 / 0.893 | 0.415 / 0.650 / 0.726 | 0.424 / 0.733 / 0.858 |
| BP 0 / −6 dB FAR, `clean_fold9_bp` thr | 0.652 / 0.816 | 0.704 / 0.916 | 0.724 / 0.920 | 0.552 / 0.791 | 0.741 / 0.910 | 0.765 / 0.921 |
| Cal. slope, clean / −6 dB | 0.77 / 1.09 | 0.80 / 1.54 | 0.77 / 0.74 | 0.79 / 0.88 | 0.74 / 0.55 | 0.81 / 0.97 |
| ECE, clean / −6 dB | 0.045 / 0.174 | 0.041 / 0.168 | 0.044 / 0.159 | 0.043 / 0.164 | 0.048 / 0.170 | 0.039 / 0.140 |
| Native-noisy AUROC / FAR | 0.903 / 0.421 | 0.907 / 0.410 | 0.888 / 0.460 | 0.901 / 0.419 | 0.894 / 0.427 | 0.902 / 0.440 |

### Noise-aware
| Metric | ResNet18-1D | TCN | 1D-Transformer | Bi-LSTM | S4D | BiMamba-2 |
|---|---|---|---|---|---|---|
| Clean AUROC | 0.9062 | 0.9114 | 0.9042 | **0.9129** | 0.9081 | 0.9098 |
| 0 dB / −6 dB AUROC | 0.8958 / 0.8780 | **0.9012 / 0.8853** | 0.8838 / 0.8502 | 0.8983 / 0.8806 | 0.8944 / 0.8750 | 0.8976 / 0.8760 |
| Clean / 0 dB / −6 dB FAR | 0.401 / 0.449 / **0.563** | 0.389 / 0.470 / 0.617 | 0.414 / 0.505 / 0.627 | 0.383 / 0.463 / 0.597 | 0.406 / 0.471 / 0.586 | 0.407 / 0.523 / 0.667 |
| BP 0 / −6 dB FAR, `clean_fold9_bp` thr | 0.463 / 0.601 | 0.452 / 0.600 | 0.532 / 0.687 | 0.451 / 0.605 | 0.460 / 0.603 | 0.505 / 0.685 |
| Cal. slope, clean / −6 dB | 0.83 / 1.09 | 0.78 / 1.14 | 0.77 / 0.93 | 0.75 / 0.94 | 0.69 / 0.85 | 0.66 / 0.83 |
| ECE, clean / −6 dB | 0.043 / 0.049 | 0.041 / 0.041 | 0.035 / 0.035 | 0.046 / 0.051 | 0.049 / 0.050 | 0.052 / 0.047 |
| Native-noisy AUROC / FAR | 0.906 / 0.399 | 0.907 / 0.396 | 0.899 / 0.423 | 0.908 / 0.383 | 0.904 / 0.406 | 0.907 / 0.420 |

**Band-passed views (D-46).** All per-class sensitivities at the band-passed views, under both threshold policies, are in the two D-46 blocks of `phase4_val_6models.md`. For BiMamba-2:
- clean-trained, BP −6 dB, `clean_fold9_bp` thresholds: FAR 0.921 with NORM sensitivity 0.217 ± 0.178 and HYP 0.892 (MI/STTC/CD ≥ 0.999), the same NORM collapse as the other clean-trained models;
- noise-aware, BP −6 dB, `clean_fold9_bp` thresholds: FAR 0.685 with every class ≥ 0.934 (NORM 0.934, HYP 0.966).

## 5. BiMamba-2 per-class sensitivity at locked `clean_fold9` thresholds (`phase4b2_sens_bimamba2.csv`)
| Regime | View | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|
| clean | clean | 0.951 | 0.951 | 0.951 | 0.952 | 0.951 |
| clean | 0 dB | 0.840 ± 0.057 | 0.986 | 0.998 | 0.984 | 0.892 ± 0.081 |
| clean | −6 dB | 0.546 ± 0.128 | 0.994 | 0.999 | 0.993 | 0.781 ± 0.148 |
| noise-aware | clean | 0.951 | 0.950 | 0.951 | 0.952 | 0.953 |
| noise-aware | 0 dB | 0.951 ± 0.020 | 0.966 | 0.972 | 0.966 | 0.958 ± 0.026 |
| noise-aware | −6 dB | 0.944 ± 0.040 | 0.980 ± 0.010 | 0.985 ± 0.013 | 0.978 ± 0.015 | 0.959 ± 0.032 |

Clean-trained −6 dB per seed (42/123/456): NORM 0.487 / 0.458 / 0.692; HYP 0.948 / 0.664 / 0.731. Noise-aware −6 dB macro FAR per seed: 0.782 / 0.593 / 0.624.

## 6. Verification
- **pytest:** 150 passed, 0 skipped (371 s; `logs/pytest_4b24.log`, git-ignored). The round-trip test (`test_latest_final_run_round_trip`) checked the newest run, `final_bimamba2_noise_aware_bce_s456`.
- `logs/test_unlock_audit.log`: absent.
- No final run of any other model was created or changed. No tracked file changed between the two BiMamba-2 batches.

## 7. Phase 4 Fold-9 synthesis (validation observations)
1. **Noise-aware BiMamba-2 vs ResNet18-1D and TCN.**
   - −6 dB FAR 0.667 ± 0.101 is the highest of the six noise-aware models (ResNet18-1D 0.563, S4D 0.586, Bi-LSTM 0.597, TCN 0.617, Transformer 0.627). Its seed spread (0.593–0.782) is the largest. Its −6 dB macro sensitivity at the clean thresholds is 0.976, above the 0.95 operating point: under heavy noise the model drifts towards more positive calls.
   - −6 dB AUROC 0.876 is fourth: below TCN (0.885), Bi-LSTM (0.881) and ResNet18-1D (0.878); above S4D (0.875) and the Transformer (0.850). The gaps to its neighbours (≤ 0.009) are a few SDs at most.
   - Clean AUROC 0.910 is third (Bi-LSTM 0.913, TCN 0.911); native-noisy AUROC 0.907 is tied with TCN, behind Bi-LSTM (0.908).
   - Calibration: lowest clean slope of the six (0.66, over-confident); −6 dB ECE 0.047 is mid-pack.
2. **Selective SSM (BiMamba-2) vs time-invariant SSM (S4D).**
   - **Clean-trained, the selective SSM is clearly more noise-robust:** −6 dB AUROC 0.764 vs 0.706, 0 dB 0.857 vs 0.826; disease sensitivity holds at −6 dB (STTC/CD ≥ 0.99 vs 0.879 / 0.925 for S4D); calibration slope at −6 dB stays near 1 (0.97 vs 0.55) and −6 dB ECE is the lowest of the six (0.140). S4D's lower −6 dB FAR (0.726 vs 0.858) comes from missed disease, not fewer false alarms.
   - **Noise-aware, the two SSMs converge:** −6 dB AUROC 0.876 vs 0.875, clean AUROC 0.910 vs 0.908; S4D has the lower FAR at 0 dB and −6 dB (0.471 / 0.586 vs 0.523 / 0.667).
   - Noise-aware training is the dominant robustness factor for every architecture (−6 dB AUROC gains of +0.10 to +0.17). The selective SSM's advantage over S4D is visible without noise augmentation and largely disappears with it.
   - BiMamba-2 costs 3.3× S4D's epoch time and 2.6× its VRAM on this hardware (pure-PyTorch SSD; official kernels are not used on Windows).
3. **No SSM surpasses the best baselines on Fold 9 under noise-aware training.** TCN leads on noisy AUROC, ResNet18-1D on −6 dB FAR, Bi-LSTM on clean and native-noisy AUROC/FAR. Differences among the top models are small relative to seed SDs; Phase 6 (Fold 10 with CIs) decides whether any are significant.

## 8. Recommendation for Phase 5 scope (for PI decision)
- **(a) FAR-aware loss ablation.** The −6 dB FAR of noise-aware models (0.56–0.67) and the upward sensitivity drift under noise are the main weakness. Proposal: the existing `fa_asymmetric` loss (`loss_params.fa_asymmetric`: gamma_neg 2.0, margin 0.05, gamma_pos 0) vs BCE, noise-aware regime, with each model's tuned config held fixed (no re-HPO, so only the loss changes), 3 seeds, on **BiMamba-2** (the SSM of interest) and the strongest baseline. That is **TCN** by noisy AUROC or **ResNet18-1D** by −6 dB FAR; adding both costs little, because a ResNet18 run takes minutes. Report FAR@95 with per-class sensitivity (D-40) and calibration.
- **(b) `bandpass_train=True` pipeline check (deferred by D-30).** Band-passing only at inference raises FAR for every model (clean-trained BP −6 dB FAR 0.79–0.92, NORM collapse). Training with the same filter tests whether the harm comes from the train/inference mismatch. Proposal: the same models, noise-aware (plus clean, if budget allows), 3 seeds, evaluated with `clean_fold9_bp` thresholds and the D-46 per-class blocks.
- **Budget (estimate):** BiMamba-2 noise-aware run ~63–66 min, so 3 seeds × 2 ablations ≈ 6.5 h; TCN or ResNet18-1D adds < 2 h. Phase 5 should keep the locked protocol (Fold-9-only thresholds and early stopping, 3 seeds, deterministic finals, Fold 10 sealed), and its exact arm list needs a decision-log entry.

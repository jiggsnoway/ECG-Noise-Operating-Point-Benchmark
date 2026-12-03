# Phase 3A-2 Report: TCN bounded HPO and 3-seed Fold-9 evaluation

**Date:** 2026-12-03 · **Status:** complete; stopped before Phase 3B (Transformer1d, Bi-LSTM).
**Fold 10 sealed:** `--allow-sealed-test` never passed; `logs/test_unlock_audit.log` does not exist.
**Sources (all script-generated):**
- HPO: `results/hpo/tcn_hpo.csv`, `results/hpo/trials/tcn_*`
- TCN aggregate tables:
  - `results/tables/phase3a2_val_tcn.csv`
  - `phase3a2_val_tcn_summary.md`
  - `phase3a2_sens_tcn.csv/.md`
  - `phase3a2_train_tcn.csv`
- CNN comparison: `results/tables/phase3a_val_cnn_baselines.csv/.md` (built by `experiments/compare_baselines.py` from the two per-model aggregate CSVs).

## 1. Protocol, provenance and tests
- The locked protocol is identical to the one used for ResNet18-1D in Phase 3A-1b: full 10 s single pass, no crops (D-39). The TCN architecture is unchanged from `configs/base_*.yaml`:
  - 128 channels, kernel 7, dilations 1–32, causal, input stride 2
  - 1,390,853 parameters
- Commits:

  | Commit | Contents |
  |---|---|
  | `8455b6c` | Pre-HPO. The projection helper now uses the locked final-run settings (early-stop patience 9, max 40 epochs) instead of the stale 8/50. Printing only, no effect on training. |
  | `f86f989` | Tuned TCN configs, HPO CSV and trial logs, committed **before** the final runs with a clean tree. |

- **All 6 final runs record commit `f86f989` with `dirty: false`.** No files in the repo were created or edited while the batch ran. The comparison script was drafted in the scratchpad and moved in after the batch exited.
- pytest:
  - Before HPO: 109 passed, 0 skipped (`logs/pytest_pre3a2.log`).
  - After the runs: see §7.

## 2. HPO (Fold 9 only, seed 42, non-deterministic benchmark mode)
The budget and pruning matched ResNet18:
- Noise-aware stage: 10 TPE trials (5 random start-up), MedianPruner with no decisions before epoch 6, ≤ 15 cosine epochs.
- Clean stage: 4 trials tuning (wd, dropout) at the stage-1 LR, warmup and min-LR, with trial 0 = the stage-1 winner.

| Stage | Trials (complete / pruned) | Best | Selection macro-AUROC | Wall-clock | GPU max temp range |
|---|---|---|---|---|---|
| noise_aware | 4 / 6 (pruned at epoch 6–8) | trial 7 | 0.9033 (mixed-SNR Fold 9) | 2,188 s | 48–53 °C |
| clean | 3 / 1 (pruned at epoch 12) | trial 0 (= noise-aware wd/dropout) | 0.9133 (clean Fold 9) | 1,061 s | 54–56 °C |

- HPO total: 3,249 s (54.2 min). Peak VRAM per trial: 0.37–0.39 GB.
- **Selected hyperparameters (identical for both regimes):**
  - lr 1.986e-3, weight decay 4.48e-5, dropout 0.093, warmup 1 epoch
  - min_lr_ratio 0.055 (used only by the HPO cosine schedule; finals use ReduceLROnPlateau)
- In the clean stage, trial 0 (0.9133) and trial 2 (wd 2.58e-3, dropout 0.163; 0.9132) are effectively tied. The rule picked the maximum.
- Projection printed before the finals: deterministic epoch ≈ 28.9 s; about 1.71 h expected and 2.48 h maximum for the 6 runs.

## 3. Final runs (deterministic, ReduceLROnPlateau 0.5/3/1e-4/1e-6, early stop 9, max 40)
| Run | Epochs | Best epoch | LR cuts (epochs) | Final LR | Median epoch (s) | Wall-clock (s) | Peak VRAM (GB) | GPU max (°C) |
|---|---|---|---|---|---|---|---|---|
| clean s42 | 29 | 20 | 24, 28 | 4.96e-4 | 19.4 | 818 | 0.356 | 56 |
| clean s123 | 22 | 13 | 17, 21 | 4.96e-4 | 23.6 | 759 | 0.356 | 51 |
| clean s456 | 29 | 20 | 24, 28 | 4.96e-4 | 22.5 | 2,455* | 0.356 | 51 |
| noise-aware s42 | 34 | 25 | 29, 33 | 4.96e-4 | 22.5 | 4,102* | 0.356 | 54 |
| noise-aware s123 | 30 | 21 | 19, 25, 29 | 2.48e-4 | 22.8 | 937 | 0.356 | 51 |
| noise-aware s456 | 30 | 21 | 25, 29 | 4.96e-4 | 19.4 | 1,668* | 0.356 | 54 |

\* **Wall-clock is inflated by Windows Modern Standby, not by training.** The System event log shows Kernel-Power 506/507 (enter/exit standby) intervals of up to about 53 min during the batch. These match the outlier epochs: 624 s and 990 s in clean s456 and 3,147 s in noise-aware s42. In noise-aware s456, wall-clock exceeds training time by 1,034 s, against about 230 s for the other runs, which points to a standby gap during evaluation. Final runs are deterministic, so metrics are unaffected; only the timing fields are affected. Median epoch time (19–24 s) is the reliable per-epoch cost. It is 2–2.4× ResNet18's 9.8 s.

All runs stopped early, well before the 40-epoch cap, after 2–3 LR halvings. The best epochs (13–25) come later than ResNet18's (12–15).

## 4. Fold-9 comparison: ResNet18-1D vs TCN (mean ± SD over 3 seeds; clean_fold9 thresholds unless stated; macro FAR over MI/STTC/CD/HYP)
| Metric | ResNet18 clean | TCN clean | ResNet18 noise-aware | TCN noise-aware |
|---|---|---|---|---|
| Clean AUROC | 0.9056 ± 0.0008 | 0.9118 ± 0.0010 | 0.9062 ± 0.0012 | 0.9114 ± 0.0011 |
| 0 dB AUROC | 0.8556 ± 0.0024 | 0.8679 ± 0.0054 | 0.8958 ± 0.0027 | 0.9012 ± 0.0011 |
| −6 dB AUROC | 0.7770 ± 0.0097 | 0.7819 ± 0.0194 | 0.8780 ± 0.0011 | 0.8853 ± 0.0014 |
| Clean FAR@95 | 0.4148 ± 0.0045 | 0.3913 ± 0.0120 | 0.4010 ± 0.0149 | 0.3890 ± 0.0105 |
| 0 dB FAR@95 | 0.6762 ± 0.0456 | 0.8043 ± 0.0258 | 0.4485 ± 0.0060 | 0.4704 ± 0.0089 |
| −6 dB FAR@95 | 0.8522 ± 0.1000 | 0.9551 ± 0.0376 | 0.5634 ± 0.0233 | 0.6166 ± 0.0497 |
| BP 0 dB FAR@95 (clean_fold9_bp thr) | 0.6519 ± 0.0206 | 0.7039 ± 0.0429 | 0.4626 ± 0.0111 | 0.4521 ± 0.0156 |
| BP −6 dB FAR@95 (clean_fold9_bp thr) | 0.8159 ± 0.0531 | 0.9160 ± 0.0754 | 0.6012 ± 0.0305 | 0.5996 ± 0.0312 |
| BP 0 dB FAR@95 (clean_fold9 thr) | 0.6597 ± 0.0477 | 0.6937 ± 0.0490 | 0.4633 ± 0.0279 | 0.4637 ± 0.0172 |
| BP −6 dB FAR@95 (clean_fold9 thr) | 0.8224 ± 0.0944 | 0.8984 ± 0.0888 | 0.6009 ± 0.0524 | 0.6125 ± 0.0265 |
| Clean calibration slope | 0.7725 ± 0.0475 | 0.7995 ± 0.0601 | 0.8338 ± 0.0228 | 0.7760 ± 0.0523 |
| Clean ECE | 0.0448 ± 0.0030 | 0.0408 ± 0.0120 | 0.0430 ± 0.0067 | 0.0410 ± 0.0097 |
| −6 dB ECE | 0.1735 ± 0.0263 | 0.1681 ± 0.0190 | 0.0487 ± 0.0020 | 0.0410 ± 0.0030 |
| Native-noisy AUROC | 0.9032 ± 0.0020 | 0.9066 ± 0.0030 | 0.9060 ± 0.0031 | 0.9069 ± 0.0006 |
| Native-noisy FAR@95 | 0.4205 ± 0.0026 | 0.4104 ± 0.0116 | 0.3992 ± 0.0134 | 0.3961 ± 0.0109 |

TCN macro AUROC across the full SNR grid:

| Regime | Clean | +24 | +18 | +12 | +6 | 0 | −6 dB |
|---|---|---|---|---|---|---|---|
| clean | 0.9118 | 0.9116 | 0.9108 | 0.9072 | 0.8976 | 0.8679 | 0.7819 |
| noise-aware | 0.9114 | 0.9115 | 0.9114 | 0.9113 | 0.9102 | 0.9012 | 0.8853 |

## 5. TCN per-class sensitivity at locked clean_fold9 thresholds (target 0.95)
| Regime | View | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|
| clean | clean | 0.9508 ± 0.0000 | 0.9500 ± 0.0000 | 0.9508 ± 0.0000 | 0.9522 ± 0.0012 | 0.9515 ± 0.0000 |
| clean | 0 dB | 0.7951 ± 0.0320 | 0.9926 ± 0.0019 | 0.9994 ± 0.0011 | 0.9987 ± 0.0023 | 0.9378 ± 0.0442 |
| clean | −6 dB | 0.3682 ± 0.0954 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9291 ± 0.0691 |
| noise-aware | clean | 0.9511 ± 0.0006 | 0.9500 ± 0.0000 | 0.9508 ± 0.0000 | 0.9515 ± 0.0000 | 0.9515 ± 0.0000 |
| noise-aware | 0 dB | 0.9564 ± 0.0079 | 0.9562 ± 0.0065 | 0.9697 ± 0.0038 | 0.9576 ± 0.0053 | 0.9764 ± 0.0094 |
| noise-aware | −6 dB | 0.9560 ± 0.0089 | 0.9784 ± 0.0057 | 0.9867 ± 0.0033 | 0.9657 ± 0.0281 | 0.9863 ± 0.0114 |

**Clean-trained TCN at −6 dB, per seed (42 / 123 / 456):**
- NORM sensitivity 0.472 / 0.348 / 0.285; HYP sensitivity 0.925 / 1.000 / 0.862.
- Per-class FAR: MI 0.997, STTC 0.993, CD 0.998, HYP 0.833 (means).

**Does the collapse repeat?**
- The **NORM collapse repeats and is stronger** than in ResNet18 (mean 0.368 vs 0.483).
- The **HYP collapse does not repeat**: HYP sensitivity stays at 0.86–1.00, against ResNet18's 0.854 / 0.437 / 0.925.
- Clean-trained TCN under heavy noise goes almost entirely "disease-positive": MI/STTC/CD fire on nearly every record (sensitivity 1.0, FAR ≈ 1.0) and NORM scores collapse.
- ResNet18's HYP failure was seed-dependent and appears to be architecture-specific. The NORM-suppression / disease-inflation drift is common to both CNNs.

## 6. Observations before Phase 3B
1. **AUROC and FAR rank the two CNNs differently.**
   - TCN has higher AUROC than ResNet18 in every regime and SNR: clean +0.006, 0 dB +0.005 to +0.012, −6 dB +0.005 to +0.007.
   - Yet TCN has *higher* noisy FAR@95 at the clean-locked threshold: clean-trained 0 dB 0.804 vs 0.676 and −6 dB 0.955 vs 0.852; noise-aware −6 dB 0.617 vs 0.563.
   - The cause is threshold drift, not ranking. Noise-aware TCN's per-class sensitivity at −6 dB rises to 0.96–0.99 (above the 0.95 target), so its operating point moves toward more positives.
   - Ranking metrics alone would have picked TCN; FAR@95 at a locked threshold does not. This supports the study's choice of operating-point metrics.
2. **Bandpass at inference helps clean-trained TCN more than ResNet18** (0 dB FAR 0.804 → 0.704 with bp thresholds, vs ResNet18 0.676 → 0.652). It does little for either noise-aware model (TCN 0.470 → 0.452).
3. **Noise-aware training is the dominant effect for both CNNs.** −6 dB FAR drops from 0.955 to 0.617 for TCN, and −6 dB ECE from 0.168 to 0.041. The architecture effect is second-order by comparison.
4. **Calibration.** On clean data, noise-aware TCN is more over-confident than noise-aware ResNet18 (slope 0.776 vs 0.834). At −6 dB, clean-trained TCN is under-confident (slope 1.54 ± 0.36).
5. **Native-noisy subset:** the two architectures don't differ meaningfully (AUROC 0.903–0.907, FAR 0.396–0.420).
6. **Convergence:** the locked schedule worked without modification. Every run reduced LR 2–3 times and early-stopped (22–34 epochs), and none hit the cap. HPO pruned 6/10 noise-aware trials at epoch 6–8, the same pattern as ResNet18. The clean HPO stage again kept the noise-aware (wd, dropout).
7. **Operational issue: system standby.** The laptop entered Modern Standby several times during the batch. Results were unaffected (deterministic, all exits 0), but wall-clock fields are inflated.
   - Before Phase 3B, where Transformer and Bi-LSTM epochs are slower, keep the machine awake for the duration of the batch: the app's keep-awake setting, or plugged-in power with sleep disabled.
   - Compare timing by median epoch time, not wall-clock.
8. **Minor tooling fix (after the batch):** `experiments/aggregate_val.py` crashed when *printing* the summary on a cp1252 console (U+2212). Its CSVs had already been written, and the rerun with UTF-8 output was clean. stdout is now reconfigured to UTF-8. This doesn't affect any metric.

## 7. Verification
- **pytest after the runs: 109 passed, 0 failed, 0 skipped** (`logs/pytest_post3a2.log`).
- **Run-IO round-trip.** *Corrected in Phase 3B-1:* the suite's round-trip test picked the alphabetically last current-engine run. No current-engine smoke runs exist, so in this phase that was `final_tcn_noise_aware_bce_s456`. It did cover a TCN run, but only by name order; the original wording here, that it checked a smoke run, was wrong. The test now selects the newest final run by evaluation time. Separately, the same check (`recompute_from_run` against the stored JSONs, same tolerance) was also run on **all 6 TCN final runs**, and all passed (`logs/roundtrip_tcn.log`).
- `aggregate_val` was re-run after the stdout fix. It regenerated byte-identical `phase3a2_*` tables.
- Audit log `logs/test_unlock_audit.log`: absent.

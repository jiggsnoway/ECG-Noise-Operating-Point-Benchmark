# Phase 3B-1 Report: 1D-Transformer bounded HPO and 3-seed Fold-9 evaluation

**Date:** 2026-12-04 · **Status:** complete; stopped before Phase 3B-2 (Bi-LSTM).
**Fold 10 sealed:** `--allow-sealed-test` never passed; `logs/test_unlock_audit.log` does not exist.
**Sources (all script-generated):**
- HPO: `results/hpo/transformer1d_hpo.csv`, `results/hpo/trials/transformer1d_*`
- Transformer aggregate tables:
  - `results/tables/phase3b1_val_transformer1d.csv`
  - `phase3b1_val_transformer1d_summary.md`
  - `phase3b1_sens_transformer1d.csv/.md`
  - `phase3b1_train_transformer1d.csv`
- Cross-model table (ResNet18-1D, TCN, 1D-Transformer): `results/tables/phase3_val_baselines.csv/.md`. The Phase 3A CNN-only table `phase3a_val_cnn_baselines.*` is kept unchanged.

## 1. Infrastructure fixes, provenance and tests
- **Keep-awake guard** (`src/utils/keep_awake.py`):
  - Calls `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` = `0x80000001`, released with `0x80000000` in `finally`.
  - No-op off Windows; zero dependencies.
  - Wraps each `experiments/hpo.py` stage and the whole `experiments/run_final.py` batch.
  - Unit tests in `tests/test_keep_awake.py`.
- **Round-trip test upgrade:** `test_latest_final_run_round_trip` now recomputes the **newest final run, chosen by `val_metrics.json` mtime**, from its `val_preds.npz`. It falls back to the newest smoke run only if no final run exists.
  - The old test took the alphabetically last current-engine run. No such smoke runs exist, so in 3A-2 it happened to check a TCN final run.
  - The 3A-2 report's wording ("smoke run") was wrong and has been corrected.
- Commits:

  | Commit | Contents | pytest |
  |---|---|---|
  | `951eb69` | The two fixes, before HPO | 114 passed, 0 skipped |
  | `99cea68` | Tuned configs and HPO logs, before the finals; tree clean | — |

- **All 6 final runs: exit 0, 7 files each, commit `99cea68`, `dirty: false` on the first pass.**
- **Standby:** Windows still logged Modern Standby *entry* on display-idle timeout (Kernel-Power 506/507).
  - During HPO: 22:27:48–22:33:26 and 22:54:49–22:59:17.
  - During the finals: 23:10:53–23:19:43 and 23:53:15–00:08:36.
  - **None of these interrupted training.** HPO trials that spanned those windows kept normal 17–19 s epochs. Across the 6 final runs, the slowest post-warm-up epoch was 21.4 s.
  - Without the guard in 3A-2, the process was suspended for up to about 53 min.
  - **Zero training interruptions this phase.**
- Architecture is unchanged from `configs/base_*.yaml`:
  - d_model 160, 6 pre-LN layers, 4 heads, FF ×4, conv patch embedding of 10 samples, so 100 tokens
  - 2,142,565 parameters

## 2. HPO (Fold 9 only, seed 42, benchmark mode)
**Search space unchanged and confirmed suitable.**
- Training setup: AdamW with gradient clipping at 1.0, per-step linear warmup of 0–3 epochs, lr in [3e-4, 3e-3] (log).
- This range covers the usual pre-LN Transformer learning rates, so the 10 + 4 budget and the space are the same as for ResNet18 and TCN.

| Stage | Trials (complete / pruned) | Best | Selection macro-AUROC | Wall-clock | GPU max temp range |
|---|---|---|---|---|---|
| noise_aware | 6 / 4 (pruned at epoch 6–9) | trial 7 | 0.8916 (mixed-SNR Fold 9) | 2,802 s | 53–56 °C |
| clean | 3 / 1 (pruned at epoch 6) | trial 0 (= noise-aware wd/dropout) | 0.8973 (clean Fold 9) | 1,020 s | 51–53 °C |

- HPO total: 3,822 s (63.7 min). Peak VRAM per trial: 0.36–0.37 GB.
- **Selected hyperparameters (identical for both regimes):**
  - lr 7.17e-4, weight decay 1.39e-5, dropout 0.029, **warmup 3 epochs** (the upper bound of the space)
  - min_lr_ratio 0.063 (HPO cosine only)
- **Pattern:** the three best noise-aware trials (0.8911–0.8916) all used lr 3.7e-4 to 7.2e-4, warmup 3 and wd ≈ 1e-5. Higher learning rates scored worse: 1.3e-3 to 1.9e-3 gave 0.886–0.889, and 2.9e-3 was pruned at 0.827.
- Projection printed before the finals: 33.5 s per epoch; about 1.78 h expected and 2.78 h maximum.

## 3. Final runs (deterministic, ReduceLROnPlateau 0.5/3/1e-4/1e-6, early stop 9, max 40; keep-awake active)
| Run | Epochs | Best epoch | LR cuts (epochs) | Final LR | Median epoch (s) | Wall-clock (s) | Peak VRAM (GB) | GPU max (°C) |
|---|---|---|---|---|---|---|---|---|
| clean s42 | 22 | 13 | 12, 17, 21 | 8.97e-5 | 17.1 | 605 | 0.367 | 51 |
| clean s123 | 22 | 13 | 17, 21 | 1.79e-4 | 16.9 | 594 | 0.367 | 56 |
| clean s456 | 20 | 11 | 15, 19 | 1.79e-4 | 17.1 | 568 | 0.367 | 54 |
| noise-aware s42 | 37 | 28 | 27, 32, 36 | 8.97e-5 | 20.1 | 890 | 0.367 | 55 |
| noise-aware s123 | 34 | 25 | 19, 29, 33 | 8.97e-5 | 14.1 | 630 | 0.367 | 54 |
| noise-aware s456 | 26 | 17 | 16, 21, 25 | 8.97e-5 | 14.1 | 520 | 0.367 | 55 |

- **Batch total: 64.3 min** (driver 23:08:04 → 00:12:22), well under the 1.78 h projection.
- The projection's deterministic-to-benchmark factor (1.65, measured on ResNet18) overestimates for the Transformer. Deterministic epochs (14–20 s) were no slower than HPO epochs (17–21 s), and median epochs are faster than TCN's (19–24 s).

## 4. Fold-9 comparison: ResNet18-1D vs TCN vs 1D-Transformer
Mean ± SD over 3 seeds; `clean_fold9` thresholds unless stated; macro FAR over MI/STTC/CD/HYP. Full table with SDs: `results/tables/phase3_val_baselines.md`.

| Metric | ResNet clean | TCN clean | Transf. clean | ResNet NA | TCN NA | Transf. NA |
|---|---|---|---|---|---|---|
| Clean AUROC | 0.9056 | **0.9118** | 0.8969 ± 0.0019 | 0.9062 | **0.9114** | 0.9042 ± 0.0026 |
| 0 dB AUROC | 0.8556 | **0.8679** | 0.8392 ± 0.0041 | 0.8958 | **0.9012** | 0.8838 ± 0.0023 |
| −6 dB AUROC | 0.7770 | **0.7819** | 0.7486 ± 0.0051 | 0.8780 | **0.8853** | 0.8502 ± 0.0030 |
| Clean FAR@95 | 0.4148 | **0.3913** | 0.4424 ± 0.0194 | 0.4010 | **0.3890** | 0.4142 ± 0.0057 |
| 0 dB FAR@95 | **0.6762** | 0.8043 | 0.7006 ± 0.0163 | **0.4485** | 0.4704 | 0.5049 ± 0.0176 |
| −6 dB FAR@95 | **0.8522** | 0.9551 | 0.8985 ± 0.0203 | **0.5634** | 0.6166 | 0.6266 ± 0.0149 |
| BP 0 dB FAR@95 (bp thr) | **0.6519** | 0.7039 | 0.7241 ± 0.0258 | 0.4626 | **0.4521** | 0.5317 ± 0.0089 |
| BP −6 dB FAR@95 (bp thr) | **0.8159** | 0.9160 | 0.9204 ± 0.0229 | 0.6012 | **0.5996** | 0.6871 ± 0.0165 |
| Clean calibration slope | 0.7725 | **0.7995** | 0.7704 ± 0.0721 | **0.8338** | 0.7760 | 0.7738 ± 0.0672 |
| Clean ECE | 0.0448 | **0.0408** | 0.0436 ± 0.0044 | 0.0430 | 0.0410 | **0.0347 ± 0.0041** |
| −6 dB ECE | 0.1735 | 0.1681 | **0.1594 ± 0.0271** | 0.0487 | 0.0410 | **0.0353 ± 0.0010** |
| Native-noisy AUROC | 0.9032 | **0.9066** | 0.8876 ± 0.0018 | 0.9060 | **0.9069** | 0.8994 ± 0.0031 |
| Native-noisy FAR@95 | 0.4205 | **0.4104** | 0.4596 ± 0.0169 | 0.3992 | **0.3961** | 0.4230 ± 0.0066 |

Transformer macro AUROC across the SNR grid:

| Regime | Clean | +24 | +18 | +12 | +6 | 0 | −6 dB |
|---|---|---|---|---|---|---|---|
| clean | 0.8969 | 0.8967 | 0.8949 | 0.8901 | 0.8815 | 0.8392 | 0.7486 |
| noise-aware | 0.9042 | 0.9043 | 0.9036 | 0.9018 | 0.8984 | 0.8838 | 0.8502 |

## 5. Transformer per-class sensitivity at locked clean_fold9 thresholds (target 0.95)
| Regime | View | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|
| clean | clean | 0.9511 ± 0.0006 | 0.9506 ± 0.0011 | 0.9514 ± 0.0011 | 0.9522 ± 0.0012 | 0.9515 ± 0.0000 |
| clean | 0 dB | 0.8335 ± 0.0181 | 0.9617 ± 0.0134 | 0.9905 ± 0.0033 | 0.9609 ± 0.0047 | 0.9440 ± 0.0367 |
| clean | −6 dB | **0.6258 ± 0.0426** | 0.9753 ± 0.0158 | 0.9867 ± 0.0019 | 0.9865 ± 0.0122 | 0.9652 ± 0.0353 |
| noise-aware | clean | 0.9508 ± 0.0000 | 0.9506 ± 0.0011 | 0.9508 ± 0.0000 | 0.9522 ± 0.0012 | 0.9527 ± 0.0022 |
| noise-aware | 0 dB | 0.9553 ± 0.0067 | 0.9401 ± 0.0151 | 0.9646 ± 0.0058 | 0.9441 ± 0.0135 | 0.9515 ± 0.0197 |
| noise-aware | −6 dB | 0.9647 ± 0.0094 | 0.9556 ± 0.0056 | 0.9583 ± 0.0187 | 0.9347 ± 0.0314 | 0.9627 ± 0.0129 |

**Clean-trained Transformer at −6 dB, per seed (42 / 123 / 456):**
- NORM sensitivity 0.588 / 0.617 / 0.672; HYP sensitivity 0.925 / 0.978 / 0.993.
- Per-class FAR (means): MI 0.876, STTC 0.896, CD 0.901, HYP 0.921.

**Does the NORM collapse appear in self-attention?** Yes, but it is milder than in either CNN.

| Model | NORM sensitivity at −6 dB |
|---|---|
| Transformer | 0.626 |
| ResNet18 | 0.483 |
| TCN | 0.368 |

- Disease sensitivities drift up less than in the CNNs (0.975–0.987, not saturated at 1.0).
- HYP holds at 0.925–0.993. ResNet18's seed-dependent HYP failure does not appear.

## 6. Observations before Phase 3B-2 (Bi-LSTM)
1. **AUROC-vs-FAR inversion, now seen in a third pair.** In the clean regime, the Transformer has lower AUROC than TCN at every SNR (0 dB 0.839 vs 0.868; −6 dB 0.749 vs 0.782) but *lower* noisy FAR (0.701 vs 0.804; 0.899 vs 0.955), because its sensitivity drifts less.
   - Bandpass at inference shows the same split within the Transformer itself. It *raises* AUROC (clean regime, 0 dB 0.839 → 0.859) but also *raises* FAR (0.701 → 0.724, bp thresholds; noise-aware 0.505 → 0.532 and 0.627 → 0.687).
   - Ranking quality and false alarms at a locked operating point keep diverging across architectures and preprocessing.
2. **The Transformer is the weakest baseline so far on discrimination.**
   - Clean AUROC: 0.897 (clean regime) and 0.904 (noise-aware), against 0.906–0.912 for the CNNs.
   - Noise-aware −6 dB FAR: 0.627, against 0.563 for ResNet18 and 0.617 for TCN.
   - It is the **best calibrated**: noise-aware ECE 0.035 on both clean and −6 dB, the lowest of the three.
3. **Noise augmentation acts as a regulariser for the Transformer only.** Noise-aware training *raises* its clean AUROC by 0.007 (0.8969 → 0.9042). For the CNNs the change is at most 0.0006 either way (ResNet18 +0.0006, TCN −0.0004).
   - The clean-regime Transformer also peaks early: best epochs 11–13 in the finals and 10 in all three completed clean HPO trials. Noise-aware runs keep improving to epochs 17–28.
   - This points to clean-data overfitting in the self-attention backbone at this data size.
4. **Warmup sits at the edge of the search space.**
   - The winner, and the top three noise-aware trials, all chose warmup = 3, the upper bound. 7 of 10 trials sampled 3.
   - Optimum learning rates sat in the lower-middle of the LR range.
   - The locked equal-treatment space wasn't changed. The PI may want to note this as a possible handicap for attention models (a longer warmup could help), or leave it as a documented limitation. The same space will apply to Bi-LSTM, S4D and BiMamba-2.
5. **Convergence:**
   - All runs early-stopped after 2–3 LR halvings.
   - Noise-aware s42 ran 37 of the 40-epoch maximum (best epoch 28). That's the closest any run has come to the cap so far, but it still stopped on patience.
   - Final LRs are lower than for the CNNs (9e-5 to 1.8e-4).
6. **Calibration under noise differs by architecture.** At −6 dB, clean-trained calibration slope is 0.74 ± 0.16 for the Transformer (over-confident) but 1.54 ± 0.36 for TCN (under-confident). This matters for the Phase 6 calibration analysis.
7. **Timing:**
   - Keep-awake removed the standby stalls. Wall-clock is now usable: 64.3 min for the 6 runs.
   - The projection helper overestimated the Transformer's deterministic overhead by about 1.7×. Its fixed det_factor of 1.65 comes from ResNet18. It only affects the printed estimate.
8. **Native-noisy subset:** the Transformer is lowest here too (AUROC 0.888 / 0.899; FAR 0.460 / 0.423). The gaps are consistent with the clean-condition gaps, so there's no specific sensitivity to the native artefacts.

## 7. Verification
- **pytest after the runs: 114 passed, 0 failed, 0 skipped** (`logs/pytest_post3b1.log`). The updated round-trip test validated `final_transformer1d_noise_aware_bce_s456`, the most recently evaluated final run (`val_metrics.json` written 00:12:19).
- Audit log `logs/test_unlock_audit.log`: absent.

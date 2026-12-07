# Phase 5A Report: threshold-policy audit and single-factor ablations on the fast baselines (ResNet18-1D, TCN)

**Date:** 2026-12-07 · **Status:** complete. Phase 5B (BiMamba-2) was not started.
**Fold 10 sealed:** `--allow-sealed-test` was never passed; `logs/test_unlock_audit.log` does not exist.
**All numbers are Fold-9 validation observations** (Fold 9 is also the threshold-locking and early-stopping fold), not test results.
Decision entry: D-58.

Sources (no number below is hand-computed): `results/tables/phase5a_val_{threshold_policy,fa_loss,bandpass_train}.{csv,md}` and `phase5a_train_{fa_loss,bandpass_train}.csv` (all from `experiments/phase5a_tables.py` over `results/runs/{final,ablation}_*/val_metrics.json`, `env_meta.json`, `train_history.csv`); Windows System event log.

## 1. Setup and provenance
- **Code commit `400234f`** (5A.1): `bandpass_train` engine fix (the per-epoch Fold-9 selection sets are now filtered too; default path unchanged), single-key ablation configs `configs/ablations/{resnet18,tcn}_{noise_aware_fa,clean_bp}.yaml`, driver `experiments/run_ablation.py`, table script, 16 new tests. pytest before launch: 166 passed, 0 skipped.
- **Ablations** (each = frozen tuned config with exactly one key changed, no re-HPO):
  - **5A-1** `experiment.loss: fa_asymmetric` (γ₊ 0, γ₋ 2, m 0.05), noise-aware regime.
  - **5A-2** `data.bandpass_train: true` (0.5–40 Hz order-4 zero-phase Butterworth on Folds 1–8 and on the Fold-9 selection sets), clean BCE regime.
- **Max epochs 40** (inherited from the frozen ResNet18-1D/TCN tuned configs, D-44/D-58); no run reached it (longest 34 epochs).
- **Batch:** `run_ablation --models resnet1d18 tcn --ablations fa_loss bandpass_train`, 2026-12-07 19:19:33 – 21:32:26 (132.9 min), launched with an empty `git status --porcelain`; no repo file was touched until it exited.
- **All 12 runs passed every check:** exit 0, all 7 files, `env_meta.json` commit `400234f…` with `dirty: false`, bf16, scheduler `reduce_on_plateau`, loss / `bandpass_train` as intended. Round trip: §6.
- Smoke check before launch: for a `bandpass_train` run the epoch selection AUROC equalled the `clean_bp` AUROC (not the unfiltered `clean` one), i.e. selection used the matched pipeline.

## 2. Cost, thermals, standby
| | ResNet18-1D FA | TCN FA | ResNet18-1D BP-train | TCN BP-train |
|---|---|---|---|---|
| Run wall-clock | 8.8–9.5 min | 13.7–15.2 min | 7.7–8.6 min | 11.8–12.6 min |
| Epochs ≥ 2 (median per run) | 13.1–13.2 s | 18.6–19.0 s | 12.3–12.5 s | 18.7–19.1 s |
| Fold-9 evaluation | 85–86 s | 117–118 s | 77–78 s | 112–120 s |
| Peak VRAM | 0.121 GB | 0.356 GB | 0.121 GB | 0.356 GB |
| GPU temp mean / max | 49.1–49.5 / 51 °C | 51.0–51.3 / 52–53 °C | 48.7 / 51 °C | 50.5–53.3 / 52–57 °C |

- Epochs from epoch 2 onward stayed within 11.8–14.5 s (ResNet18-1D) and 18.2–20.1 s (TCN) in every run; run wall times add up to the batch wall-clock (133.0 vs 132.9 min).
- **Standby: no stalls.** Modern Standby (display off) from 19:46:39 to 21:08:30 and from 21:26:41; epochs inside those windows ran at normal speed. A Kernel-General time-sync event at 19:53 had a 0 ms delta. Script keep-awake guard and app keep-awake hold were both active. The Epic Games launcher was open but idle (8 MiB GPU memory, 0 % utilisation at launch).

## 3. (i) Threshold policy: `clean_fold9` vs `mixed_snr_fold9`, noise-aware BCE models (read-only)
Macro FAR@95 (MI/STTC/CD/HYP); Δ = mixed − clean, paired by seed. Per-class sensitivity for every row is in `phase5a_val_threshold_policy.md`.

| Model | −6 dB FAR, clean thr | −6 dB FAR, mixed thr | Δ −6 dB | Δ 0 dB | Δ clean | −6 dB macro sens, clean → mixed thr |
|---|---|---|---|---|---|---|
| ResNet18-1D | 0.563 | 0.568 | +0.004 ± 0.016 | +0.004 | +0.005 | 0.960 → 0.962 |
| TCN | 0.617 | 0.557 | −0.060 ± 0.022 | −0.046 | −0.035 | 0.979 → 0.972 |
| 1D-Transformer | 0.627 | 0.650 | +0.024 ± 0.029 | +0.025 | +0.020 | 0.953 → 0.961 |
| Bi-LSTM | 0.597 | 0.577 | −0.019 ± 0.019 | −0.014 | −0.009 | 0.971 → 0.969 |
| S4D | 0.586 | 0.579 | −0.007 ± 0.011 | −0.003 | −0.005 | 0.962 → 0.962 |
| BiMamba-2 | 0.667 | 0.625 | −0.041 ± 0.040 | −0.038 | −0.025 | 0.976 → 0.970 |

- **Mixed-SNR locking does not resolve BiMamba-2's −6 dB overshoot.** FAR falls 0.667 → 0.625 (−0.041 ± 0.040; per-class −6 dB sensitivity NORM 0.945, MI 0.971, STTC 0.973, CD 0.973, HYP 0.964), still above 0.95 sensitivity. Under the mixed policy BiMamba-2 is second-highest of six (Transformer 0.650), behind ResNet18-1D 0.568, TCN 0.557, Bi-LSTM 0.577, S4D 0.579.
- The `mixed_snr` threshold source averages SNRs from −6 to +24 dB, so it only partly corrects the −6 dB score shift; and for the clean condition it costs sensitivity (BiMamba-2 clean macro sens 0.942, STTC 0.927).
- TCN gains most from mixed locking (−0.060 at −6 dB, −0.035 clean); ResNet18-1D and the Transformer get slightly worse. The policy effect is architecture-dependent and small relative to seed SDs for most models.

## 4. (ii) 5A-1: BCE vs `fa_asymmetric`, noise-aware (`phase5a_val_fa_loss.md`)
Mean ± sd over 3 seeds; Δ = FA − BCE, paired by seed. `clean_fold9` thresholds unless noted.

| Metric | ResNet18-1D BCE | FA | Δ | TCN BCE | FA | Δ |
|---|---|---|---|---|---|---|
| Clean / 0 dB / −6 dB AUROC | .906 / .896 / .878 | .903 / .893 / .876 | −.003 / −.003 / −.002 | .911 / .901 / .885 | .909 / .899 / .882 | −.002 / −.002 / −.003 |
| Clean FAR@95 | 0.401 | 0.428 | +0.027 ± 0.020 | 0.389 | 0.408 | +0.019 ± 0.021 |
| 0 dB FAR@95 | 0.449 | 0.489 | +0.040 ± 0.034 | 0.470 | 0.525 | +0.054 ± 0.022 |
| −6 dB FAR@95 | 0.563 | 0.601 | +0.037 ± 0.053 | 0.617 | 0.700 | +0.083 ± 0.015 |
| −6 dB FAR@95, mixed_snr thr | 0.568 | 0.588 | +0.020 | 0.557 | 0.622 | +0.065 |
| −6 dB sens NORM / MI / STTC / CD / HYP | .955/.958/.989/.949/.943 | .967/.960/.987/.954/.966 | | .956/.978/.987/.966/.986 | .968/.972/.991/.987/.990 | |
| −6 dB macro sens | 0.960 | 0.967 | +0.007 | 0.979 | 0.985 | +0.006 |
| Calibration slope, clean / −6 dB | 0.83 / 1.09 | 1.27 / 1.95 | +0.44 / +0.86 | 0.78 / 1.14 | 1.18 / 2.04 | +0.40 / +0.90 |
| ECE, clean / −6 dB | 0.043 / 0.049 | 0.157 / 0.177 | +0.114 / +0.128 | 0.041 / 0.041 | 0.136 / 0.175 | +0.095 / +0.134 |
| Native-noisy AUROC / FAR | 0.906 / 0.399 | 0.901 / 0.436 | −0.005 / +0.036 | 0.907 / 0.396 | 0.905 / 0.413 | −0.002 / +0.017 |

Clean-condition per-class sensitivity is 0.950–0.953 for every class and run (locking point). Full per-class rows at clean / 0 dB / −6 dB are in the table file.

- **The FA loss did not reduce false alarms on either baseline:** FAR rises at every condition (−6 dB: +0.037 ResNet18-1D, +0.083 ± 0.015 TCN, consistent across TCN seeds), AUROC drops slightly (−0.002 to −0.005, within H5's 0.01 margin), and calibration degrades sharply (slope > 1 = under-confident, D-47; ECE ×3–4).
- Consistent with the D-58 note: with γ₋ = 2 the factor p_m² ≤ 1 down-weights negatives overall relative to positives, so probabilities are compressed upward. Locked-threshold FAR@95 depends on ranking at high sensitivity, and the ranking among hard negatives got slightly worse, not better.
- Training: the FA runs stopped at 22–26 (ResNet18-1D) and 30–34 epochs (TCN), the same range as BCE; best selection AUROC 0.894–0.896 vs 0.897–0.901 (ResNet18-1D) and 0.901–0.903 vs 0.903–0.904 (TCN). Their `val_loss` (0.16–0.18) is the FA loss and not comparable with BCE.
- **H5 is not supported on Fold 9 for these two architectures** with the locked Phase-2 parameterisation (γ/m were not tuned; D-58).

## 5. (iii) 5A-2: matched `bandpass_train=True` (`phase5a_val_bandpass_train.md`)
Clean BCE regime. (a) unfiltered train / unfiltered eval, `clean_fold9` thr; (b) unfiltered train / band-pass eval, `clean_fold9_bp`; (c) band-pass train / band-pass eval, `clean_fold9_bp`. Sensitivity columns: per-class sensitivity at the row's thresholds.

| Model | Pipeline | Cond. | AUROC | FAR@95 | NORM | MI | STTC | CD | HYP | macro sens |
|---|---|---|---|---|---|---|---|---|---|---|
| ResNet18-1D | (a) | −6 dB | 0.777 | 0.852 | 0.483 | 0.995 | 0.997 | 0.999 | 0.739 | 0.933 |
| ResNet18-1D | (b) | −6 dB | 0.790 | 0.816 | 0.339 | 1.000 | 0.997 | 0.987 | 0.719 | 0.926 |
| ResNet18-1D | (c) | −6 dB | 0.766 | 0.904 | 0.140 | 1.000 | 0.995 | 0.998 | 0.807 | 0.950 |
| ResNet18-1D | (a) / (b) / (c) | 0 dB | .856 / .858 / .853 | .676 / .652 / .752 | .842 / .792 / .616 | | | | .846 / .787 / .861 | |
| ResNet18-1D | (a) / (b) / (c) | clean | .906 / .907 / .907 | .415 / .405 / .409 | ≈ 0.95 all classes | | | | | |
| TCN | (a) | −6 dB | 0.782 | 0.955 | 0.368 | 1.000 | 1.000 | 1.000 | 0.929 | 0.982 |
| TCN | (b) | −6 dB | 0.830 | 0.916 | 0.161 | 1.000 | 0.999 | 0.999 | 0.892 | 0.972 |
| TCN | (c) | −6 dB | 0.794 | 0.828 | 0.099 | 1.000 | 0.999 | 1.000 | 0.607 | 0.902 |
| TCN | (a) / (b) / (c) | 0 dB | .868 / .881 / .867 | .804 / .704 / .741 | .795 / .688 / .630 | | | | .938 / .892 / .765 | |
| TCN | (a) / (b) / (c) | clean | .912 / .915 / .915 | .391 / .372 / .371 | ≈ 0.95 all classes | | | | | |

Paired (c) − (b), −6 dB, `clean_fold9_bp`: ResNet18-1D AUROC −0.024 ± 0.014, FAR +0.088 ± 0.069, NORM sens −0.199; TCN AUROC −0.036 ± 0.009, FAR −0.088 ± 0.056, HYP sens −0.285 ± 0.135, NORM −0.062. D-46 rows under `clean_fold9` thresholds are in the table file (same picture: ResNet18-1D (c) −6 dB FAR 0.914 with NORM 0.310; TCN (c) 0.908 with NORM 0.242).

- **Matched filtering does not fix the −6 dB failure; it makes ranking worse.** −6 dB AUROC with matched training is below inference-only filtering for both models (ResNet18-1D 0.766 vs 0.790, TCN 0.794 vs 0.830) and, for ResNet18-1D, below no filtering at all (0.777).
- **TCN's lower (c) FAR (0.828) is not fewer false alarms:** it comes with HYP sensitivity 0.607 ± 0.161, NORM 0.099 and macro sensitivity 0.902 (< 0.95), i.e. suppressed positive calls (the D-46 pattern).
- NORM sensitivity collapses further under every band-pass pipeline at −6 dB (ResNet18-1D 0.483 → 0.339 → 0.140; TCN 0.368 → 0.161 → 0.099).
- On clean data the filter is harmless: (c) matches (b) within 0.001 AUROC and improves clean calibration (slope 0.82 / 0.89 vs 0.76 / 0.77; ECE 0.038 / 0.036). Clean selection AUROC was marginally higher (ResNet18-1D 0.905–0.909 vs 0.905–0.906; TCN 0.914–0.917 vs 0.911–0.913).
- Conclusion: the band-passed FAR increase seen in Phases 3–4 is not a train/inference-mismatch artefact; noise-aware training remains the effective remedy. (Interpretation, not tested here: the 0.5–40 Hz filter cannot remove the in-band part of the NSTDB `em`/`ma` noise.)

## 6. Verification
- **pytest:** 166 passed, 0 skipped (488 s; `logs/pytest_5a_post.log`, git-ignored). Round trips: `test_latest_final_run_round_trip` on `final_bimamba2_noise_aware_bce_s456`; `test_latest_ablation_run_round_trip` on the newest ablation run, `ablation_tcn_clean_bp_s456` (thresholds + metrics recomputed from `val_preds.npz`).
- `logs/test_unlock_audit.log`: absent. No core (`final_*`) run or core table was created or changed; all core tables untouched.

## 7. Recommendation for Phase 5B (for PI decision)
- **BiMamba-2 `fa_asymmetric` (noise-aware, 3 seeds, ~3.3 h): run it only as the planned H5 completeness arm, with low expected benefit.** On both baselines the locked FA loss raised FAR (+0.04 / +0.08 at −6 dB) and broke calibration, and BiMamba-2's problem (scores shifting upward under noise, −6 dB macro sens 0.976) is the direction this loss pushes further. If the PI wants the loss factor tested fairly, a Fold-9-tuned γ₋/m (the protocol L2 grid, never searched) would be a separate, protocol-changing decision needing its own entry; I do not recommend it inside 5B.
- **Do not add BiMamba-2 `bandpass_train=True`.** 5A-2 shows matched filtering lowers −6 dB AUROC for both baselines and its only FAR gain (TCN) comes from suppressed sensitivity.
- **Threshold policy:** mixed-SNR locking is a cheap partial fix for some architectures (TCN −0.060, BiMamba-2 −0.041 at −6 dB) but costs clean sensitivity and does not bring BiMamba-2 below the baselines. A condition-matched (e.g. per-SNR-band) threshold analysis is a read-only option for Phase 6 discussion, not a training change.

# Phase 6B Report: one-time Fold-10 test evaluation (frozen thresholds) and preregistered statistics

**Date:** 2026-12-08 · **Status:** complete. Phase 7 has not started.
**Fold 10 was unlocked once** under D-60, which the PI approved before any Fold-10 access. All numbers below are **Fold-10 test** results from 51 frozen runs at frozen Fold-9 thresholds: no retraining, no re-locking, and no Fold-9 file modified.

Sources (no number below is hand-computed):
- `results/tables/phase6_test_confirmatory.{csv,md}` and `phase6_test_exploratory.{csv,md}` (`experiments/phase6_stats.py`, B = 2000);
- `phase6_test_6models.{csv,md}` (`experiments/phase6_tables.py`);
- `phase6_test_diag_{calibration,sensitivity,thresholds,oracle}.{csv,md}` (`experiments/phase6_diagnostics.py --split test`);
- `results/runs/*/test_metrics.json`;
- the logs `logs/phase6b_*.log` and `logs/test_unlock_audit.log` (git-ignored).

## 1. Unlock audit and provenance
- **Sign-off commit:** `94a5d69` marked D-60 approved and touched only `docs/decision_log.md`. `git status --porcelain` was empty and the inventory was 51/51 before launch.
- **Single invocation:** `eval_test_fold10 --allow-sealed-test --include-single-noise` ran 15:52:48 → 16:26:50, exit 0, 2,035.8 s (33.9 min). No repo file was touched while it ran.
- **`logs/test_unlock_audit.log`:** exactly **1 line**, `2026-12-08T15:52:49 commit=94a5d69ff510301d556d8a60160527dd5ead502d SESSION experiments.eval_test_fold10 runs=51 single_noise=True …`.
- **Outputs:** all 51 runs have `test_preds.npz` and `test_metrics.json`.
  - 33 runs have 16 conditions; the 18 core noise-aware runs have 22 (with single-noise).
  - Every run records `eval_commit 94a5d69` with `eval_dirty false`.
  - Every `thresholds_fold9.json` SHA-256 equals the hash recorded at evaluation time.
  - No Fold-9 file, checkpoint or config has a modification time after the launch.
- **Fold 10 data:** 2,158 records from 1,877 unique patients (513 native-noisy), with identical record order in all 51 runs.
- **Patient disjointness:** overlap Folds 1–8 ↔ Fold 9 = 0; Folds 1–8 ↔ Fold 10 = 0; Fold 9 ↔ Fold 10 = 0. Fold 9 has 2,146 records from 1,917 patients.
- **Point estimates:** 348 per-run frozen-threshold estimates used by the contrasts match `test_metrics.json` to ≤ 1e-9.
- **Hardware:** RTX 4050, bf16, pure-PyTorch SSD backend for BiMamba-2.
  - GPU temperature 39–51 °C; peak GPU memory in use 1,809 MiB (nvidia-smi samples every 5 s, `logs/phase6b_gpu_samples.log`).
  - Modern Standby (display off) began at 15:57:09 with no stall: 33.9 min vs 33.0 min for the Fold-9 dry run.
  - Bootstrap: 640.6 s. Diagnostics: < 1 min.

## 2. Confirmatory results (D-60, 17 tests, Holm within family, α = 0.05)
Mean ± SD over 3 seeds; Δ = A − B. Two-sided tests: "significant" means the 95 % joint-bootstrap CI excludes 0 after Holm. NI = non-inferiority, margin 0.01.

| id | Contrast (A − B) | Endpoint | A | B | Δ | 95 % CI | p raw | p Holm | Result |
|---|---|---|---|---|---|---|---|---|---|
| F1.1 | BiMamba-2 NA − ResNet18-1D NA | **−6 dB FAR (primary)** | 0.686 ± 0.099 | 0.568 ± 0.030 | **+0.118** | [+0.065, +0.143] | 0.0010 | 0.0040 | significant, **BiMamba-2 worse** |
| F1.2 | BiMamba-2 NA − ResNet18-1D NA | −6 dB AUROC (co-primary) | 0.8716 ± 0.0023 | 0.8718 ± 0.0025 | −0.0002 | [−0.0040, +0.0037] | 0.8916 | 1.0000 | n.s. |
| F1.3 | BiMamba-2 NA − ResNet18-1D NA | native-noisy FAR | 0.408 ± 0.025 | 0.383 ± 0.018 | +0.025 | [−0.013, +0.051] | 0.2049 | 0.6147 | n.s. |
| F1.4 | BiMamba-2 NA − ResNet18-1D NA | clean FAR | 0.408 ± 0.017 | 0.396 ± 0.015 | +0.013 | [−0.025, +0.036] | 0.6837 | 1.0000 | n.s. |
| F2.1 | BiMamba-2 NA − TCN clean | clean AUROC (NI) | 0.9070 ± 0.0018 | 0.9089 ± 0.0007 | −0.0020 | [−0.0048, ∞) | 0.0005 | 0.0005 | **non-inferior** |
| F3.1 | ResNet18-1D NA − clean | −6 dB FAR | 0.568 ± 0.030 | 0.850 ± 0.096 | −0.282 | [−0.320, −0.212] | 0.0010 | 0.0060 | significant, NA better |
| F3.2 | TCN NA − clean | −6 dB FAR | 0.654 ± 0.047 | 0.958 ± 0.035 | −0.304 | [−0.367, −0.245] | 0.0010 | 0.0060 | significant, NA better |
| F3.3 | 1D-Transformer NA − clean | −6 dB FAR | 0.650 ± 0.014 | 0.917 ± 0.023 | −0.267 | [−0.296, −0.224] | 0.0010 | 0.0060 | significant, NA better |
| F3.4 | Bi-LSTM NA − clean | −6 dB FAR | 0.604 ± 0.032 | 0.890 ± 0.059 | −0.286 | [−0.320, −0.221] | 0.0010 | 0.0060 | significant, NA better |
| F3.5 | S4D NA − clean | −6 dB FAR | 0.580 ± 0.066 | 0.715 ± 0.098 | −0.135 | [−0.183, −0.085] | 0.0010 | 0.0060 | significant, NA better |
| F3.6 | BiMamba-2 NA − clean | −6 dB FAR | 0.686 ± 0.099 | 0.862 ± 0.073 | −0.176 | [−0.217, −0.131] | 0.0010 | 0.0060 | significant, NA better |
| F4.1 | ResNet18-1D FA − BCE | −6 dB FAR | 0.604 ± 0.083 | 0.568 ± 0.030 | +0.036 | [−0.013, +0.051] | 0.2499 | 0.2499 | n.s. |
| F4.2 | TCN FA − BCE | −6 dB FAR | 0.731 ± 0.039 | 0.654 ± 0.047 | +0.077 | [+0.038, +0.104] | 0.0010 | 0.0030 | significant, **FA worse** |
| F4.3 | BiMamba-2 FA − BCE | −6 dB FAR | 0.729 ± 0.104 | 0.686 ± 0.099 | +0.043 | [+0.007, +0.077] | 0.0210 | 0.0420 | significant, **FA worse** |
| F4.4 | ResNet18-1D FA − BCE | clean AUROC (NI) | 0.8985 ± 0.0026 | 0.9023 ± 0.0013 | −0.0037 | [−0.0055, ∞) | 0.0005 | 0.0030 | non-inferior |
| F4.5 | TCN FA − BCE | clean AUROC (NI) | 0.9061 ± 0.0003 | 0.9076 ± 0.0013 | −0.0016 | [−0.0030, ∞) | 0.0005 | 0.0030 | non-inferior |
| F4.6 | BiMamba-2 FA − BCE | clean AUROC (NI) | 0.9030 ± 0.0034 | 0.9070 ± 0.0018 | −0.0040 | [−0.0062, ∞) | 0.0005 | 0.0030 | non-inferior |

**Verdicts:**
- **H1 is not supported.** Noise-aware BiMamba-2 has a significantly *higher* −6 dB FAR@95 than the Fold-9-selected baseline (ResNet18-1D): +0.118, Holm p = 0.004. Its −6 dB AUROC is the same (Δ −0.0002). Native-noisy and clean FAR do not differ significantly.
- **H2 is supported.** Noise-aware BiMamba-2's clean AUROC is non-inferior to the best clean-trained baseline (TCN): Δ −0.0020, one-sided lower bound −0.0048 > −0.01.
- **H4 is supported** for all 6 architectures. Noise-aware training lowers −6 dB FAR at clean-locked thresholds by 0.135 (S4D) to 0.304 (TCN), Holm p = 0.006 each.
  - The protocol's sensitivity-drift part holds descriptively for clean-trained models. At −6 dB, NORM sensitivity falls to 0.37–0.55 and HYP to 0.57–0.98, while MI/STTC/CD are flagged almost always (sensitivity 0.87–1.00) (`phase6_test_6models.md`).
  - Noise-aware models stay at 0.93–0.98 for every class.
- **H5 is not supported.** The FA loss lowers −6 dB FAR for no architecture: TCN +0.077 and BiMamba-2 +0.043 (both significantly worse), ResNet18-1D +0.036 (n.s.). Its clean AUROC is non-inferior in all 3 (Δ −0.0016 to −0.0040). This applies only to the locked parameterisation (γ₊ 0, γ₋ 2, m 0.05; D-59 scope note).
- **H3:** not evaluable (D-60).

## 3. 6-model Fold-10 test summary (point estimates; full table with per-class sensitivity, band-pass, calibration and single-noise in `phase6_test_6models.md`)
| Model | Regime | clean AUROC | 0 dB AUROC | −6 dB AUROC | clean FAR | 0 dB FAR | −6 dB FAR | −6 dB sens NORM / HYP | native-noisy AUROC / FAR |
|---|---|---|---|---|---|---|---|---|---|
| ResNet18-1D | clean | 0.903 | 0.853 | 0.765 | 0.414 | 0.678 | 0.850 | 0.491 / 0.721 | 0.900 / 0.415 |
| TCN | clean | 0.909 | 0.863 | 0.781 | 0.392 | 0.825 | 0.958 | 0.374 / 0.944 | 0.899 / 0.404 |
| 1D-Transformer | clean | 0.894 | 0.832 | 0.731 | 0.442 | 0.731 | 0.917 | 0.549 / 0.983 | 0.887 / 0.450 |
| Bi-LSTM | clean | 0.906 | 0.849 | 0.755 | 0.411 | 0.663 | 0.890 | 0.479 / 0.883 | 0.899 / 0.419 |
| S4D | clean | 0.900 | 0.823 | 0.694 | 0.408 | 0.651 | 0.715 | 0.405 / 0.567 | 0.891 / 0.418 |
| BiMamba-2 | clean | 0.905 | 0.854 | 0.750 | 0.427 | 0.747 | 0.862 | 0.504 / 0.752 | 0.895 / 0.444 |
| ResNet18-1D | NA | 0.902 | 0.893 | 0.872 | 0.396 | 0.447 | 0.568 | 0.956 / 0.939 | 0.896 / 0.383 |
| TCN | NA | 0.908 | 0.900 | 0.881 | 0.396 | 0.480 | 0.654 | 0.956 / 0.983 | 0.900 / 0.398 |
| 1D-Transformer | NA | 0.899 | 0.878 | 0.840 | 0.416 | 0.516 | 0.650 | 0.956 / 0.968 | 0.889 / 0.414 |
| Bi-LSTM | NA | 0.906 | 0.895 | 0.876 | 0.382 | 0.468 | 0.604 | 0.948 / 0.973 | 0.896 / 0.385 |
| S4D | NA | 0.905 | 0.894 | 0.869 | 0.398 | 0.466 | 0.580 | 0.966 / 0.962 | 0.895 / 0.405 |
| BiMamba-2 | NA | 0.907 | 0.897 | 0.872 | 0.408 | 0.534 | 0.686 | 0.934 / 0.953 | 0.897 / 0.408 |

## 4. Exploratory findings (not confirmatory; X-family Holm is within-family only)
- **SNR-averaged FAR (X4.0, the protocol's H1 wording):**
  - BiMamba-2 NA 0.485 vs ResNet18-1D NA 0.434: Δ +0.051 [+0.010, +0.075], Holm p (X4 family) 0.075.
  - Descriptively (6-model table), Bi-LSTM NA is 0.436. BiMamba-2 vs Bi-LSTM on this endpoint was not a preregistered contrast and has no CI.
  - Under either H1 comparator choice, BiMamba-2 has the highest SNR-averaged FAR of the 6 noise-aware models (next: Transformer 0.479, TCN 0.457).
- **All-pairs at −6 dB (X1 FAR / X2 AUROC):**
  - FAR ranking (noise-aware): ResNet18-1D 0.568 < S4D 0.580 < Bi-LSTM 0.604 < Transformer 0.650 ≈ TCN 0.654 < BiMamba-2 0.686.
  - BiMamba-2 is significantly worse than ResNet18-1D, S4D and Bi-LSTM (X1 Holm p ≤ 0.022), and not significantly different from TCN or the Transformer.
  - AUROC: TCN 0.881 is the best and significantly above BiMamba-2 (Δ +0.0090). The Transformer, at 0.840, is significantly below all others. BiMamba-2 (0.872) is level with ResNet18-1D and S4D.
- **Single artifact at −6 dB** (noise-aware models; `em` was in training):
  - Every model is hardest on `em`: AUROC 0.815–0.861, FAR 0.696–0.791. `ma` is intermediate (FAR 0.516–0.673) and `bw` is easiest (FAR 0.466–0.532).
  - BiMamba-2 has the highest FAR under all three (bw 0.532, ma 0.673, em 0.791). X6 vs ResNet18-1D: Δ +0.067 / +0.157 / +0.095, all CIs > 0.
- **Threshold shift replicates on Fold 10** (`phase6_test_diag_oracle.md`; in-sample oracle, descriptive):

  | Model (NA) | −6 dB FAR, frozen `clean_fold9` | −6 dB FAR, oracle | Threshold-shift error |
  |---|---|---|---|
  | BiMamba-2 | 0.686 | 0.566 | +0.120 |
  | ResNet18-1D | 0.568 | 0.564 | +0.004 |
  | TCN | 0.654 | 0.527 | +0.127 |
  | Bi-LSTM | 0.604 | 0.538 | +0.066 |
  | S4D | 0.580 | 0.558 | +0.021 |
  | 1D-Transformer | 0.650 | 0.635 | +0.015 |

  - BiMamba-2's ranking-only FAR matches ResNet18-1D's. Its primary-endpoint deficit is therefore almost entirely a calibration/threshold-transfer effect: its scores shift under noise, so a clean-locked threshold over-fires (−6 dB macro sensitivity 0.972 vs the 0.95 target).
  - `mixed_snr_fold9` thresholds recover part of it (BiMamba-2 0.647; X3.1 Δ vs ResNet18-1D still +0.074 [+0.034, +0.108]).
- **Calibration** (`phase6_test_diag_calibration.md`, macro):
  - Noise-aware BCE models stay well calibrated at −6 dB: ECE 0.034–0.053, α −0.215 to +0.121. BiMamba-2 NA has the lowest clean slope (β 0.661, the most over-confident); at −6 dB its β is 0.828 (S4D 0.826).
  - Clean-trained models degrade at −6 dB: ECE 0.143–0.179.
  - **The FA loss over-predicts on Fold 10 too**, replicating Fold 9: α −1.10 to −1.15 (clean) and −1.01 to −1.04 (−6 dB); mean P 0.39–0.43 vs prevalence 0.259; −6 dB β 1.65–2.04.
- **HYP threshold stability** (Fold-9 bootstrap, 268 positives): BiMamba-2 NA has the widest relative CI (1.40 mean, 1.57 max) vs ResNet18-1D NA 0.88. Fold-10 HYP sensitivity at −6 dB for BiMamba-2 NA is 0.953 ± 0.034.
- **Band-passed input (D-46, matched `clean_fold9_bp` thresholds):** filtering does not rescue clean-trained models (−6 dB FAR 0.784–0.937, NORM sensitivity 0.11–0.42). For noise-aware models it slightly raises FAR (−6 dB 0.616–0.724 vs unfiltered 0.568–0.686).
- **`bandpass_train` (X5) replicates 5A-2:** matched band-pass training lowers −6 dB_bp AUROC vs inference-only filtering:
  - ResNet18-1D 0.760 vs 0.779 (Δ −0.019 [−0.025, −0.012]);
  - TCN 0.792 vs 0.827 (Δ −0.036 [−0.041, −0.031]).

## 5. Verification and test updates
- **Full pytest:** 194 passed, 0 skipped (5 min 38 s; `logs/phase6b_pytest.log`). `tests/test_phase6_eval.py` was updated after the unlock, as the gate instructions anticipated:
  - Before the unlock, the autouse fixture asserted that the real `logs/test_unlock_audit.log` was *absent*. It now asserts the real log is *byte-identical before and after every test*. All seal-guard tests still write only to a temporary audit log, as before.
  - The inventory test no longer asserts that test outputs are absent.
  - New tests:
    - the real audit log holds exactly one entry at commit `94a5d69`;
    - all 51 Fold-10 outputs exist, with eval commit, `dirty false`, unchanged threshold hashes and identical record order;
    - Fold 9 and Fold 10 are patient-disjoint;
    - `test_metrics.json` is recomputable from `test_preds.npz` and the frozen thresholds (1e-9);
    - the 6-model table matches `test_metrics.json`.
- **New file:** `experiments/phase6_tables.py`, a table generator that only reads `test_metrics.json` and writes the 6-model summary. `src/evaluation/phase6.py` and `phase6_plan.py` are unchanged since `eec3e74`.

## 6. Summary
- The three-family core result:
  1. Noise-aware training is the dominant factor (H4, all 6 architectures).
  2. The selective SSM (BiMamba-2) matches the best CNN on ranking under noise but has the worst false-alarm rate at clinically locked thresholds. This is driven by threshold shift under noise rather than ranking (H1 rejected in the unfavourable direction). It stays non-inferior on clean data (H2).
  3. The locked FA-asymmetric loss does not reduce false alarms and miscalibrates probabilities (H5).
- The paper is therefore framed as the benchmark outcome anticipated in `docs/research_hypotheses.md` §"If H1 is not supported".

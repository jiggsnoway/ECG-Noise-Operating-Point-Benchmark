# Phase 6A Report: pre-unlock evaluation engine, preregistration (D-60) and dry runs

**Date:** 2026-12-08 · **Status:** complete. **Fold 10 is still sealed:** `--allow-sealed-test` was never passed, no Fold-10 dataset was built, and `logs/test_unlock_audit.log` does not exist. Phase 6B has not started.
Decision entry: **D-60 (draft, awaiting PI sign-off).** Every number below comes from Fold-9 artifacts or from the dry-run logs named next to it.

## 1. What was built
| Component | Role |
|---|---|
| `src/evaluation/phase6_plan.py` | Machine-readable D-60: arms, endpoints, the Fold-9-selected comparators, and the 4 confirmatory + 6 exploratory families. |
| `src/evaluation/phase6.py` | Weighted metrics (AUROC, AUPRC, ECE, calibration α/β, mean P, threshold at 95 % sensitivity, FPR/sensitivity). Patient-grouped bootstrap weights. Joint Fold-9 re-lock / Fold-10 evaluation. Seed-averaged paired contrasts. Holm. |
| `experiments/eval_test_fold10.py` | The only Fold-10 entry point. Guards, in order: flag (exit 2), 51-run inventory (exit 3), clean tree (exit 3), then exactly one audit entry per invocation. Writes `test_preds.npz` / `test_metrics.json` (same schemas as the Fold-9 files; frozen thresholds; thresholds-file SHA-256 checked before and after). Resume-safe. `--include-single-noise` (bw/ma/em at 0/−6 dB, 18 core NA runs). `--split val` replays Fold 9 for verification. |
| `experiments/phase6_stats.py` | Reads stored predictions only; never builds a dataset. Checks patient disjointness (Folds 1–8 / 9 / 10) and that record order is identical across runs. After the unlock it also checks per-run point estimates against `test_metrics.json` (to 1e-9). B = 2000 bootstrap with Holm per family. Writes `results/tables/phase6_test_{confirmatory,exploratory}.*`. `--synthetic` writes only to a scratch directory. |
| `experiments/phase6_diagnostics.py` | Calibration drift (α, β, ECE, mean P per class), per-class sensitivity unfiltered and band-passed (both bp policies), Fold-9 threshold stability, frozen vs oracle thresholds. `--split val` or `--split test`. |
| `src/data/seal.py` | `begin_test_session` / `end_test_session`: one audit line per evaluation invocation instead of one per dataset instance. `allow` must still be exactly `True` on every call. |
| `src/utils/run_io.py` | `save_val_preds` / `load_val_preds` take an optional `filename` (`test_preds.npz`). The default behaviour is unchanged. |
| `tests/test_phase6_eval.py` | 21 tests (§4). |

## 2. Preregistration (D-60), for PI sign-off
Primary endpoint: −6 dB mixed-NSTDB macro FAR@95 (MI/STTC/CD/HYP) at frozen `clean_fold9` thresholds. Co-primary: −6 dB macro-AUROC. Holm within each family, α = 0.05; 17 confirmatory tests.

| Family (Holm m) | Hypothesis | Contrast A − B | Endpoints |
|---|---|---|---|
| F1_H1_architecture (m = 4) | H1 | BiMamba-2 NA − ResNet18-1D NA (Fold-9-selected best NA baseline) | −6 dB FAR · −6 dB AUROC · native-noisy FAR · clean FAR (two-sided) |
| F2_H2_clean_noninferiority (m = 1) | H2 | BiMamba-2 NA − TCN clean-trained (Fold-9-selected) | clean AUROC, NI margin 0.01 (one-sided) |
| F3_H4_threshold_transfer (m = 6) | H4 | NA − clean-trained, for each of the 6 architectures | −6 dB FAR at clean-locked thresholds (two-sided); per-class sensitivity reported |
| F4_H5_loss (m = 6) | H5 | `fa_asymmetric` − BCE (NA): ResNet18-1D, TCN, BiMamba-2 | −6 dB FAR (two-sided, 3 tests) · clean AUROC NI 0.01 (3 tests) |

- **H3 is not evaluable:** every run trained with `em`. The held-out-noise arm was never scheduled.
- **Exploratory families**, labelled exploratory and never claimed:
  - X1 / X2: all 15 noise-aware pairs, on −6 dB FAR and on −6 dB AUROC.
  - X3: `mixed_snr_fold9` policy.
  - X4: SNR grid, including the SNR-averaged FAR in the protocol's H1 wording.
  - X5: `bandpass_train` vs inference band-pass.
  - X6: single-artifact FAR.
- **Decision point for the PI (H1 comparator):** the choice depends on the endpoint used to rank baselines on Fold 9.
  - The −6 dB primary endpoint selects ResNet18-1D (0.563 vs Bi-LSTM 0.597).
  - `docs/research_hypotheses.md` defines H1 as FAR averaged over the 6 SNRs. That endpoint would select Bi-LSTM (0.435 vs 0.438).
  - The draft follows the −6 dB endpoint from the Phase 6A instructions and reports the SNR average as X4.0.
- **Bootstrap:**
  - B = 2000, resampled by `patient_id`; Fold-9 weights use seed 20260601 and Fold-10 weights seed 20260602.
  - Threshold-free metrics resample Fold-10 patients only.
  - FAR and sensitivity jointly re-lock the threshold on resampled Fold-9 patients and evaluate it on resampled Fold-10 patients.
  - Point estimates use the frozen thresholds, averaged over seeds; there is no ensembling.

## 3. Audits and dry runs (Fold 10 untouched)
- **NSTDB test-partition isolation:**
  - Boundaries at 360 Hz, identical for bw/ma/em (650 000 samples): train [0, 455 000), val [465 800, 552 500), test [563 300, 650 000) = 240.8 s per channel.
  - Guard gaps are 30 s (10 800 samples).
  - Fold-10 noise comes only from the test partition: the dataset pairs each split with its own noise partition. A test poisons the train and val partitions with NaN; test-split noise stays finite and val-split noise does not.
- **Fold-9 inference replay:** `eval_test_fold10 --split val --include-single-noise` re-ran all 51 runs on the full Fold 9 (2,146 records) through the Phase 6 inference path.
  - Predictions were **bit-identical** to the stored `val_preds.npz`: max |Δp| = 0.0 over 51 runs × 16 conditions.
  - Wall-clock 1,980.5 s (33.0 min). This includes building all 22 conditions once (60 s total) and the single-noise arm.
  - Per-run time by model:

    | Model | Runs | Total | Per run |
    |---|---|---|---|
    | BiMamba-2 | 9 | 1,043 s | 116 s |
    | TCN | 12 | 486 s | 41 s |
    | S4D | 6 | 213 s | 36 s |
    | ResNet18-1D | 12 | 97 s | 8 s |
    | Bi-LSTM | 6 | 74 s | 12 s |
    | Transformer | 6 | 67 s | 11 s |

  - Log: `logs/phase6a_dryrun_fold9.log`.
- **Output schema:** `write_test_outputs` applied to Fold-9 predictions reproduces `val_metrics.json` to 1e-9 across every view and policy. The NPZ keys are identical and the thresholds file is unchanged (tested).
- **Synthetic stats dry run:** pseudo-Fold-10 predictions were built from Fold 9 with ids offset and logits perturbed. All 17 confirmatory and 39 exploratory contrasts ran (X6's 3 skipped: no single-noise conditions in the synthetic data). The full B = 2000 run took 627.4 s (10.5 min; `logs/phase6a_synthetic_stats.log`). Synthetic numbers are not results.
- **FA probability-shift direction** (read-only Fold 9, `results/tables/phase6a_val_diag_calibration.md`, macro over the 5 classes, 3-seed mean):

  | Arm | Condition | α (cal.-in-the-large) | β (slope) | mean P | prevalence |
  |---|---|---|---|---|---|
  | ResNet18-1D NA BCE → FA | clean | −0.189 → −1.152 | 0.834 → 1.272 | 0.275 → 0.414 | 0.260 |
  | ResNet18-1D NA BCE → FA | −6 dB | −0.047 → −1.038 | 1.087 → 1.950 | 0.267 → 0.433 | 0.260 |
  | TCN NA BCE → FA | clean | −0.029 → −1.125 | 0.776 → 1.177 | 0.264 → 0.393 | 0.260 |
  | TCN NA BCE → FA | −6 dB | +0.075 → −1.015 | 1.137 → 2.037 | 0.254 → 0.427 | 0.260 |
  | BiMamba-2 NA BCE → FA | clean | +0.088 → −1.106 | 0.657 → 1.173 | 0.256 → 0.392 | 0.260 |
  | BiMamba-2 NA BCE → FA | −6 dB | +0.143 → −1.024 | 0.828 → 1.664 | 0.252 → 0.423 | 0.260 |

  The FA loss shifts probabilities **upward** in all 3 models (α ≈ −1, mean P about 0.13–0.17 above prevalence). It also compresses their spread (β > 1, i.e. under-confident). The Phase 5A wording ("compressed upward") was right. The Phase 5B sentence "compressed toward zero" was wrong and has been corrected in `docs/PHASE_5B_REPORT.md` §3.
- **Exploratory Fold-9 diagnostic** (`phase6a_val_diag_oracle.md`): at −6 dB, an in-sample oracle threshold gives macro FAR of 0.534 for BiMamba-2 NA, 0.520 for ResNet18-1D and 0.480 for TCN. With frozen `clean_fold9` thresholds the FARs are 0.667, 0.563 and 0.617. So most of BiMamba-2's −6 dB excess on Fold 9 is threshold-shift error (+0.132), not ranking. This is Fold-9, in-sample and descriptive; Phase 6B tests it on Fold 10 only as exploratory.
- **HYP threshold stability** (`phase6a_val_diag_thresholds.md`, `clean_fold9`, 268 Fold-9 positives): the relative bootstrap CI width runs from 0.56 to 1.57 across BCE arms. BiMamba-2 NA is widest (1.40 mean, 1.57 max).

## 4. Verification
- `tests/test_phase6_eval.py`: 21 tests.
  - Seal guard: no flag gives exit 2 with no data path, inventory or audit; a preflight failure or dirty tree writes no audit; one audit line per session.
  - Stats and diagnostics never construct datasets.
  - NSTDB partition boundaries, guards and test-only draws.
  - Patient grouping in bootstrap weights.
  - Weighted metrics vs sklearn and the unweighted engine.
  - Joint re-lock: all-ones weights reproduce the frozen thresholds; paired contrast and non-inferiority behave as expected.
  - Holm reference values.
  - Calibration direction under logit shift and scaling.
  - FA shift on Fold 9.
  - 51-run inventory, with dirty and missing detection.
  - D-60 family sizes vs the decision log.
  - Fold-9 comparator selection reproducible from the artifacts.
  - Fold-9 replay exact; test-output schema; synthetic stats dry run.
- Full suite: **190 passed, 0 skipped** (5 min 31 s).
- `logs/test_unlock_audit.log` is absent.

## 5. Phase 6B runtime estimate (one invocation on a clean tree, after D-60 sign-off)
| Step | Estimate | Basis |
|---|---|---|
| Inference, 51 runs, 16 conditions each | ≈ 29–30 min | Fold-9 replay: 33.0 min including the single-noise arm. Fold 10 is of similar size to Fold 9 [exact count unknown until the unlock]. |
| + optional single-noise arm (6 conditions × 18 runs) | ≈ +4 min | The share of the replay's core NA run time (≈ 3.7 min) plus 8 s of condition building. |
| `phase6_stats`, B = 2000 (17 confirmatory + 42 exploratory) | ≈ 11 min | Synthetic dry run at B = 2000: 627.4 s for 56 contrasts (X6's 3 FAR contrasts add ≈ 0.5 min). |
| `phase6_diagnostics --split test` | < 1 min | Fold-9 run: 10 s. |
| **Total** | **≈ 45 min** (≈ 41 min without the single-noise arm) | |

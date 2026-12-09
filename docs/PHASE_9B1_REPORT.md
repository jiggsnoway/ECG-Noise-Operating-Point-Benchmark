# Phase 9B.1 report: blind SQI/SNR threshold routing (Fold-9 gate) and the Georgia G12EC harness

Date 2026-12-09. Decision: D-64 (**DRAFT, awaiting PI sign-off and public GitHub push**). Code commit `8afd1de`;
every artifact below was rebuilt from that clean commit (`blind_sqi_estimator_meta.json`: `dirty: false`) and is
byte-identical to the first run, except for the latency timing.

**Guardrails held.** No backbone retraining, no change to any of the 51 runs in `results/runs/`, and no inference at
all: the gate uses the stored Fold-9 `val_preds.npz`. No PTB-XL Fold-10 access, and no external download.
`logs/test_unlock_audit.log` and `docs/test_unlock_audit_record.txt` are unchanged (SHA-256 `318cb953…e200`,
1 line), which is tested. `manuscript/` and every existing CSV are untouched.

## 1. Blind SQI/SNR estimator (9B.1.1)

- **Data isolation.** Training uses PTB-XL Folds 1-8 (17,084 labelled records) with noise from the NSTDB **train**
  partition only. Each record gives 4 seeded examples (68,336 in total):
  - clean, with the 30 dB sentinel as target;
  - mixed noise at SNR ~ U[-6, 24];
  - mixed noise at a grid level;
  - one single artifact (bw, ma or em) at SNR ~ U[-6, 24].
  Early stopping uses a patient-disjoint 10% of the Folds 1-8 patients. Fold 9 (2,146 records) uses noise from the
  NSTDB **val** partition only. It is regenerated bit-identically to the stored evaluation inputs: re-feeding the
  regenerated waveforms through a frozen ResNet18-1D checkpoint reproduced the stored logits with max |Δ| = 0.
  Unit tests check that the training noise comes only from `"train"` and that the Fold-9 path is `"val"`.
- **Features.** `src/sqi/features.py` computes 72 reference-free, scale-invariant features: 18 per lead,
  aggregated over the 12 leads by median, IQR, min and max. The per-lead features are:
  - spectral band fractions <0.5, 0.5-5, 5-15, 0.5-40, 25-50 and 40-50 Hz, plus spectral entropy and the
    HF/QRS power ratio;
  - first- and second-difference roughness, line length and MAD;
  - kurtosis, skewness and peak-to-peak/SD;
  - beat autocorrelation;
  - flatline and saturation fractions.
- **Model.** scikit-learn 1.9.1 HistGradientBoostingRegressor (1,252 iterations, seed 42; joblib 2.0 MB, git-ignored,
  SHA-256 recorded in the meta JSON). Fold-9 MAE is below 3.0 dB, so the 1D-CNN fallback was not triggered.

Fold-9 accuracy (`results/tables/phase9b1_val_blind_sqi_accuracy.{csv,md}`):

| | MAE (dB) | RMSE (dB) | R² | n |
|---|---|---|---|---|
| All 7 levels (clean = 30 dB + 6 mixed levels) | 2.22 | 3.21 | 0.928 | 15,022 |
| 6 noisy levels only | 2.52 | 3.44 | 0.887 | 12,876 |

| Condition | true SNR | predicted mean ± SD (dB) | MAE | bias |
|---|---|---|---|---|
| clean | 30 | 29.74 ± 1.12 | 0.47 | -0.26 |
| mixed +24 dB | 24 | 18.96 ± 3.24 | 5.08 | -5.04 |
| mixed +18 dB | 18 | 17.12 ± 3.07 | 2.24 | -0.88 |
| mixed +12 dB | 12 | 13.16 ± 2.99 | 2.55 | +1.16 |
| mixed +6 dB | 6 | 6.88 ± 2.36 | 1.97 | +0.88 |
| mixed 0 dB | 0 | 0.81 ± 1.80 | 1.54 | +0.81 |
| mixed -6 dB | -6 | -4.30 ± 1.22 | 1.71 | +1.70 |
| bw 0 / -6 dB | 0 / -6 | 1.28 ± 3.01 / -3.47 ± 1.95 | 2.55 / 2.54 | +1.28 / +2.53 |
| ma 0 / -6 dB | 0 / -6 | -0.36 ± 1.69 / -4.81 ± 1.06 | 1.26 / 1.21 | -0.36 / +1.19 |
| em 0 / -6 dB | 0 / -6 | 1.07 ± 2.64 / -3.45 ± 1.77 | 2.24 / 2.55 | +1.07 / +2.55 |

- **Batch-1 CPU latency** (feature extraction plus prediction, one ECG, median of 300 runs): **19.70 ms**
  [IQR 18.36-20.63]. In the first, dirty-tree run the same model measured 19.35 ms.
- **Known weakness.** +24 dB is under-estimated by 5 dB because, at that SNR, the injected noise sits close to
  PTB-XL's own native noise floor. Thresholds at 18, 24 and 30 dB are almost identical (see the clean rows below),
  so this error barely moves the operating point. At -6 dB the estimate is biased upward by about +1.7 dB
  (+2.5 dB for bw/em).

## 2. Fold-9 routing gate (9B.1.2)

- **Method.** 5-fold patient-grouped CV inside Fold 9 (1,917 patients, seed 42). Per-class 95%-sensitivity
  thresholds are fitted at -6/0/6/12/18/24/30 dB on 4/5 of the patients. On the held-out 1/5, each ECG is routed by
  its **blind** SNR estimate (primary: linear interpolation clamped to [-6, 30]; secondary: nearest level).
  Out-of-fold decisions are pooled over the 5 folds.
- **Comparators** (same folds): clean-locked FAR (thresholds fitted on clean data, CV) and true-SNR routing (upper
  bound).
- **Reporting.** Cells are mean ± SD over seeds 42/123/456. Sens = macro pathology sensitivity. Per-class
  sensitivity for NORM/MI/STTC/CD/HYP is in `results/tables/phase9b1_val_blind_sqi_routing.{csv,md}`; per-run values
  are in `phase9b1_val_blind_sqi_routing_runs.csv`.

| Arch | Cond | Clean-locked FAR | Sens | **Blind interp FAR** | Sens | Blind nearest FAR | Sens | True-SNR FAR | Sens |
|---|---|---|---|---|---|---|---|---|---|
| ResNet18-1D | Clean | 0.406 ± 0.016 | 0.949 | 0.405 ± 0.016 | 0.949 | 0.406 ± 0.016 | 0.949 | 0.406 ± 0.016 | 0.949 |
| ResNet18-1D | 0 dB | 0.451 ± 0.012 | 0.949 | 0.453 ± 0.013 | 0.948 | 0.455 ± 0.014 | 0.948 | 0.456 ± 0.014 | 0.949 |
| ResNet18-1D | -6 dB | 0.568 ± 0.029 | 0.958 | 0.528 ± 0.019 | 0.952 | 0.523 ± 0.019 | 0.950 | 0.515 ± 0.020 | 0.949 |
| BiLSTM | Clean | 0.382 ± 0.018 | 0.949 | 0.381 ± 0.018 | 0.949 | 0.382 ± 0.018 | 0.949 | 0.382 ± 0.018 | 0.949 |
| BiLSTM | 0 dB | 0.462 ± 0.023 | 0.954 | 0.443 ± 0.008 | 0.949 | 0.444 ± 0.007 | 0.950 | 0.444 ± 0.007 | 0.950 |
| BiLSTM | -6 dB | 0.595 ± 0.031 | 0.970 | 0.521 ± 0.013 | 0.954 | 0.516 ± 0.016 | 0.953 | 0.507 ± 0.020 | 0.949 |
| TCN | Clean | 0.389 ± 0.008 | 0.948 | 0.388 ± 0.008 | 0.948 | 0.389 ± 0.008 | 0.948 | 0.389 ± 0.008 | 0.948 |
| TCN | 0 dB | 0.470 ± 0.012 | 0.962 | 0.419 ± 0.011 | 0.947 | 0.421 ± 0.013 | 0.948 | 0.420 ± 0.014 | 0.949 |
| TCN | -6 dB | 0.615 ± 0.054 | 0.977 | 0.495 ± 0.012 | 0.955 | 0.491 ± 0.007 | 0.949 | 0.481 ± 0.003 | 0.947 |
| Transformer-1D | Clean | 0.414 ± 0.007 | 0.948 | 0.413 ± 0.007 | 0.948 | 0.414 ± 0.007 | 0.948 | 0.414 ± 0.007 | 0.948 |
| Transformer-1D | 0 dB | 0.503 ± 0.016 | 0.949 | 0.499 ± 0.010 | 0.949 | 0.501 ± 0.013 | 0.950 | 0.500 ± 0.017 | 0.950 |
| Transformer-1D | -6 dB | 0.624 ± 0.014 | 0.951 | 0.611 ± 0.005 | 0.950 | 0.612 ± 0.004 | 0.949 | 0.610 ± 0.004 | 0.948 |
| S4D | Clean | 0.409 ± 0.000 | 0.950 | 0.408 ± 0.001 | 0.950 | 0.409 ± 0.000 | 0.950 | 0.409 ± 0.000 | 0.950 |
| S4D | 0 dB | 0.473 ± 0.032 | 0.954 | 0.453 ± 0.006 | 0.948 | 0.455 ± 0.008 | 0.948 | 0.455 ± 0.011 | 0.948 |
| S4D | -6 dB | 0.588 ± 0.062 | 0.962 | 0.547 ± 0.023 | 0.951 | 0.547 ± 0.023 | 0.950 | 0.543 ± 0.023 | 0.949 |
| BiMamba-2 | Clean | 0.405 ± 0.014 | 0.948 | 0.404 ± 0.014 | 0.948 | 0.405 ± 0.014 | 0.948 | 0.405 ± 0.014 | 0.948 |
| BiMamba-2 | 0 dB | 0.517 ± 0.062 | 0.964 | 0.449 ± 0.024 | 0.949 | 0.451 ± 0.026 | 0.947 | 0.449 ± 0.028 | 0.948 |
| BiMamba-2 | -6 dB | 0.662 ± 0.107 | 0.973 | 0.544 ± 0.023 | 0.953 | 0.539 ± 0.016 | 0.950 | 0.532 ± 0.011 | 0.949 |

Sensitivity SDs across seeds are ≤ 0.019 (CSV). Under blind interp routing every per-class sensitivity is between
0.944 and 0.960. The stored full-Fold-9 clean-locked operating point (in-sample, `thresholds_fold9.json`) is in the
CSV as `clean_locked_stored`. It agrees with the CV clean-locked values within 0.007 FAR.

**Gate verdict: GO** (`results/tables/phase9b1_val_blind_sqi_gate.json`). The criteria were fixed in code before
the results were computed:
- G1: routed clean FAR ≤ clean-locked + 0.01 for all 6 architectures. **Pass.** Routed clean FAR is equal or
  0.001 lower everywhere.
- G2: routed macro sensitivity ≥ 0.93 at clean, 0 and -6 dB for all 6. **Pass.** The minimum is 0.947.
- G3: BiMamba-2 at -6 dB, routed FAR below clean-locked **and** seed SD not higher. **Pass.** FAR
  0.662 ± 0.107 → 0.544 ± 0.023, so the SD falls about 4.6×.
- G4 (informational): blind-routed -6 dB FAR within 0.02 of true-SNR routing. **Pass** for all 6. The largest gap
  is 0.014 (TCN).

**Reading.**
- **Most of the FAR reduction is a sensitivity correction, not new information.** At noise, clean-locked
  thresholds over-shoot the 95% target (BiMamba-2 0.973, TCN 0.977 at -6 dB) and pay for it in false alarms.
  Routing returns sensitivity to about 0.95 and recovers most of what the oracle true-SNR thresholds would give.
- **Effect by architecture** (clean-locked minus blind-routed FAR at -6 dB, from unrounded CSV values):
  - TCN: largest reduction, 0.120.
  - BiMamba-2: 0.118, together with the seed-variance collapse.
  - BiLSTM: 0.075.
  - S4D: 0.042.
  - ResNet18-1D: 0.039, unchanged at 0 dB.
  - Transformer-1D: 0.014, already near-calibrated.
- **Clean behaviour is preserved.** Clean SNR is estimated at 29.74 ± 1.12 dB, so clean ECGs keep the clean
  thresholds.
- **Ranking can change.** Under routing, BiMamba-2 at -6 dB (0.544) sits between ResNet18-1D (0.528) and S4D
  (0.547), no longer last. This is Fold-9 CV evidence only; the confirmatory test is E2/E3 on Georgia.
- **Frozen artifact.** `results/sqi/fold9_snr_thresholds.json` (SHA-256 `6ff17067957955f2b0b57b346b2b6d0d3cc57712e6560f2e36de59aab95931b4`) holds the full-Fold-9
  per-level thresholds for the 18 noise-aware runs. Phase 9B.2 uses it as-is.

## 3. Georgia G12EC harness and D-64 draft (9B.1.3, no download)

**`configs/external/georgia_snomed_map.yaml`**
- **Code provenance.** Codes, abbreviations and Dx names come from the official PhysioNet/CinC 2020
  `dx_mapping_scored.csv` (27 rows) and `dx_mapping_unscored.csv` (84 rows) in
  `physionetchallenges/evaluation-2020`. Two independent reads of those tables agreed on every abbreviation, code
  and Georgia count.
- **Hash gate.** `official_table_sha256` is deliberately `null`. The Phase 9B.2 harness refuses real data until the
  downloaded CSVs are re-verified byte-for-byte and the hash is filled in.
- **Superclass source.** Each superclass is taken from PTB-XL `scp_statements.csv` `diagnostic_class`, and tests
  enforce parity.
- **35 primary-map codes.**
  - MI: 4 codes (MI, anterior MI, acute MI, old MI).
  - STTC: 9 codes (anterior, inferior and lateral ischaemia, myocardial/acute/chronic ischaemia, NSSTTA, ST changes,
    prolonged QT).
  - CD: 15 codes (1st/2nd degree, Mobitz I and complete AV block, unspecified AVB, CRBBB = RBBB, IRBBB, LBBB, ILBBB,
    unspecified BBB, LAFB, LPFB, NSIVCB, WPW).
  - HYP: 7 codes (LVH, RVH, unspecified VH, LAE, left atrial hypertrophy, left atrial abnormality, right atrial
    hypertrophy).
- **Zero-mapped codes.** 16 codes are listed explicitly because their closest PTB-XL statement is form- or
  rhythm-only, or because they are axis statements. Examples: ST depression/elevation, T-wave abnormal/inversion,
  Q-wave, LPR, low voltage, LAD/RAD.
- **Rules.**
  - R1: PTB-XL diagnostic-statement parity.
  - R2: multi-label OR over a record's codes.
  - R3: NORM proxy = the code set is exactly {sinus rhythm}.
  - R4: records with no mapped class are excluded and counted.
  - R5: pre-specified broad-STTC sensitivity analysis.
  - R6: CRBBB = RBBB, following the Challenge's scoring note.

**Seal and harness**
- **`src/data/external_seal.py`** requires `--allow-external-eval` and a clean tree at a known commit. It writes
  exactly one line per session to `logs/external_eval_audit.log`, refuses the Fold-10 log as a target, and never
  opens it.
- **`experiments/eval_external_georgia.py`** pipeline:
  1. Read WFDB `.hea`/`.mat` and convert to mV.
  2. Reorder to the PTB-XL lead order.
  3. Exclude records shorter than 10 s; use the first 10 s of longer records.
  4. Resample 500 → 100 Hz with `resample_poly(1, 5)`.
  5. Z-score per record and lead after mixing.
  6. Add NSTDB **test**-partition noise at clean (as recorded), 0 and -6 dB.
  7. Evaluate the 36 core checkpoints zero-shot.

  It reports clean-locked FAR with per-class sensitivity, blind-routed FAR (noise-aware runs), Georgia oracle
  FAR@95%, AUROC, AUPRC, calibration α/β/ECE/mean P and prevalences. Outputs go only to `results/external/georgia/`.
  End to end it has been run only on synthetic WFDB records in a test.

**D-64 confirmatory families** (Georgia; α = 0.05; Holm within family; B = 2000 record-level bootstrap; G12EC has no
patient identifier, which is stated as a caveat):
- **E1.** Noise-aware vs clean-trained clean-locked FAR at -6 dB, all 6 architectures (6 one-sided tests).
- **E2.** BiMamba-2 NA vs ResNet18-1D NA at -6 dB: clean-locked FAR and macro AUROC (2 two-sided tests).
- **E3.** Blind-routed vs clean-locked FAR at -6 dB for BiMamba-2 NA, TCN NA and ResNet18-1D NA (3 two-sided tests),
  always reported with realised sensitivity.
- **E4.** Clean (as-recorded) preservation of blind routing, non-inferiority margin +0.02 FAR, 6 noise-aware
  architectures (6 one-sided tests).
- **Secondary or descriptive:** everything else.

**Frozen-artifact digests** (locked in `configs/external/phase9b_frozen_artifacts.yaml` in Phase 9B.1b and re-checked by the Georgia harness at launch):
- `results/sqi/blind_sqi_estimator.joblib`: `0e3e7a28f4a843ff1af8b93062ff8f2454114023d93d3b569c3bf70908821e9e` (equals `joblib_sha256` in `results/sqi/blind_sqi_estimator_meta.json`)
- `results/sqi/fold9_snr_thresholds.json`: `6ff17067957955f2b0b57b346b2b6d0d3cc57712e6560f2e36de59aab95931b4`

## 4. Tests and provenance

- `tests/test_phase9b_external.py` has 14 tests:
  - SQI features: finite, deterministic, invariant to scale (µV vs mV) and monotonic under added noise;
  - routing: interp vs nearest, clamping, true-level reproduction of the per-level thresholds, patient-disjoint
    folds;
  - training/Fold-9 data isolation;
  - resampling and lead order;
  - YAML schema and PTB-XL parity, and the label rules;
  - seal guard and CLI refusals;
  - end-to-end synthetic WFDB run;
  - Fold-10 audit log and record byte identity.
- Full suite: **242 passed, 0 skipped** (405 s) at `8afd1de` content.
- Git-ignored: `results/sqi/*.joblib`, `results/sqi/cache/` and `fold9_pred_snr.npz`. Tracked:
  `results/sqi/blind_sqi_estimator_meta.json`, `results/sqi/fold9_snr_thresholds.json` and the `phase9b1_*` tables.

## 5. Next (only after PI approval)

1. The PI reviews this gate and D-64.
2. Sign off D-64 and push the frozen protocol commit to public GitHub (timestamped).
3. Phase 9B.2: one G12EC download, `official_table_sha256` set, a single audited `--allow-external-eval` run, then
   E1-E4.

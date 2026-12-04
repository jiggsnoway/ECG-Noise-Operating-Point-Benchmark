# Phase 0C — Experimental Protocol

Status: draft for approval. No code yet. Companion files: `research_hypotheses.md`, `signal_processing_protocol.md`.

## 1. Task

- Multi-label classification of 5 PTB-XL diagnostic superclasses (NORM, MI, STTC, CD, HYP) from 10 s, 12-lead, 100 Hz ECG.
- Labels: superclass = 1 if any diagnostic statement mapping to it (via `scp_statements.csv`) has likelihood > 0 **[the likelihood threshold is a choice; Strodthoff 2021 convention to be confirmed in Phase 1 from their code]**. Records with no superclass are excluded (count reported).
- Split: `strat_fold` 1–8 train, 9 val, 10 test. Patient disjointness asserted by test.

## 2. Architectures

All models: input 12 × 1,000; output 5 logits; global average pooling head. Target budget **1–5 M parameters**, each model's size tuned within this band. Final parameter counts reported.

| ID | Model | Core design (to be tuned) |
|---|---|---|
| B1 | 1D-ResNet18 | 4 stages × 2 basic blocks, kernel 7/5/3, widths 64→512 (width multiplier tuned) |
| B2 | Bi-LSTM | Conv stem (stride 2), 2-layer bidirectional LSTM, hidden 128–256 |
| B3 | TCN | Dilated causal residual blocks (dilations 1…2^k), receptive field ≥ 5 s |
| B4 | 1D-Transformer | Conv patch embedding (patch 10–25 samples), 4–6 encoder layers, learned positional embedding |
| B5 | **S4D (proposed addition)** | Conv stem, 4 bidirectional S4D blocks — added because S4 is the published PTB-XL SSM reference (D-07) |
| R | Literature reference | xresnet1d101 or resnet1d_wang reproduced on clean data only, to show our pipeline matches the Strodthoff leaderboard (~0.93) |
| M | **Noise-Aware BiMamba** | Conv stem (stride 4 → L = 250), N bidirectional Mamba blocks (forward + time-reversed scans, outputs summed or concatenated), d_model 128–256, d_state 16, expand 2, RMSNorm, pre-norm residual |

"Noise-aware" describes training, not an architectural trick. If M gets any noise-specific module (e.g. a learned gating front-end), the same module must be offered to the best baseline as an ablation, or the comparison is not fair.

## 3. Training regimes (every architecture gets both)

| Regime | Description |
|---|---|
| Clean | Folds 1–8 as is. |
| Noise-aware | Each training sample corrupted with probability p (tuned, default 0.8) using train-partition NSTDB noise, random type/mixture, random SNR from [−6, 24] dB. |

Same optimiser family (AdamW), same LR schedule (one-cycle or cosine), same max epochs (e.g. 50), same early stopping on **Fold 9 macro-AUROC under the same regime's validation condition** (clean Fold 9 for clean regime; mixed-noise Fold 9 for noise-aware), same augmentation apart from noise.

## 4. Loss functions

| ID | Loss | Formula (per class c, label y, probability p) |
|---|---|---|
| L1 | BCE | −[y log p + (1−y) log(1−p)] |
| L2 | Asymmetric focal (FA-aware) | positives: −(1−p)^{γ₊} log p; negatives: −(p_m)^{γ₋} log(1−p_m), with p_m = max(p − m, 0). γ₋ > γ₊ weights hard negatives (would-be false alarms). Based on Ridnik et al. 2021 **[reference unverified this session]**. |

Hyperparameters γ₊ ∈ {0, 1}, γ₋ ∈ {1, 2, 4}, m ∈ {0, 0.05} tuned on Fold 9 only. Note: ASL as published *down-weights* easy negatives; to be "false-alarm-aware" we want **hard** negatives emphasised — the γ₋ term does that, the margin m discards very easy negatives. The exact parameterisation is fixed in Phase 1 and logged.

## 5. Hyperparameter tuning (equal budget)

- Optuna TPE, **same number of trials for every architecture** (default 20 per architecture per regime with BCE; loss hyperparameters tuned in a second stage with 10 trials).
- Objective: Fold 9 macro-AUROC (clean regime) / Fold 9 mixed-noise macro-AUROC (noise-aware regime). FPR@95 is **not** the tuning objective, to avoid overfitting the primary endpoint.
- Tuning uses 1 seed (15-epoch cosine trials); final configs then run with 3 seeds (42, 123, 456) — D-21 — using warmup + ReduceLROnPlateau (factor 0.5, patience 3, min_lr 1e-6), early stopping patience 9, max 40 epochs — D-38; max raised to 50 from Bi-LSTM onward — D-44 (all 18 earlier runs early-stopped at ≤ 37 epochs, so they are unaffected). Input = full 10 s window, single pass, no crops — D-39. HPO: 15-epoch trials, median pruning, equal trial budget, plus a 4-trial clean regularisation check — D-20.
- Fold 10 is never loaded by tuning code (enforced: the test loader requires an explicit `--unlock-test` flag and logs every unlock).

## 6. Experiment grid

| Factor | Levels |
|---|---|
| Architecture | B1, B2, B3, B4, B5, M = BiMamba-2 (6) — D-19 |
| Regime | clean, noise-aware (2) |
| Loss | BCE, FA-aware (2) |
| Seeds | 3 (42, 123, 456) — D-21 |
| **Total final runs** | **72** (+ R reference: 3 runs) |

Evaluation conditions per trained model (no retraining): clean; {bw, ma, em, mixed} × 6 SNRs = 25 conditions.

Ablations (on M and best baseline only, 3 seeds): held-out `em` training (H3); correlated noise ρ = 0.5 (E2); per-lead / QRS SNR (E3); band-pass preprocessing; unidirectional vs bidirectional Mamba; d_state ∈ {8, 16, 32}.

## 7. Metrics

### 7.1 Discrimination
- Macro-AUROC (5 classes) and per-class AUROC.
- Macro-AUPRC and per-class AUPRC (more informative for HYP, the rarest class).
- Macro-F1 at Fold-9-optimised per-class F1 thresholds (secondary; thresholds locked on Fold 9).

### 7.2 False-alarm metrics (primary endpoint family)

For each class c and seed:
1. On Fold 9 (condition: see threshold regimes below), compute τ_c = the **largest** threshold with sensitivity ≥ 0.95.
2. On Fold 10, at τ_c: **FPR@95_c = FP/(FP+TN)** = 1 − specificity; also report **achieved sensitivity** TP/(TP+FN) (drift from 0.95 is itself a result, H4).
3. **False-discovery proportion FDP_c = FP/(FP+TP)**, which depends on prevalence. This is the quantity closer to the ICU notion of "fraction of alarms that are false" (Drew 2014). We report it but warn that PTB-XL prevalence is not that of any monitoring population.

Macro-FPR@95 = mean over MI, STTC, CD, HYP (NORM excluded: a "NORM alarm" is not clinically meaningful; NORM reported separately). Also report a binary "any abnormality" alarm (abnormal vs NORM-only).

**Terminology:** in the manuscript use "FPR at 95% sensitivity" as the metric name; "false alarm" only as motivation. No claim of reduced alarm fatigue.

Threshold regimes:
- **T-clean (primary):** τ locked on clean Fold 9. Models a device calibrated once on clean data.
- **T-mixed:** τ locked on Fold 9 corrupted with val-partition mixed noise at all SNRs pooled.
- **Oracle (reference only):** specificity at exactly 95% sensitivity computed on Fold 10 itself. Clearly labelled, never used for claims.

### 7.3 Robustness summaries
- Metric vs SNR curves per noise type.
- Area under the macro-FPR@95-vs-SNR curve (trapezoid over the 6 levels).
- Relative degradation: (metric_clean − metric_SNR) / metric_clean.

### 7.4 Calibration
- ECE (15 bins) and Brier score per class, clean and noisy (supports interpreting threshold drift).

### 7.5 Efficiency (H6)
- Parameters (exact count).
- FLOPs/MACs: analytic count for the scan (fvcore/ptflops do not count custom scan ops), tool count for the rest; method stated.
- Latency: batch 1 and batch 32, FP32 and AMP-FP16, 50 warm-up + 500 timed iterations, `torch.cuda.synchronize()`, median and p95, GPU clocks noted. Measured on (a) local RTX 4050 Laptop (pure-PyTorch scan for M), (b) one Linux GPU with the official `mamba-ssm` kernel (Colab/Kaggle) for **all** models.
- Peak VRAM: `torch.cuda.max_memory_allocated()` for inference at batch 1/32 and for training at the chosen batch size.
- CPU latency at batch 1 (edge proxy), single thread and all threads.

## 8. Statistical analysis

- **Seeds:** 5 per configuration; report mean ± SD across seeds.
- **CIs:** patient-level bootstrap on Fold 10 (1,000 resamples — D-21). For each resample, compute the metric for each seed and average across seeds; report the 2.5/97.5 percentiles. Fold 10 has about one record per patient on average, but resampling at patient level handles repeats.
- **Paired comparisons:** same bootstrap resamples and same frozen noise for both models → distribution of the metric difference; two-sided p-value from the bootstrap; DeLong test as a secondary check for per-class AUROC.
- **Multiple comparisons:** Holm–Bonferroni across the 5 primary comparisons (M vs B1–B5) for H1. Secondary hypotheses each get their own Holm family. Everything else is labelled exploratory with unadjusted CIs only.
- **Seed-level check:** Wilcoxon signed-rank on per-seed metric differences (n = 5 has low power; reported for transparency).
- **Effect size:** absolute difference in FPR@95 with CI; a difference < 1 percentage point is reported as practically negligible regardless of p.

## 9. Leakage controls (summary; details in `reviewer_prevention_matrix.md`)

1. Patient-disjoint folds (asserted).
2. Time-disjoint NSTDB partitions with guard gaps (asserted, hashed).
3. Fold 10 locked behind `--unlock-test`; all thresholds, early stopping, tuning on Fold 9.
4. Frozen, hashed test noise shared by all models.
5. Per-record normalisation only; no dataset-level statistics from val/test.

## 10. Reporting

- Single source of truth: every run writes `results/runs/<run_id>/metrics.json` (+ predictions `.npz`). All tables and figures are generated by scripts from these files; no hand-typed numbers.
- Each run logs: git commit hash, config YAML (copied), seed, package versions (`pip freeze`), GPU name/driver, data hashes.
- TRIPOD+AI / CONSORT-AI style checklist where applicable (to choose in Phase 1).

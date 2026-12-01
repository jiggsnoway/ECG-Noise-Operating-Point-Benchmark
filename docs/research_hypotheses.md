# Research Hypotheses (pre-registration draft)

All hypotheses are tested on PTB-XL Fold 10 with frozen test noise, after all model, threshold and hyperparameter choices are locked on Folds 1–9. Mamba is a candidate, not an expected winner. A null result is reported as a result.

Notation: "noise-aware" = trained with on-the-fly NSTDB train-partition noise; "pathological classes" = MI, STTC, CD, HYP; FPR@95 = false-positive rate on test at the threshold that gave ≥95% sensitivity on Fold 9.

## Primary hypothesis

**H1 (architecture under matched noise-aware training).** Among noise-aware models trained with the same loss, tuning budget and seeds, BiMamba has a lower macro FPR@95 over pathological classes, averaged over SNR ∈ {−6, 0, 6, 12, 18, 24} dB with mixed noise, than the best baseline (chosen on Fold 9, not Fold 10).
- H1₀: no difference.
- Test: paired patient-level bootstrap of the difference (seed-averaged predictions), two-sided, α = 0.05 after Holm correction across the primary comparisons (BiMamba vs each baseline).
- Expected prior: literature (MSCA-Mamba, Al-Masud 2026, Bhatt 2026) suggests small or no clean-data advantage. H1 may well be rejected; this is fine.

## Secondary hypotheses

**H2 (non-inferiority on clean data).** Noise-aware BiMamba's clean macro-AUROC is non-inferior to the best clean-trained baseline, margin Δ = 0.01 (one-sided 95% bootstrap CI lower bound > −0.01).

**H3 (unseen noise type).** Trained with `bw` + `ma` only, BiMamba degrades less than baselines on `em` (held out), measured as the area under the macro-FPR@95-vs-SNR curve.

**H4 (threshold transfer / sensitivity drift).** For all architectures, thresholds locked on clean Fold 9 lose sensitivity on noisy Fold 10 (achieved sensitivity < 0.95), and noise-aware training reduces this drift. Architecture differences in drift are exploratory.

**H5 (loss).** False-alarm-aware asymmetric loss reduces FPR@95 compared to BCE without lowering macro-AUROC by more than 0.01, consistently across architectures (interaction architecture × loss reported, not claimed unless significant).

**H6 (efficiency).** At matched parameter budget, BiMamba's batch-1 latency is not worse than the 1D-Transformer's and its peak VRAM grows linearly with input length. Measured with the official CUDA kernel on Linux; pure-PyTorch numbers reported separately and labelled as not representative.

## Exploratory (no confirmatory claims)

- E1: Performance on Fold 10 records flagged by PTB-XL native quality columns vs unflagged (real-noise subgroup).
- E2: Spatially correlated noise (ρ = 0.5) vs independent electrode sources.
- E3: Per-lead and QRS-based SNR definitions vs the primary power definition.
- E4: Denoise-then-classify comparator.
- E5: 500 Hz check on one architecture pair.

## Decision rules fixed in advance

- If H1 is not supported, the paper is framed as a benchmark: "selective SSMs do not reduce false alarms under calibrated noise relative to tuned baselines", plus C1/C2/C4 contributions.
- If any clean baseline falls below 0.90 macro-AUROC on Fold 9, tuning is extended before any Fold 10 evaluation.

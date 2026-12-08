# Phase 7A report: deployment profiling, D-43 warmup sensitivity, 500 Hz feasibility, publication figures and tables

Date: 2026-12-08. Decision: D-61. Scope: no new Fold-10 access. Every number below is copied from a
script-generated table named in that section.

## 0. Integrity checks
- **Fold 10.** Not accessed. Phase 7A never calls `eval_test_fold10`, never passes `--allow-sealed-test` and never builds a test dataset.
  - `logs/test_unlock_audit.log` is byte-identical before, during and after Phase 7A: SHA-256 `318cb953…e200`, 1 line, unlock commit `94a5d69`.
  - The audit-log check is enforced by `tests/test_phase7a_sensitivity.py` and `tests/test_phase7_artifacts.py` (an autouse fixture compares bytes around every test).
- **Fold-10 figures and tables** read only the committed `results/tables/phase6_test_*.csv` and `phase7_*.csv`. No `results/runs/*` file was read or written by the generator; a test enforces this.
- **D-43 runs.**
  - Step-1 code, configs, tests and D-61 were committed first (`8df1a16`), with `git status --porcelain` empty at launch.
  - All 6 runs record commit `8df1a16` with `dirty: false`, exit 0 and the 7 run files. None has `test_preds.npz` or `test_metrics.json`.
  - No repo file was touched while they ran. Keep-awake was active; no standby stalls occurred (11.9–15.0 min per run).

## 1. Deployment profile (7A.1) — `results/tables/phase7_deployment_profile.{csv,md}`
Setup:
- Input `[B, 12, 1000]` (10 s at 100 Hz).
- Weights: `final_<model>_noise_aware_bce_s42/best.pt`.
- GPU: NVIDIA GeForce RTX 4050 Laptop GPU, bf16 autocast, CUDA events, 20 warm-up iterations excluded; latency is per ECG, median [IQR].
- CPU: AMD Ryzen 7 7735HS, fp32, 8 torch threads, batch 1.
- Training cost comes from the deterministic noise-aware finals.

| Model | Params | Ckpt (MB) | GPU b1 ms/ECG | GPU b64 ms/ECG | GPU b64 VRAM (MB) | CPU b1 ms/ECG | Train s/epoch | Train VRAM (GB) |
|---|---|---|---|---|---|---|---|---|
| ResNet18-1D | 2,466,005 | 9.46 | 5.38 [5.05–5.96] | 0.080 | 36.5 | 4.03 | 10.8 | 0.121 |
| TCN | 1,390,853 | 5.32 | 4.45 [4.06–5.25] | 0.298 | 76.3 | 10.41 | 22.5 | 0.356 |
| 1D-Transformer | 2,142,565 | 8.19 | 6.32 [5.90–7.33] | 0.208 | 67.8 | 5.96 | 14.1 | 0.367 |
| Bi-LSTM | 1,512,197 | 5.78 | 10.21 [9.89–10.80] | 0.262 | 250.4 | 9.91 | 27.1 | 0.901 |
| S4D | 1,575,173 | 6.41 | 14.53 [12.77–17.29] | 0.840 | 173.2 | 243.50 | 47.0 | 1.215 |
| BiMamba-2 | 1,621,045 | 6.21 | 31.37 [27.74–35.99] | 2.739 | 303.5 | 28.56 | 153.3 | 3.131 |

Observations:
- **BiMamba-2 is the slowest model in every GPU setting.**
  - Batch 1: 31.4 ms, 5.8× ResNet18-1D.
  - Batch 64: 2.74 ms/ECG, 34× ResNet18-1D.
  - Training: 153 s/epoch, 14× ResNet18-1D.
  - This reflects the pure-PyTorch SSD scan. The official fused `mamba-ssm` kernels are Linux-only (limitation 6), so it is a property of this implementation, not of selective SSMs in general.
- **S4D on CPU is an outlier** at 243.5 ms, about 60× ResNet18-1D. Profiled in Phase 7B (`results/tables/phase7_s4d_cpu_profile.md`): `aten::exp` takes 87.5 % of self CPU time, from regenerating the SSM convolution kernel (complex exponential over the Vandermonde grid) on every forward pass.
- **Batch-1 GPU latency is launch-bound for the small convolutional models.** TCN (4.45 ms) is faster than ResNet18-1D (5.38 ms) at batch 1 but 3.7× slower per ECG at batch 64.
- **All six models fit easily on a 6 GB laptop GPU for inference**, with ≤ 304 MB peak at batch 64.

## 2. D-43 warmup sensitivity (7A.2) — `results/tables/phase7_val_transformer_warmup.{csv,md}`
Design:
- Model and regime: 1D-Transformer, noise-aware.
- Configs: the frozen tuned config with only `optim.warmup_epochs` changed, 3 → 5 → 8.
- Seeds: 42/123/456, deterministic, max 40 epochs.
- Evaluation: Fold 9 only, clean_fold9 thresholds; mean ± SD over seeds.
- Comparison: warmup 3 is the frozen finals.

| Warmup | clean AUROC | 0 dB AUROC | −6 dB AUROC | clean FAR | 0 dB FAR | −6 dB FAR | best epoch |
|---|---|---|---|---|---|---|---|
| 3 (finals) | 0.904 ± 0.003 | 0.884 ± 0.002 | 0.850 ± 0.003 | 0.414 ± 0.006 | 0.505 ± 0.018 | 0.627 ± 0.015 | 23.3 ± 5.7 |
| 5 | 0.902 ± 0.001 | 0.884 ± 0.001 | 0.856 ± 0.003 | 0.433 ± 0.008 | 0.502 ± 0.020 | 0.603 ± 0.055 | 17.7 ± 3.1 |
| 8 | 0.903 ± 0.001 | 0.883 ± 0.001 | 0.853 ± 0.006 | 0.437 ± 0.005 | 0.531 ± 0.009 | 0.665 ± 0.005 | 20.0 ± 2.6 |

Calibration:

| Warmup | clean β | clean ECE | −6 dB β | −6 dB ECE |
|---|---|---|---|---|
| 3 | 0.774 ± 0.067 | 0.035 ± 0.004 | 0.929 ± 0.089 | 0.035 ± 0.001 |
| 5 | 0.819 ± 0.011 | 0.034 ± 0.002 | 0.965 ± 0.037 | 0.040 ± 0.019 |
| 8 | 0.766 ± 0.078 | 0.037 ± 0.012 | 0.903 ± 0.077 | 0.033 ± 0.011 |

Per-class sensitivity at −6 dB (D-40):

| Warmup | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|
| 3 | 0.965 | 0.956 | 0.958 | 0.935 | 0.963 |
| 5 | 0.961 | 0.939 | 0.954 | 0.954 | 0.954 |
| 8 | 0.957 | 0.976 | 0.968 | 0.962 | 0.964 |

Interpretation (descriptive, n = 3 seeds per arm, no test):
- **AUROC barely moves.** Across warmups, clean, 0 dB and −6 dB AUROC shift by at most 0.006. That is within about 1–2 seed SDs, so a longer warmup does not change discrimination.
- **−6 dB FAR does not move in one direction.**
  - Warmup 5 has a lower mean (0.603), but its SD is 0.055. One seed (s123, 0.540) drives the drop; the other two give 0.638 and 0.631.
  - Warmup 8 is higher (0.665 ± 0.005).
  - Clean FAR is 0.02 higher for both longer warmups.
- **Warmup 3 was not truncating training.** Best epochs come well after the warmup ends in every arm.
- **Conclusion:** the shared HPO cap of 3 warmup epochs (D-43) did not disadvantage the 1D-Transformer. The frozen finals and all Phase 6 results stand, and the equal-treatment protocol needs no change.
- **Caveat:** these are Fold-9 numbers; the sensitivity runs were never evaluated on Fold 10.

## 3. 500 Hz feasibility (7A.3) — `results/tables/phase7_500hz_probe.{csv,md}`
- **Data:** PTB-XL `records500/` is **not on disk**; only `records100/` was downloaded.
- **Probe method:** synthetic bf16 forward + backward + AdamW on random input; GPU compute only; CPU-side noise synthesis and filtering at 5× length are excluded.

| Model | L | Batch | Step (s) | Peak VRAM (GB) | Projected epoch, GPU only (min) |
|---|---|---|---|---|---|
| ResNet18-1D | 1000 | 64 | 0.028 | 0.12 | 0.1 |
| ResNet18-1D | 5000 | 64 | 0.055 | 0.35 | 0.2 |
| BiMamba-2 | 1000 | 64 | 0.525 | 3.14 | 2.3 |
| BiMamba-2 | 5000 | 64 | OOM | | |
| BiMamba-2 | 5000 | 32 | 4.331 | 7.60 | 38.4 (spills past 6 GB dedicated VRAM into shared RAM) |
| BiMamba-2 | 5000 | 16 | 0.712 | 3.83 | 12.6 |

**Recommendation for Phase 7B: No-Go for a full 500 Hz arm.**
1. **BiMamba-2 cannot keep the protocol batch of 64 at L = 5000 on this GPU.** Batch 64 runs out of memory and batch 32 spills to shared RAM. Batch 16 changes the optimisation (4× the steps, different noise per step), which breaks equal treatment (locked protocol, rule 7).
2. **Even at batch 16 the cost is high.** Training is about 12.6 min/epoch on GPU alone, 5.5× the 100 Hz cost, before the 5× heavier CPU noise pipeline. That is roughly 7–10 h per BiMamba-2 run, against about 2 h now.
3. **It would require new data and preprocessing.** That means a ~2+ GB download, rebuilt caches, NSTDB resampling to 500 Hz (the noise bank is 360 Hz → 100 Hz today) and new HPO under the locked protocol. In effect it is a second study.
- **Report the 100 Hz EMG band limit as a limitation** (limitation 2). A ResNet18-1D-only check (0.2 min/epoch GPU at L = 5000) is cheap and could be run at PI discretion as a descriptive appendix. It would need its own decision-log entry and would not be part of the architecture comparison.

## 4. Publication figures and LaTeX tables (7A.4) — `experiments/generate_phase7_artifacts.py`
Format:
- Figures: matplotlib, Okabe-Ito palette with per-model marker shapes as secondary encoding, `.pdf` (fonts embedded) plus 300 DPI `.png`, in `results/figures/`.
- Tables: booktabs, in `results/tables/latex/`.
- Every value is read from the committed CSVs, and `tests/test_phase7_artifacts.py` regenerates the `.tex` files and requires byte identity.

| File | Content | Source tables |
|---|---|---|
| `fig1_snr_degradation` | 2×2: macro-AUROC (top) and macro FAR@95 (bottom), clean-trained vs noise-aware, ± seed SD bands | `phase6_test_diag_sensitivity`, `phase6_test_diag_oracle` |
| `fig2_threshold_shift_and_sensitivity` | (a) −6 dB frozen clean-Fold-9 vs oracle FAR dumbbells, 12 arms; (b) per-class sensitivity heatmap at −6 dB | `phase6_test_diag_oracle`, `phase6_test_diag_sensitivity` |
| `fig3_single_noise_and_calibration` | (a) bw/ma/em −6 dB FAR (noise-aware); (b) ECE and (c) slope across SNR; (d) FA upward probability shift (mean P vs prevalence 0.259, α annotated) | `phase6_test_6models`, `phase6_test_diag_calibration` |
| `fig4_pareto_efficiency` | −6 dB FAR and −6 dB AUROC vs GPU batch-1 latency (log), marker area ∝ params, Pareto front | `phase6_test_6models`, `phase7_deployment_profile` |
| `fig5_confirmatory_forest` | all 17 D-60 contrasts: FAR panel and AUROC panel (zero line, −0.01 NI margin, one-sided arrows; filled = Holm rejection) | `phase6_test_confirmatory` |
| `tab1_confirmatory_d60.tex` | 17 confirmatory contrasts: Δ, 95% CI, Holm p, decision | `phase6_test_confirmatory` |
| `tab2_fold10_6models.tex` | 6 models × 2 regimes: AUROC (clean, −6), FAR (clean, 0, −6, SNR-avg), per-class sensitivity at −6 dB | `phase6_test_6models` |
| `tab3_ablations_and_oracle.tex` | (A) FA vs BCE (F4); (B) band-pass training (X5); (C) frozen / mixed-SNR / oracle FAR at −6 dB | `phase6_test_confirmatory`, `_exploratory`, `_diag_oracle` |
| `tab4_deployment_profile.tex` | the profile in section 1 | `phase7_deployment_profile` (+ `_meta.json`) |

Notes:
- **fig1 AUROC panels have three conditions.** The committed Phase 6B tables store Fold-10 macro-AUROC only at clean, 0 dB and −6 dB (FAR is stored at every SNR). Guardrail 2 limits reads to those CSVs, so the AUROC panels plot those three conditions, and the axis label says so. Filling in the full grid would mean reading `results/runs/final_*/test_metrics.json` read-only, with no new inference. That needs PI approval.
- **fig2a shows threshold-shift error directly.** The frozen marker sits right of the oracle marker for most arms, which is false alarms in excess of the oracle. S4D clean is the exception: its frozen FAR (0.715) is below its oracle FAR (0.835) because its frozen thresholds miss the sensitivity target (HYP sensitivity 0.57, NORM 0.40 at −6 dB). The heatmap in panel (b) shows the same miss. FAR is therefore always read next to per-class sensitivity (D-40).
- **fig4 Pareto front (noise-aware, Fold 10).**
  - On −6 dB FAR vs latency, the front is TCN → ResNet18-1D; the other four models are dominated.
  - On −6 dB AUROC, TCN dominates alone: it is both the fastest model and the one with the highest −6 dB AUROC.

## 5. Verification (7A.5)
- **New test file** `tests/test_phase7_artifacts.py` checks:
  - figures: 5 PDF + 300 DPI PNG;
  - LaTeX: 4 files, booktabs structure, no NaN/None/inf tokens, byte-identical regeneration;
  - tab1 Δ matches the CSV; tab4 matches the profile;
  - the generator reads no Fold-10 run files;
  - the profile covers 6 architectures with positive timings;
  - warmup table: round trip, one commit, `dirty: false`, no test files in the sensitivity runs;
  - the audit log is byte-identical.
- **Full suite:** 210 passed, 0 skipped (9 min 27 s), run after all Phase 7A artifacts were generated.

## 6. Files
- Code:
  - `experiments/profile_deployment.py`
  - `experiments/probe_500hz.py`
  - `experiments/run_sensitivity.py`
  - `experiments/phase7_warmup_table.py`
  - `experiments/generate_phase7_artifacts.py`
- Configs: `configs/ablations/transformer1d_noise_aware_w{5,8}.yaml`.
- Tests:
  - `tests/test_phase7a_sensitivity.py`
  - `tests/test_phase7_artifacts.py`
- Tables:
  - `results/tables/phase7_deployment_profile.*`
  - `results/tables/phase7_500hz_probe.*`
  - `results/tables/phase7_val_transformer_warmup.*`
  - `results/tables/latex/*.tex`
- Figures: `results/figures/fig{1..5}_*.{pdf,png}`.
- Runs (git-ignored): `results/runs/sensitivity_transformer_noise_aware_w{5,8}_s{42,123,456}`.

## 7. Open items for the PI
1. Approve Phase 7A.
2. Decide on Phase 7B 500 Hz. The recommendation is **No-Go**, with an optional descriptive ResNet18-1D-only check.
3. Optional: allow fig1 to read `test_metrics.json` read-only for the full-grid AUROC.

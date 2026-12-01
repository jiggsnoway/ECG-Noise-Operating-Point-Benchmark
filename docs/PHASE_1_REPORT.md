# Phase 1 Report — Environment, Data Ingestion, Leak-Free Noise Pipeline

**Date:** 2026-12-01 · **Status:** complete, stopped at gate. No multi-epoch training was run.

## 1A. Environment
- Git 2.56.1 (installed via winget, user scope); repository initialised on `main`.
- `.venv` (Python 3.12.10, project-local; global Python untouched). PyTorch **2.11.0+cu128**, CUDA available, device **NVIDIA GeForce RTX 4050 Laptop GPU**, 6.0 GB total / 4.95 GB free at check time (background apps hold ~1 GB). bf16 supported.
- Pinned versions: `requirements.lock.txt` (wfdb 5.14.0, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, scikit-learn 1.9.1, einops 0.8.2, pytest 9.2.0, …).

## 1B. Data
- PTB-XL v1.0.3: 43,602 files (CSVs + `records100`) checked against `SHA256SUMS.txt`, **0 mismatches**. NSTDB `bw/ma/em`: 6 files, **0 mismatches**.
- 21,799 records, 18,869 patients; superclass counts NORM 9,514 / MI 5,469 / STTC 5,235 / CD 4,898 / HYP 2,649 — **identical to the PhysioNet page**. 411 records have no superclass → labelled splits 17,084 / 2,146 / 2,158.
- Patient overlap across folds 1–8 / 9 / 10: **0 / 0 / 0**.
- Label rule verified against the official `example_physionet.py` (likelihood ignored).
- Quality columns resolved: free-text lead lists (partly German). **Fold 10 (labelled, n = 2,158): static_noise 307, burst_noise 38, baseline_drift 231, electrodes_problems 2; any flag 513 (23.8%).** Details: `dataset_feasibility_report.md` §4.

## 1C. Noise pipeline and tests
- `src/data/noise_injector.py`: 70/15/15 temporal split with 30 s guards at 360 Hz **before** resampling (train [0, 455,000), val [465,800, 552,500), test [563,300, 650,000)); per-partition `resample_poly(5, 18)` with Kaiser β = 5; 1 s edge trim; 9-electrode projection; single-gain 12-lead SNR; sha256-seeded eval noise.
- `src/data/dataset.py`: `PTBXLNoiseDataset` (per-record per-lead z-score after mixing; split↔noise-partition pairing enforced).
- `pytest`: **64 passed, 0 failed, 0 skipped** (`logs/pytest_phase1.log`), including patient disjointness, partition disjointness and guards, Einthoven/Goldberger < 1e-5 (ρ = 0 and 0.5, all noise types), realised SNR within 0.01 dB on synthetic and real PTB-XL signals for all 6 levels × 4 noise types, deterministic eval noise, ≥ 40 dB suppression of a 70 Hz tone by the resampler, and scan-equivalence tests.

## 1D. Figures and timing
- `results/figures/phase1_noise_sanity.png`, `results/figures/phase1_distributions.png`.
- Per-model timing/VRAM: `computational_feasibility.md` §6.

## Anomalies and findings
1. **BiMamba-1 in pure PyTorch is not feasible locally:** ≈ 2,393 s/epoch (batch 16); batch 64 exceeds 6 GB and spilled into shared RAM (first attempt stopped after > 30 min). **Proposal D-19: use BiMamba-2 (SSD)** — 138 s/epoch, 3.15 GB at batch 64.
2. **Per-lead effective SNR is uneven** under the single-gain definition: limb leads 3–6 dB below nominal, V2–V5 2–4 dB above (`signal_processing_protocol.md` §3.4). Physically plausible; must be reported. Makes the per-lead SNR sensitivity analysis important.
3. **50 Hz notch is impossible at 100 Hz** (Nyquist). The 100 Hz filter check is band-pass only; notch only in the 500 Hz check (D-16).
4. NSTDB headers list gain 0, but `wfdb` reports 200 adu/mV (the WFDB default). The pipeline uses raw ADC values, so there is no effect.
5. Windows DataLoader worker start-up costs 10–65 s per loader. Use persistent workers. A process exit code 9 after results were written came from worker teardown; Phase 2 will close loaders explicitly.
6. S4D (70 s/epoch) and BiMamba-2 (138 s/epoch) dominate compute (~80%).

## Proposed adjustments before Phase 2
- D-19 (BiMamba-2 as the Mamba arm) and D-20 (tuning-budget reduction) → projected ≈ 150–160 GPU-h instead of ≈ 234.

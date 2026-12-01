# Phase 0 Final Report

**Project:** Noise-stress and false-alarm-rate-controlled multi-label ECG classification with selective state space models
**Date:** 2026-12-01 · **Status:** Phase 0 complete, waiting for approval before Phase 1
**Supporting documents (all in `docs/`):** literature_review · research_gap_analysis · dataset_feasibility_report · signal_processing_protocol · research_hypotheses · experimental_protocol · computational_feasibility · project_structure · reviewer_prevention_matrix · decision_log

---

## A. Research problem assessment

The question — does a selective SSM keep false positives low at a fixed 95% sensitivity when 12-lead ECGs are corrupted by calibrated motion/muscle/baseline noise, compared with equally trained baselines? — is clinically motivated, measurable, and testable with open data.

Two weaknesses in the original framing:
1. **"Mamba as the proposed method" is a weak bet.** Recent peer-reviewed and preprint evidence shows Mamba matching, not beating, tuned CNNs, RNNs and S4 on clean PTB-XL. A paper that depends on Mamba winning has a high chance of a null headline.
2. **"False Alarm Rate" is ambiguous.** In ICU literature it means the share of alarms that are false (≈ 1 − PPV). FPR at fixed sensitivity is a different quantity. Both must be defined and reported.

Recommended reframing (D-11): a rigorous **benchmark** of whether selective SSMs reduce false positives at high sensitivity under calibrated noise, with Mamba as one candidate. This framing holds whatever the result.

## B. Verified literature summary

(Details and verification tags in `literature_review.md`.)

- **Clean PTB-XL ceiling:** CNNs ~0.93 macro-AUC on superclasses (Strodthoff et al., IEEE JBHI 2021: resnet1d_wang 0.930, xresnet1d101 0.928).
- **SSMs:** S4 reaches 0.9417 on 71 PTB-XL statements (Mehari & Strodthoff, ML4H 2022) and 0.941 in an ICLR 2026 benchmark (Al-Masud et al.). 100 Hz is as good as 500 Hz at 2.5 s input.
- **Mamba on ECG:** ECGMamba (arXiv 2024, PTB-XL AUC 0.9167); ECG-Mamba (IEEE JTEHM 2025, CinC 2021 AUROC 0.9643, says the model "exhibits sensitivity to noise" without testing it); ECG-Mamba-V2 (Front. Comput. Sci. 2026); MSCA-Mamba (Diagnostics 2026: parameter-matched Conv1D/GRU/LSTM scored higher). Two 2026 preprints (Bhatt; Mert) show no clear Mamba advantage.
- **Noise stress:** NSTDB (Moody et al. 1984) is the standard noise source. PTB-XL + NSTDB has been used for anomaly filtering (Ibrahim et al. 2025, `em` only), super-resolution (MSECG 2024) and a single-lead AF stress test with the same SNR grid and a temporal noise split (Menneni, code repository). DR-net-Mamba (arXiv 2026) reports Mamba gains at low SNR for **denoising**.
- **False alarms:** 88.8% of annotated ICU arrhythmia alarms were false (Drew et al., PLoS ONE 2014); PhysioNet/CinC 2015 penalised missed true alarms 5× (Clifford et al.). Specificity at fixed sensitivity with an SSM appears in Wang et al., Physiol. Meas. 2026 (rhythm, not 12-lead diagnosis).
- **Unverified:** BSPC 2026 Mamba-CNN paper (HTTP 403), Mamba's COLM venue, the medRxiv version of the Menneni study, and standard method references cited from memory.

## C. Evidence for the research gap

In the sources read, no study combines **(1)** 12-lead multi-label diagnosis, **(2)** graded calibrated NSTDB noise with a leak-free noise split, **(3)** FPR at fixed high sensitivity with thresholds locked on validation, and **(4)** SSM vs tuned baselines under matched noise-aware training. Also not found: a lead-consistent mapping of 2-channel noise to 12 leads, measurement of threshold drift under noise, or use of PTB-XL's native quality flags as a real-noise check.

Novelty threats: the Menneni repository (same SNR grid, temporal split; single-lead AF) and DR-net-Mamba (low-SNR Mamba advantage in denoising). Both must be cited and positioned against. "Search did not find X" is not proof of absence; a final search refresh is planned before submission.

## D. Dataset, noise mapping and licensing

| | PTB-XL v1.0.3 | NSTDB v1.0.0 |
|---|---|---|
| Content | 21,799 × 10 s 12-lead, 18,869 patients | `bw`, `ma`, `em`: 2 channels each, 360 Hz, 650,000 samples (1,805.56 s) |
| Labels / split | 5 superclasses (NORM 9,514; MI 5,469; STTC 5,235; CD 4,898; HYP 2,649); `strat_fold` 1–8/9/10 | Noise only; headers have gain 0 (uncalibrated) |
| Licence | CC BY 4.0, open | ODC-By 1.0, open |
| Size | 3.0 GB (ZIP 1.7 GB) | 67.6 MB |

Protocol decisions (`signal_processing_protocol.md`):
- **Resampling:** polyphase 5/18 (360 → 100 Hz), Kaiser FIR with 50 Hz cutoff, applied per partition.
- **Noise split:** contiguous 70/15/15 time blocks with 30 s guard gaps, both channels cut together; train/val/test noise paired with folds 1–8 / 9 / 10.
- **12-lead mapping:** 9 independent electrode-level noise sources (RA, LA, LL, V1–V6) projected through the lead definitions, so III = II − I and aVR + aVL + aVF = 0 hold exactly for the noise. Correlated variant (ρ = 0.5) as a sensitivity analysis.
- **SNR:** SNR_dB = 10·log10(P_x / (a²·P_n)), with power summed over all 12 leads and one gain `a` per record. Per-lead and QRS-based definitions as sensitivity analyses. Our dB values are harsher than `nst` dB values and must not be compared with them.
- **100 Hz** is adequate per the literature but removes EMG energy above 50 Hz, which makes the MA test milder. Stated as a limitation; optional 500 Hz check.

## E. Computational feasibility

Measured: RTX 4050 Laptop 6 GB (driver 582.05, CUDA 13.0 capable), 15.2 GB RAM, 16-thread Ryzen 7 7735HS, 189 GB free, Python 3.12.10. **Not installed:** PyTorch, CUDA toolkit, MSVC, WSL, **git**.

`mamba-ssm` 2.3.2.post1 ships only as source and lists Linux as the OS requirement. Native Windows build is not realistic; community wheels are rejected as unverified binaries. Mitigation:
1. Pure-PyTorch chunked selective scan for local development and training.
2. Official kernels on Colab/Kaggle for an equivalence test and for all latency claims.
3. WSL2 as an optional local route (your decision).

A naive scan at L = 1,000 would need ~8 GB of activations, so the Mamba model uses a stride-4 stem (L = 250, ~2 GB at batch 64). The same option is offered to the other sequence models.

Estimated budget: **100–320 GPU-hours** for 120 final runs plus tuning (estimates, to be replaced by measured epoch times in week 1 of Phase 1).

## F. Methodology and evaluation protocol

- **Models:** 1D-ResNet18, Bi-LSTM, TCN, 1D-Transformer, **S4D (proposed addition)**, BiMamba; plus a clean-only reproduction of a Strodthoff 2021 model as a pipeline check. 1–5 M parameters each.
- **Grid:** 6 architectures × {clean, noise-aware} × {BCE, false-alarm-aware asymmetric focal} × 5 seeds = 120 runs. Evaluated on clean data plus {bw, ma, em, mixed} × 6 SNRs, using frozen, hashed test noise shared by all models.
- **Tuning:** Optuna with an equal trial budget per architecture, objective Fold 9 macro-AUROC. Fold 10 locked behind an audited `--unlock-test` flag.
- **Primary endpoint (H1):** macro FPR@95% sensitivity over MI/STTC/CD/HYP, thresholds locked on clean Fold 9. Also reported: achieved test sensitivity (drift), false-discovery proportion, macro-AUROC/AUPRC/F1, calibration, latency at batch 1 and 32, peak VRAM, parameters, FLOPs.
- **Statistics:** 5 seeds; patient-level paired bootstrap (2,000 resamples) for CIs and differences; DeLong as a secondary check; Holm correction within pre-registered families; non-inferiority margin 0.01 AUROC for H2.
- **Real-noise check:** Fold 10 subgroup flagged by PTB-XL's own quality columns.

## G. Remaining risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Mamba shows no advantage (H1 null) | High | Medium under benchmark framing; high under "Mamba wins" framing | Adopt D-11 framing; null result is a contribution |
| Synthetic noise judged unrealistic | Medium | High | Electrode projection, correlated variant, native-noise subgroup; ideally add an external real noisy 12-lead set later |
| Small NSTDB pool (~240 s test noise per channel and type) | Certain | Medium | Report it; frozen realisations; bootstrap over records; consider block-interleaved split |
| Noise non-stationarity across the 30 min | Medium | Medium | Partition PSD/RMS comparison; D-02 revisit |
| Pure-PyTorch scan bugs or slowness | Medium | High | Equivalence test vs official kernel; chunked scan; cloud fallback |
| Compute overrun on a laptop GPU (thermal throttling) | Medium | Medium | Measure early; shrink seeds/trials per pre-stated rule |
| FPR@95 thresholds unstable for HYP (few positives in Fold 9) | Medium | Medium | Report threshold CIs via bootstrap on Fold 9; T-mixed regime |
| PTB-XL quality-column encoding unclear | Low | Low | Inspect at download |
| 100 Hz understates muscle artifact | Certain | Medium | State; optional 500 Hz check |
| Overlap with Menneni repository / DR-net-Mamba | Medium | Medium | Cite and position explicitly |

## H. Recommendation: **CONDITIONAL GO**

The study is feasible, leak-free by design, and fills a gap documented in the sources read. Conditions:

1. **Approve the benchmark reframing (D-11).** Mamba is a candidate; the protocol, operating-point and drift findings carry the paper.
2. **Approve adding S4D (D-07).** Without it, the SSM comparison is incomplete.
3. **Accept the Mamba implementation strategy (D-09/D-10):** pure-PyTorch locally, official kernels on Linux cloud for equivalence and latency.
4. **Install git + a project venv** at the start of Phase 1 (D-14).
5. **Measure real epoch times in week 1** and resize the grid by the pre-stated rule if needed.

A NO-GO would be warranted only if you require the paper to show Mamba superiority to be worth doing. The evidence does not support betting on that.

## I. Next steps for Phase 1 (after approval)

1. Initialise git; create `.venv`; install pinned PyTorch (CUDA 12.x wheel), wfdb, optuna, pytest; record `pip freeze`.
2. Create the repository skeleton (`project_structure.md`).
3. Download PTB-XL v1.0.3 (`records100` + CSVs) and NSTDB; verify SHA256SUMS.
4. Inspect quality-column encodings; recompute superclass counts and the number of label-less records; reproduce the Strodthoff label mapping (D-13).
5. Implement and unit-test: splits, NSTDB partitions, resampling, electrode projection, SNR mixer, frozen test-noise generator.
6. Implement metrics (FPR@Sens with Fold-9 locking, FDP, bootstrap) with tests against sklearn.
7. Implement the pure-PyTorch selective scan; run the equivalence test on Colab against `mamba-ssm`.
8. Benchmark one epoch per architecture locally; update `computational_feasibility.md` with measured numbers.
9. Reproduce a Strodthoff 2021 clean baseline (target ~0.92–0.93 macro-AUROC on Fold 9) as a pipeline check.

## Unresolved questions for you

1. Approve D-11 (benchmark framing) and D-07 (add S4D)?
2. Should we install WSL2 for local official Mamba kernels, or rely on Colab/Kaggle?
3. Is the optional 500 Hz check and the denoise-then-classify comparator (E4) in scope, given the compute budget?
4. Target journal priority (JBHI vs TBME vs BSPC)? This affects how much edge/latency work is required.

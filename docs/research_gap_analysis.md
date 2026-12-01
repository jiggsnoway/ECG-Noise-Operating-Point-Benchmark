# Research Gap Analysis

Compiled 2026-12-01. Based only on sources in `literature_review.md`; "not found" means not found in the sources read, not proven absent.

## 1. What is already solved (or well established)

| Claim | Evidence |
|---|---|
| CNNs reach ~0.92–0.93 macro-AUROC on PTB-XL superclasses with the official folds. | Strodthoff 2021 leaderboard (resnet1d_wang 0.930, xresnet1d101 0.928). |
| SSMs (S4) are state of the art or near it on PTB-XL clean classification. | Mehari & Strodthoff 2022/2023 (0.9417 on 71 statements); Al-Masud 2026 (S4 0.941). |
| 100 Hz is enough for PTB-XL statement classification. | Mehari & Strodthoff 2022: no evidence for 500 Hz over 100 Hz. |
| Mamba/BiMamba can be applied to 12-lead ECG with competitive accuracy. | ECGMamba 2024 (0.9167), ECG-Mamba 2025 JTEHM, ECG-Mamba-V2 2026, MSCA-Mamba 2026. |
| Mamba does **not** clearly beat tuned CNN/RNN/S4 on clean data. | MSCA-Mamba (matched Conv1D/GRU/LSTM higher AUROC); Bhatt 2026; Al-Masud 2026; ECGMamba below 2021 CNNs. |
| NSTDB noise injection into PTB-XL is an accepted technique. | Ibrahim 2025 (em via nst), MSECG 2024, Menneni repo. |
| Specificity at fixed sensitivity is an accepted, peer-reviewed metric. | Wang et al. 2026 Physiol Meas (AF specificity at sens 0.9). |
| ICU false alarms are dominated by artifact and poor signal quality. | Drew 2014 (88.8% false), Clifford 2015/2016. |

## 2. What remains open (in the sources read)

1. **No multi-label 12-lead study found that measures false-alarm rate at fixed high sensitivity under graded, calibrated physiological noise.** Mamba-ECG papers report clean AUROC/F1 only. Noise papers are single-lead (Menneni), single noise type (Ibrahim, `em`), or not classification (MSECG, DR-net-Mamba).
2. **Mamba's noise sensitivity is asserted but unquantified.** ECG-Mamba (JTEHM 2025) says the model "exhibits sensitivity to noise" without a controlled experiment.
3. **No standard for mapping 2-channel NSTDB noise onto 12 leads.** None of the papers read describe how cross-lead noise consistency was handled.
4. **Threshold transfer under noise is not studied.** Fixed-sensitivity thresholds locked on clean validation data may lose sensitivity under noise. No source read measures this "sensitivity drift".
5. **Noise-segment leakage is rarely addressed.** Only the Menneni repo states a temporal split of NSTDB.
6. **PTB-XL's native signal-quality flags are unused as a real-noise check** in the classification papers read.
7. **Edge latency/VRAM for 12-lead SSM classifiers** is reported only sparsely (MSCA-Mamba on an L4 data-centre GPU).

## 3. Our exact contribution (proposed, revised)

The defensible contribution is a **benchmark and methodology**, with Mamba as one candidate:

- **C1 — Protocol.** A leak-free, reproducible noise-stress benchmark for 12-lead multi-label ECG: patient-disjoint PTB-XL folds; time-disjoint NSTDB noise partitions with guard gaps; electrode-level noise projection that keeps Einthoven/Goldberger lead relations; one stated SNR definition.
- **C2 — Clinical operating-point metrics.** FPR@95% sensitivity with thresholds locked on Fold 9, plus **sensitivity drift** on noisy test data and prevalence-dependent false-discovery proportion. These are reported per class and per SNR.
- **C3 — Fair architecture comparison.** Five or six architectures (1D-ResNet18, Bi-LSTM, TCN, 1D-Transformer, S4D [proposed addition], BiMamba), each trained clean and noise-aware, with the same tuning budget, losses and seeds.
- **C4 — Real-noise check.** Subgroup analysis on Fold 10 records flagged by PTB-XL's own `static_noise` / `burst_noise` / `baseline_drift` / `electrodes_problems` columns.
- **C5 — Efficiency.** Latency (batch 1 and 32), peak VRAM, parameters and analytic FLOPs on one stated GPU, with the Mamba implementation (pure-PyTorch vs CUDA kernel) named.

C1, C2, C4 stand even if Mamba does not win. That is the point of framing it this way.

## 4. Novelty threats

| Threat | Severity | Response |
|---|---|---|
| Menneni repo uses the same SNR grid and a temporal noise split. | Medium | Cite it. Our differences: 12-lead, multi-label, lead-consistent mapping, SSMs, FPR@Sens with locked thresholds, native-noise subgroup. |
| DR-net-Mamba already shows Mamba helps at low SNR (denoising). | Medium | Add a "denoise-then-classify" comparator or discuss explicitly (D-08). |
| "Noise augmentation improves robustness" is well known. | High if it is the headline | Not our headline. Our questions are whether the **architecture** matters once training is matched, and whether operating points survive noise. |
| Asymmetric/focal losses are standard. | Medium | Treat the loss as an ablation factor, not a contribution. |

## 5. What would make the work insufficient for a Q1 journal

1. Framing Mamba as the winner when the confidence intervals overlap with the best baseline.
2. Synthetic NSTDB noise as the only evidence, with no real-noise check (C4 is the minimum; an external noisy dataset would be stronger).
3. Fewer than 3 seeds, no CIs, or no correction for multiple comparisons.
4. Baselines below the published clean range (~0.92 macro-AUROC on superclasses) — reviewers will call them under-tuned.
5. Leaving out S4/S4D, given published S4 results on PTB-XL.
6. Edge claims without on-device or at least batch-1 latency measured with a fused kernel, or latency measured with a pure-PyTorch scan and presented as representative of Mamba.
7. Thresholds or early stopping chosen using Fold 10.
8. Calling FPR@95%Sens a reduction in "alarm fatigue" without prevalence-aware false-discovery analysis and without prospective data.
9. Only 100 Hz data while claiming muscle-artifact robustness: most EMG energy lies above 50 Hz and is removed by 100 Hz sampling. This must be stated as a limitation or checked at 500 Hz on a subset.

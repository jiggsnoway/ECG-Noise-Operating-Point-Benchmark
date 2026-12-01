# Phase 0A — Literature Review (2020–2026, priority 2024–2026)

Compiled: 2026-12-01. Scope: five areas defined in the Phase 0 brief.

## How to read this document

Every entry has a **Verification** field:

| Tag | Meaning |
|---|---|
| **V-full** | Abstract page and full text (HTML/PMC) read this session. Numbers quoted from the text. |
| **V-abs** | Only the abstract/metadata page was read. Body content (split, noise, limitations) is not confirmed either way. |
| **V-meta** | Bibliographic facts confirmed via search results / the dataset page, paper not opened. |
| **[UNVERIFIED]** | Could not be read (e.g. HTTP 403) or taken from prior knowledge without re-checking this session. Must be checked before citing in a manuscript. |

Notes:
- arXiv DOIs (10.48550/arXiv.*) are arXiv-issued, not journal DOIs. A preprint is **not** peer-reviewed unless a journal/conference reference is listed.
- Numbers from different papers are **not directly comparable**: label sets (5 superclasses vs. 71 statements), splits, input length, test-time augmentation and dataset versions (21,837 records in v1.0.1 vs. 21,799 in v1.0.3) differ.
- Area 5 (edge/latency) is thin; see "Coverage gaps" at the end.

---

## Area 1 — Deep-learning benchmarks on PTB-XL

### 1.1 Wagner et al. 2020 — PTB-XL dataset
- **Title:** PTB-XL, a large publicly available electrocardiography dataset
- **Authors:** P. Wagner, N. Strodthoff, R.-D. Bousseljot, D. Kreiseler, F. I. Lunze, W. Samek, T. Schaeffter
- **Year / Venue:** 2020, *Scientific Data*
- **DOI:** 10.1038/s41597-020-0495-6 (PhysioNet dataset DOI v1.0.3: 10.13026/kfzx-aw45)
- **Content:** Dataset descriptor; 10-fold `strat_fold` patient-respecting stratified split; recommends folds 1–8 / 9 / 10.
- **Relevance:** Primary dataset; defines the split we must follow.
- **Verification:** V-meta (citation and DOI taken from the PhysioNet page, read this session).

### 1.2 Strodthoff et al. 2021 — PTB-XL benchmarks
- **Title:** Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL
- **Authors:** N. Strodthoff, P. Wagner, T. Schaeffter, W. Samek
- **Year / Venue:** 2021, *IEEE Journal of Biomedical and Health Informatics* 25(5):1519–1528 (arXiv 2004.13701, 2020)
- **DOI:** 10.1109/JBHI.2020.3022989
- **Dataset / Task:** PTB-XL; all statements, diagnostic, subdiagnostic, superdiagnostic, form, rhythm; age/sex; ICBEB2018 transfer.
- **Method:** inception1d, xresnet1d101, resnet1d_wang, fcn_wang, LSTM, Bi-LSTM, Wavelet+NN.
- **Protocol:** Folds 1–8 train / 9 val / 10 test. The repo README states test scores "should not be used for hyperparameter tuning or model selection".
- **Key results (repo README leaderboard, "AUC", bracket meaning not defined in README):**
  - Superdiagnostic (5 classes): resnet1d_wang 0.930(05), xresnet1d101 0.928(05), lstm 0.927(05), fcn_wang 0.925(06), inception1d 0.921(06), lstm_bidir 0.921(06), Wavelet+NN 0.874(07).
  - All statements: inception1d 0.925(08), xresnet1d101 0.925(07).
- **Limitations:** Clean data only; no noise stress test; no fixed-sensitivity operating points; no latency.
- **Relevance:** The reference ceiling for clean superclass macro-AUROC (~0.92–0.93). Our baselines must land in this range on clean data or reviewers will say they are under-tuned.
- **Verification:** V-meta (search + GitHub README fetched; paper PDF not opened).

### 1.3 Bhatt et al. 2026 — multi-model comparison (preprint)
- **Title:** Multi-Model Comparison of Deep and Classical Architectures for ECG Diagnostic Superclass Classification on PTB-XL
- **Authors:** V. Bhatt, J. B. Strom, F. Lopez-Jimenez, D. A. Adedinsewo, V. L. Murthy, A. Hammond, T. Diale, F. S. Ng, M. R. Cowie
- **Year / Venue:** 2026, medRxiv preprint (not peer-reviewed). DOI 10.64898/2026.10.25.26366433
- **Dataset / Task:** PTB-XL v1.0.3, 21,375 records; **single-label** superclass (highest-likelihood code).
- **Method:** Mamba-style SSM, residual CNN, BiLSTM, CRNN+attention, ensembles, MiniRocket+LightGBM.
- **Protocol:** "one patient-level split" (strat_fold 1–8/9/10 not stated in abstract); one seed per model.
- **Key results:** Top-3 ensemble macro-F1 0.656 vs MiniRocket+LightGBM 0.645 (diff +0.011, 95% CI −0.007 to +0.031).
- **Limitations (stated):** one dataset, one split, one seed, no external validation.
- **Relevance:** Shows a Mamba-style model did not clearly beat simpler models; illustrates the single-seed failure mode we must avoid.
- **Verification:** V-abs.

### 1.4 Mert, Akdoğan, Üvet 2026 — PTB-XL comparative evaluation (preprint)
- **Title:** Multi-Label 12-Lead ECG Classification on the PTB-XL Dataset: A Comparative Evaluation of Deep Learning Architectures and Heterogeneous Ensemble Approaches
- **Year / Venue:** 2026, arXiv 2609.12803 (preprint).
- **Protocol:** Official folds 1–8 / 9 / 10.
- **Method:** 1D-ResNet18, Bidirectional Mamba, xLSTM, CWT-ViT-KAN, ECGFounder; soft voting and stacking.
- **Key results:** ECGFounder best single model, macro AUROC 0.930, macro AUPRC 0.823; stacking 0.936 / 0.836 / macro-F1 0.763. Mamba's own numbers not in abstract.
- **Noise / FAR / latency:** Not in abstract.
- **Relevance:** Closest recent baseline set to ours (ResNet18 + BiMamba on official folds). Full text must be read in Phase 1 to get its Mamba numbers.
- **Verification:** V-abs.

### 1.5 Al-Masud, Lopez Alcaraz, Strodthoff 2025/2026 — ECG foundation-model reality check
- **Title:** Benchmarking ECG FMs: A Reality Check Across Clinical Tasks
- **Year / Venue:** arXiv 2509.25095 (v1 Sep 2025, v2 Mar 2026); arXiv comment: "Accepted at ICLR 2026".
- **Dataset / Task:** 12 public datasets, 26 tasks; 8 foundation models + supervised S4 and Net1D baselines.
- **Key results:** Supervised S4 on PTB-XL (all) AUROC 0.941; ECG-CPC (3.8M params) dominated 5 of 7 task categories. A search snippet says Mamba-1 was best on only one dataset (not re-confirmed in the text read).
- **Limitations:** In-distribution tests only; no noise perturbation.
- **Relevance:** Strong evidence that (a) S4-type SSMs are a stronger reference than plain Mamba on ECG, and (b) clean-accuracy gains from new architectures are small. **S4/S4D should be in our baseline suite** (see decision log D-07).
- **Verification:** V-full (v2 HTML, partly summarised).

---

## Area 2 — State space models / Mamba for ECG and physiological time series

### 2.1 Gu & Dao 2023 — Mamba
- **Title:** Mamba: Linear-Time Sequence Modeling with Selective State Spaces
- **Authors:** A. Gu, T. Dao. arXiv 2312.00752 (v1 Dec 2023, v2 May 2024).
- **Venue:** arXiv page lists none. Commonly cited as COLM 2024 — **[UNVERIFIED venue]**.
- **Verification:** V-abs.

### 2.2 Dao & Gu 2024 — Mamba-2 / SSD
- **Title:** Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality
- **Venue:** ICML 2024 (arXiv comment). arXiv 2405.21060.
- **Verification:** V-abs.

### 2.3 Mehari & Strodthoff 2022 — S4 for ECG (workshop)
- **Title:** Advancing the State-of-the-Art for ECG Analysis through Structured State Space Models
- **Venue:** ML4H 2022 extended abstract (non-archival workshop). arXiv 2211.07579.
- **Dataset / Task:** PTB-XL (71 statements), Chapman; macro AUC.
- **Protocol:** Folds 1–8/9/10; 10 runs mean(SD); 1000-iteration bootstrap; 2.5 s input; test-time augmentation.
- **Key results:** PTB-XL xresnet1d50 0.9286(28), 4FC+2LSTM+2FC 0.9295(31), S4 0.9417(16)*. "No evidence for using data sampled at 500Hz as opposed to 100Hz".
- **Relevance:** Justifies 100 Hz; establishes S4 as an SSM reference; shows a good statistical protocol on PTB-XL.
- **Verification:** V-full.

### 2.4 Mehari & Strodthoff 2023 — S4 + self-supervision + metadata
- **Title:** Towards quantitative precision for ECG analysis: Leveraging state space models, self-supervision and patient metadata
- **Venue:** arXiv 2308.15291 (extended version of 2.3). Journal publication: **[UNVERIFIED]** (none listed on arXiv).
- **Key results:** S4 0.9417(16) on PTB-XL; CPC pretraining on All2021 0.9445(19); with metadata 0.9463(08) (from summary).
- **Limitations:** Efficiency measured only by parameter count, not inference time.
- **Verification:** V-full (second half summarised).

### 2.5 Wang, Haverkamp, Strodthoff 2026 — S4ECG multi-window arrhythmia
- **Title:** Multi-Window Temporal Analysis for Enhanced Arrhythmia Classification: Leveraging Long-Range Dependencies in Electrocardiogram Signals
- **Venue:** *Physiological Measurement* 47:015010 (2026). DOI 10.1088/1361-6579/ae3937. arXiv 2510.17406.
- **Dataset / Task:** Icentia11k, LTAFDB, AFDB, MITDB; rhythm classification over 30 s windows.
- **Protocol / metrics:** Macro AUROC; **AF specificity at fixed 0.9 sensitivity**; patient-level paired bootstrap (10,000) CIs; OOD cross-dataset.
- **Key results:** AF specificity "increases from 0.718-0.979 to 0.967-0.998 at a fixed sensitivity threshold"; macro AUROC +1.0–11.6 pp.
- **Noise:** Not tested (OOD only).
- **Relevance:** Peer-reviewed precedent for reporting specificity at fixed sensitivity with an SSM. Does not address multi-label 12-lead diagnosis or synthetic noise.
- **Verification:** V-full (partly summarised).

### 2.6 Qiang et al. 2024 — ECGMamba
- **Title:** ECGMamba: Towards Efficient ECG Classification with BiSSM
- **Authors:** Y. Qiang, X. Dong, X. Liu, Y. Yang, Y. Fang, J. Dou
- **Venue:** arXiv 2406.10098 (preprint).
- **Dataset / Task:** PTB-XL 100 Hz, 5 superclasses; CPSC2018 9 classes.
- **Protocol:** PTB-XL folds 1–8 (17,084) / 9 (2,146) / 10 (2,158).
- **Key results:** PTB-XL AUC 91.67%, F1 75.28%, 5.31M params, 101.33M FLOPs. Internal inconsistencies (accuracy 86.08 in text vs 88.81 in Table I).
- **Noise / latency:** Not stated.
- **Relevance:** Direct prior BiMamba on PTB-XL superclasses; AUC below the 2021 CNN baselines (0.930). Its fold sizes (sum 21,388) tell us records without a superclass label are typically dropped.
- **Verification:** V-full.

### 2.7 Jiang et al. 2025 — ECG-Mamba (JTEHM)
- **Title:** ECG-Mamba: Cardiac Abnormality Classification With Non-Uniform-Mix Augmentation on 12-Lead ECGs
- **Authors:** H. Jiang, H. Mutahira, S. Wei, M. S. Muhammad
- **Venue:** *IEEE J. Translational Engineering in Health and Medicine* 13:461–470 (2025). DOI 10.1109/JTEHM.2025.3613609
- **Dataset / Task:** PhysioNet/CinC 2021 (26 classes), CinC 2020 (27). 5-fold CV, not patient-grouped.
- **Key results:** 2021: AUROC 0.9643, AUPRC 0.6100 (26.09M params); + Non-Uniform-Mix 0.9671 / 0.6271. ISIBrno ResNet 0.9036 / 0.5041.
- **Noise:** Abstract states the model "exhibits sensitivity to noise"; no input-noise experiment found in text read.
- **Relevance:** Peer-reviewed claim that Mamba is noise-sensitive, untested quantitatively — directly motivates our stress test.
- **Verification:** V-full (truncated; partly summarised).

### 2.8 Jiang et al. 2025/2026 — ECG-Mamba-V2
- **Title:** ECG-Mamba-V2: Architectural Refinements to a Bidirectional State Space Model for Multi-Label 12-Lead ECG Classification
- **Venue:** arXiv 2510.13046; journal ref. *Frontiers of Computer Science* (2026), DOI 10.1007/s11704-026-60814-4.
- **Protocol:** Group-stratified 5-fold CV with proxy patients; 15 runs.
- **Key results:** CinC 2021 AUROC 0.9716±0.0007, AUPRC 0.6494±0.0055, 17.17M params, 252 files/s at batch 20. Bidirectionality gain "lies within run-to-run variation".
- **Noise:** Not stated.
- **Verification:** V-full.

### 2.9 Cetintas 2026 — MSCA-Mamba
- **Title:** MSCA-Mamba: A Compact Multi-Scale Mamba Network for Multi-Label ECG Classification
- **Venue:** *Diagnostics* (MDPI) 16(19):3135 (2026). DOI 10.3390/diagnostics16193135
- **Protocol:** PTB-XL 100 Hz, official folds 1–8/9/10, 5 seeds.
- **Key results:** Macro ROC-AUC 0.8998±0.0022 (121k params); bidirectional 0.9047±0.0018 (214k). Latency 2.286 ms/record batch 1 on NVIDIA L4; peak GPU memory 36.40 MB (from summary).
- **Limitations (stated):** Parameter-matched Conv1D/GRU/LSTM had **higher** mean macro ROC-AUC.
- **Relevance:** Peer-reviewed negative evidence on clean accuracy; good template for latency/VRAM reporting.
- **Verification:** V-full (latency figures from summary portion).

### 2.10 Mamba + CNN hybrid (BSPC 2026)
- **Title:** An integrated architecture for ECG classification combining state-space model Mamba with CNNs
- **Venue:** *Biomedical Signal Processing and Control* (ScienceDirect PII S1746809426012942).
- **Claim (search snippet only):** ~0.8% macro-AUC improvement over CNN baselines on PTB-XL and CPSC2018.
- **Verification:** **[UNVERIFIED]** — page returned HTTP 403; authors, protocol and numbers unchecked.

### 2.11 Morel et al. 2026 — DR-net-Mamba (denoising)
- **Title:** DR-net-Mamba: Selective State-Space Modeling for Long-Range ECG Time-Series Denoising
- **Authors:** B. Morel, S. Ruiperez-Campillo, A. P. Streich, J. E. Vogt, T. Hofmann
- **Venue:** arXiv 2609.35634 (preprint).
- **Claim (abstract):** Mamba advantage "increasing with sequence length and in low-SNR regimes"; best downstream macro AUROC among denoisers (Inception1D, ResNet1D-Wang, >40 classes). SNR definition not in abstract.
- **Relevance:** Closest evidence that selective SSMs help under low SNR — but for **denoising**, not end-to-end classification. Positions our hypothesis; a reviewer will ask "why not denoise + classify?" (add as a comparator, D-08).
- **Verification:** V-abs.

### 2.12 Lin et al. 2024 — MSECG (super-resolution)
- **Title:** MSECG: Incorporating Mamba for Robust and Efficient ECG Super-Resolution. arXiv 2412.04861 (preprint).
- **Noise protocol:** PTB-XL 500 Hz (folds 1–8/9/10) + NSTDB bw/ma/em; 50% of segments corrupted, SNR "chosen randomly from a reasonable range" (range not stated).
- **Relevance:** Shows NSTDB + PTB-XL + Mamba is an established combination for regression; does not report noise-split protocol.
- **Verification:** V-full.

---

## Area 3 — ECG noise stress-testing with MIT-BIH NSTDB

### 3.1 Moody, Muldrow, Mark 1984 — the noise stress test
- **Title:** A noise stress test for arrhythmia detectors. *Computers in Cardiology* 11:381–384 (1984). No DOI given on PhysioNet.
- **Dataset:** NSTDB (PhysioNet DOI 10.13026/C2HS3T, ODC-By 1.0).
- **SNR definition (from the `nst` man page):** SNR = 10·log10(S/N); S = (mean peak-to-peak QRS amplitude over first 300 normal beats, trimmed 5/95%)² / 8; N = (trimmed mean of per-second RMS noise over first 300 s)².
- **Relevance:** Canonical definition. Our power-based SNR is **not** numerically comparable to `nst` SNR labels (see signal-processing protocol §3).
- **Verification:** V-meta (citation + nst page read).

### 3.2 Ibrahim, Meijer, Schlaefer, Stelldinger 2025 — UAD filters
- **Title:** Enhancing ECG Classification Robustness with Lightweight Unsupervised Anomaly Detection Filters
- **Venue:** arXiv 2510.26501; "Accepted at ... PeRConAI 2026" (IEEE workshop).
- **Noise protocol:** NSTDB `em` injected with PhysioNet `nst` into ~16.5% of PTB-XL val/test; SNR values not stated.
- **Key results:** Deep SVDD noise detection AUC 0.992±0.002; up to +21.0 pp classifier accuracy via rejection.
- **Limitations:** Simulated deployment; MCU latency future work.
- **Relevance:** Uses PTB-XL + NSTDB but for rejection/OOD, single noise type, no noise-segment split described in what was read.
- **Verification:** V-full.

### 3.3 Ibrahim et al. 2026 — anomaly filtering vs predictive uncertainty
- arXiv 2611.01898 (preprint). PTB-XL + BUT QDB; energy per input measured on MCU CPU/NPU (Deep SVDD 1.93–6.99 mJ; MC Dropout 52.53 mJ). Noise type/SNR not in abstract.
- **Verification:** V-abs.

### 3.4 Menneni — wearable single-lead ECG noise stress test (code repository)
- **Source:** github.com/TSFIRE99-bot/wearable-ecg-noise-stress-test (MIT licence; Zenodo 10.5281/zenodo.24042752). Repo states a medRxiv version exists — title/DOI **[UNVERIFIED]** (medRxiv returned 403).
- **Protocol:** CinC 2017 + PTB-XL lead I + NSTDB bw/ma/em; "Power-based SNR ∈ {24, 18, 12, 6, 0, −6} dB"; each NSTDB record "split in time: the first half ... training augmentation and the second half only for test corruption".
- **Key result:** "Under electrode motion at −6 dB, AUROC drops by 0.09–0.12 for the learned models".
- **Relevance:** **Closest methodological precedent** — same SNR grid and a temporal noise split, but single-lead, binary AF, no SSMs, no FAR@fixed-sensitivity, no 12-lead mapping. Reduces our novelty on the noise protocol itself; must be cited.
- **Verification:** V-full (README only).

---

## Area 4 — False alarms, high-sensitivity operating points, alarm fatigue

### 4.1 Drew et al. 2014 — alarm fatigue observational study
- **Title:** Insights into the Problem of Alarm Fatigue with Physiologic Monitor Devices: A Comprehensive Observational Study of Consecutive Intensive Care Unit Patients
- **Venue:** *PLoS ONE* 9(10):e110274 (2014). DOI 10.1371/journal.pone.0110274
- **Key results:** 88.8% of 12,671 annotated arrhythmia alarms were false positives; causes include electrode failure / poor signal quality.
- **Relevance:** Clinical motivation: noise-driven false alarms. Note their "false alarm" = fraction of alarms that are false (≈ 1 − PPV), **not** FPR.
- **Verification:** V-meta (search results incl. PMC4206416).

### 4.2 Clifford et al. 2015 — PhysioNet/CinC Challenge 2015
- **Title:** The PhysioNet/Computing in Cardiology Challenge 2015: Reducing False Arrhythmia Alarms in the ICU. *Computing in Cardiology* 2015, pp. 273–276.
- **Key facts:** 1,250 alarm segments; score penalises suppressing true alarms 5× more than accepting false ones.
- **Relevance:** Precedent for asymmetric cost (sensitivity prioritised) — supports a fixed-high-sensitivity operating point.
- **Verification:** V-meta.

### 4.3 Clifford et al. 2016 — editorial
- "False Alarm Reduction in Critical Care", *Physiological Measurement* 37(8):E5–E23 (2016). **Verification:** V-meta.

---

## Area 5 — Lightweight / low-latency ECG models for edge

Evidence found this session is limited:
- MSCA-Mamba (2.9): batch-1 GPU latency and peak VRAM on NVIDIA L4.
- ECG-Mamba-V2 (2.8): throughput only.
- Ibrahim et al. 2026 (3.3): MCU energy per inference.
- No 2024–2026 paper found that reports parameters + latency + memory for a **12-lead PTB-XL multi-label** classifier on an edge device. This is a search result, not proof of absence — **[coverage gap]**.

---

## Standard method references (not re-verified this session)

Cited from prior knowledge; DOIs/venues **[UNVERIFIED this session]**, confirm before manuscript use:
- He et al., Deep Residual Learning, CVPR 2016 (ResNet).
- Bai, Kolter, Koltun, An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling, arXiv 1803.01271, 2018 (TCN).
- Vaswani et al., Attention Is All You Need, NeurIPS 2017.
- Gu, Goel, Ré, Efficiently Modeling Long Sequences with Structured State Spaces, ICLR 2022 (S4).
- Lin et al., Focal Loss for Dense Object Detection, ICCV 2017.
- Ridnik et al., Asymmetric Loss for Multi-Label Classification, ICCV 2021.
- Hannun et al., Cardiologist-level arrhythmia detection..., *Nature Medicine* 2019.
- Ribeiro et al., Automatic diagnosis of the 12-lead ECG using a deep neural network, *Nature Communications* 2020.
- DeLong, DeLong, Clarke-Pearson, Comparing the areas under two or more correlated ROC curves, *Biometrics* 1988.

## Coverage gaps (to close in Phase 1, before writing the manuscript)
1. Full texts of Mert 2026 (Mamba numbers) and the BSPC Mamba-CNN paper (403).
2. Systematic search for PTB-XL 12-lead classifier robustness under NSTDB noise at graded SNRs (none found with multi-label + FAR).
3. Edge latency for 12-lead classifiers (Area 5).
4. Mamba-3 / newer SSM variants applied to ECG (the mamba README mentions Mamba-3; no ECG application checked).
5. Conformal / selective-prediction approaches to false-alarm control (not searched).

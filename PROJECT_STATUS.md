# PROJECT STATUS — Noise-Stress & FAR-Controlled Multi-Label ECG Benchmark (SSMs vs Baselines)

Snapshot: 2026-12-10 (Phase 10 + D-66 pre-submission revision: wording, limitations, ethics/AI disclosure, Georgia crosswalk table, POST HOC MI analysis from stored predictions; IEEE manuscript and BSPC package rebuilt; no training, no inference, no Fold-10 or Georgia waveform access; awaiting PI review).

**Phase 6B is complete: Fold 10 was unlocked ONCE (audit log: 1 entry, commit 94a5d69) and all 51 frozen runs were evaluated at frozen Fold-9 thresholds; preregistered D-60 verdicts: H1 not supported (BiMamba-2 NA −6 dB FAR significantly HIGHER than ResNet18-1D NA), H2 supported (clean non-inferiority), H4 supported (all 6 architectures), H5 not supported; H3 not evaluable. Phase 7 is complete (D-61, D-62; no new Fold-10 inference, audit log unchanged). 7A: deployment profile, D-43 closed (warmup 3 adequate), 500 Hz probe; 7B: 500 Hz NO-GO (PI), full 7-point Fold-10 SNR grid for fig1, exploratory post-hoc check (SNR-matched Fold-9 thresholds, recalibration), S4D CPU operator profile, 5 figures + 5 LaTeX tables, `docs/MANUSCRIPT_NUMBERS.md`, `REPRODUCIBILITY.md`. STATUS: Experiments & Artifacts Complete — Ready for Manuscript Drafting.**

---

## 1. Research objective and framing
- **Question:** under calibrated physiological noise (MIT-BIH NSTDB `bw`/`ma`/`em`), do selective state space models (bidirectional Mamba-2) give a lower false-positive rate at a fixed 95% sensitivity (FAR@95%Sens) than tuned 1D baselines on 12-lead multi-label PTB-XL superclass classification (NORM, MI, STTC, CD, HYP)? Latency and memory are compared as well.
- **Benchmark framing (D-11):** Mamba is one candidate, not a presumed winner. A null result is a valid result. Contributions C1–C5 (leak-free noise protocol, Fold-9-locked operating points with drift, fair architecture comparison, native-noise check, efficiency) are listed in `docs/research_gap_analysis.md`.
- **Hypotheses:** `docs/research_hypotheses.md`. H1 is the primary endpoint: macro FAR@95 over MI/STTC/CD/HYP, noise-aware BiMamba-2 vs the best baseline. H2–H6 cover non-inferiority, unseen noise type, threshold drift, loss and efficiency.
- **Target venue:** IEEE JBHI.

## 2. Locked protocol (details in `docs/experimental_protocol.md`, `docs/signal_processing_protocol.md`, `docs/decision_log.md`)
| Item | Locked choice | Decision |
|---|---|---|
| Input | Full 10 s window, 1,000 samples at **100 Hz**, single pass; **no 2.5 s crops** | D-05, D-39 |
| Splits | PTB-XL `strat_fold` 1–8 train / 9 val / **10 test (sealed)** | Phase 0 |
| Labels | Diagnostic SCP statement → `diagnostic_class`, likelihood ignored (matches `example_physionet.py`); records without a superclass dropped | D-13 |
| Noise split | NSTDB contiguous 70/15/15 time split with 30 s guards at 360 Hz **before** resampling; each partition resampled separately with `resample_poly(5, 18)` | D-02 |
| 12-lead noise | 9 electrode sources (RA, LA, LL, V1–V6), unit-std each, projected via Einthoven / Goldberger / Wilson central terminal | D-03, D-15 |
| SNR | Record-level 12-lead power SNR, one gain per record; grid {−6, 0, 6, 12, 18, 24} dB. Per-lead effective SNR is uneven (limb leads 3–6 dB lower, V2–V5 2–4 dB higher) | D-01, §3.4 |
| Mixed-SNR Fold 9 | `mixed` (equal-power bw+ma+em) at SNR = grid[i mod 6], sha256-seeded | D-22 |
| Classical filter | Zero-phase Butterworth 0.5–40 Hz (SOS + `sosfiltfilt`) at inference; **no notch at 100 Hz** | D-16 |
| Threshold policies (Fold 9) | `clean_fold9`, `mixed_snr_fold9`, `clean_fold9_bp` (band-passed conditions); τ = largest threshold with sensitivity ≥ 0.95 | D-25, D-30 |
| Seeds / CIs | 3 seeds **42, 123, 456**; 1,000-resample **patient-level** bootstrap | D-21 |
| HPO | 15-epoch trials, **cosine** schedule, `cudnn.benchmark=True`, median pruning (epochs 1–5 protected), 10 noise-aware trials + 4-trial clean regularisation check | D-20, D-31, D-33 |
| Final runs | Deterministic cuDNN, warmup + **ReduceLROnPlateau** (Fold-9 selection macro-AUROC, factor 0.5, patience 3, threshold 1e-4 rel, min_lr 1e-6), early stopping patience 9, max 50 epochs (40 for ResNet18/TCN/Transformer; all early-stopped ≤ 37) | D-38, D-44 |
| Selection set | Clean regime → clean Fold 9; noise-aware → mixed-SNR Fold 9 | D-23 |
| Architectures | ResNet18-1D, Bi-LSTM, TCN, 1D-Transformer, **S4D** (added), **BiMamba-2** (Mamba arm). BiMamba-1 only for the Phase 7 kernel comparison | D-07, D-19 |
| Reporting | Per-class sensitivity next to every FAR@95, including every band-passed FAR (both threshold policies) | D-40, D-46 |
| Precision | bf16 autocast, no GradScaler; any other precision only with explicit PI-approved deviation, recorded per run | D-49 |
| Provenance | Commit before final runs; `env_meta.json` must show `dirty: false` | D-41 |

Other key decisions: **D-28** (Windows exit crash `0xC0000409` caused by cuDNN LSTM inter-layer dropout; Bi-LSTM uses stacked single-layer LSTMs + `nn.Dropout`), D-27 (Fold-10 seal mechanism), D-42 (archived cosine runs).

## 3. Completed phases
| Phase | Content | Commit(s) | Report |
|---|---|---|---|
| 0 | Literature review, gap analysis, protocol, feasibility | `0f5b551` | `docs/PHASE_0_FINAL_REPORT.md` |
| 1 | Environment, data download + SHA256, noise pipeline, model skeletons, timing | `0f5b551` | `docs/PHASE_1_REPORT.md` |
| 2 | Metrics / thresholds / bootstrap / seal / run store / trainer; exit-crash root cause | `eab321b` | `docs/PHASE_2_REPORT.md` |
| 3A-1 | `clean_fold9_bp`, `--hpo-trial`, HPO runner; ResNet18 HPO + 6 cosine final runs (superseded) | `9f1d8b5` | `docs/PHASE_3A1_REPORT.md` |
| 3A-1b | ReduceLROnPlateau final schedule; ResNet18 6 final runs re-run (all `cca6961`, `dirty: false`) | `cca6961` (code), `3127818` (results) | `docs/PHASE_3A1b_REPORT.md` |
| 3A-2 | TCN HPO (10 + 4) + 6 final runs (all `f86f989`, `dirty: false`); ResNet18 vs TCN comparison | `8455b6c`, `f86f989` (configs), `59c8ae2` (results) | `docs/PHASE_3A2_REPORT.md` |
| 3B-1 | Keep-awake guard + round trip on newest final run; Transformer1d HPO (10 + 4) + 6 final runs (all `99cea68`, `dirty: false`, zero standby stalls); 3-model comparison | `951eb69` (fixes), `99cea68` (configs), `b38a2de` (results) | `docs/PHASE_3B1_REPORT.md` |
| 3B-2 | D-43 (HPO space unchanged), D-44 (max_epochs 50); Bi-LSTM HPO (10 + 4) + 6 final runs (all `85c0944`, `dirty: false`, exit 0, zero stalls in finals); 4-baseline comparison | `6e084df` (pre-HPO), `85c0944` (configs), `36db43e` (results) | `docs/PHASE_3B2_REPORT.md` |
| 4A | S4D fused FFT kernel (−40 % epoch time, exact); precision policy; BiMamba-2 `mamba_ssm` backend switch + equivalence script; cloud bundle, data-parity manifest, cloud runner + notebook; cloud-run import harness; D-45…D-52 | `fb015fa`, `9ee1c05`, `465a74a` | `docs/PHASE_4A_REPORT.md` |
| 4B-1a | D-53/D-54; S4D HPO (10 + 4, local, bf16, zero standby stalls); tuned configs; 4B-1b projection | `97dc9e1` (pre-HPO), `1776f9d` (configs + report) | `docs/PHASE_4B1a_REPORT.md` |
| 4B-1b | S4D 6 final runs (all `1776f9d`, `dirty: false`, exit 0, zero stalls, 115 min); 5-model comparison | `e88b582` | `docs/PHASE_4B1b_REPORT.md` |
| 4B-2a | D-55/D-56; Colab install policy (keep platform torch, missing-only installs, time-limited Triton-only mamba-ssm), Drive resume snapshots, clean BiMamba-2 upload bundle | `449602d` | this file, `docs/decision_log.md` |
| 4B-2.1 | D-57 (BiMamba-2 local, chunked); `--stage all`, `--stop-after-trials`, `--regime` flags + sampler-state resume; noise-aware HPO trials 0–4 | `bc50ace` (pre-HPO) | `docs/PHASE_4B2_HPO_REPORT.md` |
| 4B-2.2a/b | BiMamba-2 noise-aware trials 5–9 (resumed study) + 4 clean trials; tuned configs; zero standby stalls | `6fc8ff5` | `docs/PHASE_4B2_HPO_REPORT.md` |
| 4B-2.3 / 4B-2.4 | BiMamba-2 3 clean + 3 noise-aware deterministic finals (two chunks, one commit), all `dirty: false`; 6-model Fold-9 comparison | `6fc8ff5` (runs); `447f2a8` (tables + report) | `docs/PHASE_4B2_REPORT.md` |
| 5A | D-58; `bandpass_train` selection-set fix; single-key ablation configs + driver; read-only threshold-policy audit; 12 ablation runs (FA loss NA, bandpass_train clean; ResNet18-1D + TCN), all `dirty: false` | `400234f` (code + runs); `391dffa` (tables + report) | `docs/PHASE_5A_REPORT.md` |
| 5B | D-59; BiMamba-2 `fa_asymmetric` noise-aware, 3 seeds (all `9958143`, `dirty: false`, exit 0, zero stalls, 174.8 min); 3-model FA table. **Phase 5 closed.** | `9958143` (config + runs); `c7c70b2` (table + report) | `docs/PHASE_5B_REPORT.md` |
| 6A | D-60 draft (preregistered families, joint Fold-9/Fold-10 patient bootstrap, NSTDB test-partition audit); `eval_test_fold10.py`, `phase6_stats.py`, `phase6_diagnostics.py`, `src/evaluation/phase6{,_plan}.py`; single-entry audited unlock session; Fold-9 replay exact on all 51 runs; Fold-9 diagnostics tables; 5B FA-shift wording corrected. Fold 10 sealed. | `eec3e74` | `docs/PHASE_6A_REPORT.md` |
| 6B | D-60 approved (`94a5d69`); ONE audited Fold-10 unlock (51 runs + single-noise arm, 33.9 min, zero standby stalls); B = 2000 joint patient bootstrap, 17 confirmatory tests; Fold-10 diagnostics; 6-model test table | `94a5d69` (sign-off/eval commit); `434682c` (tables + report) | `docs/PHASE_6B_REPORT.md` |
| 7A | D-61; deployment profile (6 architectures, GPU bf16 b1/b64, CPU fp32 b1, training cost); 6 Transformer warmup 5/8 runs (all `8df1a16`, `dirty: false`, Fold 9 only); synthetic 500 Hz probe (records500 not on disk); 5 figures + 4 booktabs tables generated from committed CSVs. Audit log byte-identical. | `8df1a16` (code + runs); `033551d` (tables, figures, report) | `docs/PHASE_7A_REPORT.md` |
| 7B | D-62; 500 Hz NO-GO; `phase6_test_snr_grid` (read-only `test_metrics.json`, 84 rows) and full-grid fig1; EXPLORATORY post-hoc check (read-only predictions: Fold-9 SNR-matched thresholds → Fold 10; temperature/Platt recalibration, FAR invariance); S4D CPU operator profile; tab5; `MANUSCRIPT_NUMBERS.md` (script-generated); `REPRODUCIBILITY.md`; LF-pinned `.tex`. Audit log byte-identical; tab1 unchanged. **Phase 7 closed.** | commit after (this phase) | `docs/PHASE_7B_REPORT.md` |
| 8 | Overleaf-ready `IEEEtran` journal manuscript (`manuscript/`: `main.tex`, 8 section files, `references.bib`, synced fig1-5 + tab1-5, generated appendix tables A1-A3); `scripts/sync_manuscript_assets.py` (copy + adjustbox wrap, `--check`), `scripts/audit_manuscript_numbers.py` (paths, placeholders, cite keys, every prose number traced to a source artifact, headline values vs `MANUSCRIPT_NUMBERS.md`, static LaTeX, seal); `tests/test_phase8_manuscript.py`. No training, no inference, no Fold-10 access; audit log byte-identical. 29 bib entries flagged `% TODO_VERIFY_BIB`; no local LaTeX, static check only. | commit after (this phase) | `docs/PHASE_8_REPORT.md` |
| 8B | Single-author metadata (no placeholders left); 21 bibliography entries replaced with PI-verified fields, 8 still `% TODO_VERIFY_BIB`; audit extended (ASCII-only `.tex`/`.bib`, no author placeholders); `scripts/package_overleaf_zip.py` → git-ignored `manuscript_overleaf.zip`. No experiments, no Fold-10 access; audit log byte-identical. | `b68712a` | this file |
| 8C | 7 references updated with PI-verified fields; `menneni_wearable_nst` kept (Zenodo DOI and GitHub URL both resolve; Tejas Menneni, 2026, v1.0.6); 0 `% TODO_VERIFY_BIB` (audit now FAILS on any). User-space TinyTeX (outside the repo); `scripts/build_manuscript_pdf.py` (temp-dir pdflatex→bibtex→pdflatex×2, log parser); 12 pages, 0 errors, 0 undefined cites/refs, 0 overfull boxes. Layout: float parameters, floats placed near first citation, wide tables at full width with `tabcolsep` 3pt, A2/A3 as `table*`, hash line breaks. PDFs git-ignored. No experiments, no Fold-10 access; audit log byte-identical. **Final Compiled PDF Complete.** Front matter revised afterwards: shorter title, author block (institutional e-mail, Dept. of AIML, BMSIT&M, Bengaluru) under the name. | `fbe8500` + front-matter commit | `docs/PHASE_8_REPORT.md` §6, §6.1 |
| 9A | D-63 (reviewer concerns 2 and 3; labels and framing only). **Terminology:** frozen-threshold FAR = clean-locked FAR ($\mathrm{FAR}_{\tau_{95}}$, with mixed-SNR-locked and Fold-9 SNR-matched FAR), read with realised sensitivity; "Oracle FAR@95%" (iso-sensitivity) only for the in-sample Fold-10 oracle. Updated in `experiments/generate_phase7_artifacts.py` (fig1-fig5 labels; tab1/2/3/5 headers and captions), the generated appendix tables, and all manuscript prose (definitions in Abstract, Introduction, Methods; clinical rationale in Methods/Results). **Framing:** "preregistered" -> "internally pre-specified prior to test unlock" (title now "A Pre-Specified Benchmark ..."); new Limitations item (no external registry; verification via un-squashed Git history, `env_meta.json` commits, audit record). Tracked byte-identical `docs/test_unlock_audit_record.txt`; root `README.md` and `REPRODUCIBILITY.md` give chronology-verification commands. Audit gains a `terminology` check (no preregist*, FAR@95 only as oracle label, abstract <= 250 words). Numeric cells of tab1-tab5 identical to `fbe8500` (662 cells, both copies), appendix tables and prose numbers unchanged. No training, inference or Fold-10 access; no CSV or `results/runs/` edits; audit log byte-identical. | this commit (pytest 228 passed, 0 skipped) | `docs/decision_log.md` D-63 |
| 9B.1 | D-64 draft. Blind SNR estimator (`src/sqi/`, HistGradientBoosting on 72 reference-free features; Folds 1-8 x NSTDB train partition; Fold 9 x val partition). Fold-9 MAE 2.22 dB, R2 0.928 (7 levels), batch-1 CPU latency 19.70 ms (`results/tables/phase9b1_val_blind_sqi_accuracy.md`). 5-fold patient-grouped Fold-9 CV gate on stored predictions: blind-routed thresholds keep clean FAR, hold sensitivity at about 0.95 and cut -6 dB FAR (BiMamba-2 0.662 +/- 0.107 -> 0.544 +/- 0.023; TCN 0.615 -> 0.495). Gate **GO** with criteria fixed before the results (`results/tables/phase9b1_val_blind_sqi_routing.md`, `..._gate.json`). Frozen `results/sqi/fold9_snr_thresholds.json`. Georgia harness: `configs/external/georgia_snomed_map.yaml` (official CinC 2020 codes, PTB-XL parity), `src/data/external_seal.py`, `experiments/eval_external_georgia.py` (synthetic-tested only). | `8afd1de` + this commit (pytest 242 passed, 0 skipped) | `docs/PHASE_9B1_REPORT.md`, D-64 (DRAFT) |
| 9B.1b | D-64 approved (PI, 2026-12-09). Official CinC 2020 `dx_mapping_{scored,unscored}.csv` downloaded once (git-ignored, `data/external/cinc2020_dx_mapping/`); SHA-256 locked in `configs/external/georgia_snomed_map.yaml` (`7b98b27a...5da03`, `f82d57c8...4f966`), all 51 map entries verified (0 mismatches). Frozen SQI estimator + Fold-9 thresholds locked in `configs/external/phase9b_frozen_artifacts.yaml`. The harness re-checks every lock before the external seal opens and now saves per-record outputs. `experiments/phase9b_external_stats.py`: 17 confirmatory tests (E1 6, E2 2, E3 3, E4 6), B = 2000 record-level, Holm per family, plus secondary/R5 tables, unit-tested on synthetic outputs only. | `a9d802c` (pytest 246 passed, 0 skipped) | D-64 |
| 9B.2 | D-65. G12EC g1-g11 downloaded (20,688 files, SHA-256 = PhysioNet manifest). ONE audited Georgia run at `a9d802c` (1126.5 s, 1879 MiB; external log sha `834aceb7...f34e`). Cohort 8064 (R5 8648; MI 7 positives). E1 6/6 rejected (-0.047 to -0.210); E2 FAR +0.073 [+0.069, +0.077] Holm p 0.002, AUROC p 0.998; E3 3/3 rejected (-0.105/-0.112/-0.040) with sensitivity 0.911/0.937/0.906; E4 6/6 NI. As-recorded clean-locked sensitivity 0.885-0.910 (`results/tables/phase9b2_external_*`). fig6/tab6, manuscript sections, IEEE author block. | this commit | D-65 |
| 10 | BSPC package (no experiments). `scripts/build_bspc_package.py` generates `submission_bspc/source_flat/main_bspc.tex` (elsarticle preprint 12pt, line numbers, 234-word abstract, 6 keywords, seven back-matter declarations) from `manuscript/sections/01-06` with tables inlined verbatim, and `supplementary_source/supplementary_bspc.tex` (Appendices S1-S3, Tables S1-S3); `scripts/generate_bspc_graphical_abstract.py` (2656 x 1062 px, 300 DPI, numbers read from the confirmatory CSVs); `scripts/audit_bspc_package.py` (manuscript/ unchanged since 74c6096, both audit logs, headline numbers, tables verbatim). | this commit | Phase 10 brief |
| 10R | D-66 pre-submission revision of `manuscript/` and `submission_bspc/`: AUROC non-equivalence wording, record-level FAR definition, no clinical-safety claims, SQI sensitivity trade-off stated everywhere, NSTDB noise-diversity and record-bootstrap limitations, crosswalk table (A4/S4), POST HOC MI table (A5/S5, `experiments/phase10_mi_posthoc.py`), ethics + AI disclosure, `docs/protocol_chronology.md`. | this commit | `docs/decision_log.md` D-66 |

## 4. Data, preprocessing, seal status
- **PTB-XL v1.0.3** (`data/raw/ptb-xl/`, CC BY 4.0): 21,799 records, 18,869 patients; 411 without a superclass, so 21,388 labelled records (train 17,084 / val 2,146 / test 2,158). Patient overlap across splits = 0. Source: `results/tables/phase1_data_audit.json`, `docs/dataset_feasibility_report.md` §4.
- **NSTDB v1.0.0** (`data/raw/nstdb/`, ODC-By): bw/ma/em, 2 channels, 360 Hz, 650,000 samples. Partitions: `data/splits/nstdb_partitions.json`.
- Signal cache: `data/processed/ptbxl_100hz.npy` (21,799 × 12 × 1,000, float32, mV). Normalisation is a per-record, per-lead z-score after noise mixing.
- Native-noisy Fold-9 subset: 528 quality-flagged records (D-36). Fold 10 has 513 flagged records.
- **Fold 10:** unlocked exactly ONCE in Phase 6B (D-60, commit `94a5d69`); `logs/test_unlock_audit.log` holds that single entry (SHA-256 `318cb953…e200`). No further Fold-10 inference without a new PI decision; later phases read only the stored predictions.

## 5. Verified Fold-9 headline results — ResNet18-1D (protocol D-38)
Source: `results/tables/phase3a1_val_resnet18.csv`, `phase3a1_sens_resnet18.csv`, `phase3a1_train_resnet18.csv`. Mean ± SD over seeds 42/123/456. FAR@95 is macro over MI/STTC/CD/HYP at `clean_fold9` thresholds unless stated. Fold-9 values are partly in-sample (thresholds locked on Fold 9) and are **not test estimates**.

| Metric | Clean-trained | Noise-aware |
|---|---|---|
| Clean AUROC | 0.9056 ± 0.0008 | 0.9062 ± 0.0012 |
| 0 dB AUROC | 0.8556 ± 0.0024 | 0.8958 ± 0.0027 |
| −6 dB AUROC | 0.7770 ± 0.0097 | 0.8780 ± 0.0011 |
| Clean FAR@95 | 0.4148 ± 0.0045 | 0.4010 ± 0.0149 |
| 0 dB FAR@95 | 0.6762 ± 0.0456 | 0.4485 ± 0.0060 |
| −6 dB FAR@95 | 0.8522 ± 0.1000 | 0.5634 ± 0.0233 |
| Band-passed 0 dB / −6 dB FAR@95 (`clean_fold9_bp`) | 0.6519 ± 0.0206 / 0.8159 ± 0.0531 | 0.4626 ± 0.0111 / 0.6012 ± 0.0305 |
| Clean calibration slope / ECE | 0.7725 ± 0.0475 / 0.0448 ± 0.0030 | 0.8338 ± 0.0228 / 0.0430 ± 0.0067 |
| −6 dB ECE | 0.1735 ± 0.0263 | 0.0487 ± 0.0020 |
| Native-noisy AUROC / FAR@95 | 0.9032 ± 0.0020 / 0.4205 ± 0.0026 | 0.9060 ± 0.0031 / 0.3992 ± 0.0134 |

Per-class sensitivity at clean-locked thresholds:

| Regime | Condition | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|
| Clean-trained | 0 dB | 0.8422 ± 0.0224 | 0.9833 ± 0.0074 | 0.9943 ± 0.0050 | 0.9832 ± 0.0143 | 0.8458 ± 0.1083 |
| Clean-trained | −6 dB | **0.4827 ± 0.0659** | 0.9951 ± 0.0053 | 0.9968 ± 0.0055 | 0.9993 ± 0.0012 | **0.7388 ± 0.2641** |
| Noise-aware | 0 dB | 0.9634 ± 0.0086 | 0.9438 ± 0.0053 | 0.9741 ± 0.0079 | 0.9434 ± 0.0088 | 0.9291 ± 0.0135 |
| Noise-aware | −6 dB | 0.9546 ± 0.0181 | 0.9580 ± 0.0123 | 0.9893 ± 0.0048 | 0.9488 ± 0.0117 | 0.9428 ± 0.0290 |

**Clean-trained collapse at −6 dB:** per-seed (42/123/456) HYP sensitivity is 0.854 / 0.437 / 0.925 and NORM 0.556 / 0.464 / 0.428, while MI/STTC/CD are flagged almost always. Noise-aware training removes this.

Training (all six runs: commit `cca6961`, `dirty: false`): best epochs 12–15, 21–24 epochs run, ≥ 2 LR reductions per run, 7.0–8.4 min per run, peak VRAM 0.12 GB.

## 5b. Verified Fold-9 headline results — TCN (protocol D-38)
Source: `results/tables/phase3a2_val_tcn.csv`, `phase3a2_sens_tcn.csv`, `phase3a2_train_tcn.csv`; side-by-side table `results/tables/phase3a_val_cnn_baselines.md`. Tuned (both regimes): lr 1.986e-3, wd 4.48e-5, dropout 0.093, warmup 1.

| Metric | Clean-trained | Noise-aware |
|---|---|---|
| Clean AUROC | 0.9118 ± 0.0010 | 0.9114 ± 0.0011 |
| 0 dB / −6 dB AUROC | 0.8679 ± 0.0054 / 0.7819 ± 0.0194 | 0.9012 ± 0.0011 / 0.8853 ± 0.0014 |
| Clean / 0 dB / −6 dB FAR@95 | 0.3913 / 0.8043 / 0.9551 | 0.3890 / 0.4704 / 0.6166 |
| BP 0 / −6 dB FAR@95 (`clean_fold9_bp`) | 0.7039 / 0.9160 | 0.4521 / 0.5996 |

TCN ranks better than ResNet18 (higher AUROC everywhere) but has *higher* noisy FAR@95, because sensitivity drifts above 0.95. Clean-trained TCN at −6 dB: NORM sensitivity 0.472 / 0.348 / 0.285 (seeds 42/123/456), so the NORM collapse repeats and is stronger; HYP 0.925 / 1.000 / 0.862, so the HYP collapse does not repeat. Training: 22–34 epochs, best epoch 13–25, median epoch 19–24 s, peak VRAM 0.36 GB.

## 5c. Verified Fold-9 headline results — 1D-Transformer (protocol D-38)
Source: `results/tables/phase3b1_val_transformer1d.csv`, `phase3b1_sens_transformer1d.csv`, `phase3b1_train_transformer1d.csv`; three-model table `results/tables/phase3_val_baselines.md`. Tuned (both regimes): lr 7.17e-4, wd 1.39e-5, dropout 0.029, warmup 3 (upper bound of the space).

| Metric | Clean-trained | Noise-aware |
|---|---|---|
| Clean AUROC | 0.8969 ± 0.0019 | 0.9042 ± 0.0026 |
| 0 dB / −6 dB AUROC | 0.8392 / 0.7486 | 0.8838 / 0.8502 |
| Clean / 0 dB / −6 dB FAR@95 | 0.4424 / 0.7006 / 0.8985 | 0.4142 / 0.5049 / 0.6266 |
| BP 0 / −6 dB FAR@95 (`clean_fold9_bp`) | 0.7241 / 0.9204 | 0.5317 / 0.6871 |
| Clean / −6 dB ECE | 0.0436 / 0.1594 | 0.0347 / 0.0353 |

The Transformer is the weakest of the three baselines on AUROC and FAR, and the best calibrated. Its clean-trained NORM collapse at −6 dB is milder (0.626, against ResNet18 0.483 and TCN 0.368), and HYP holds (0.925–0.993). The AUROC-vs-FAR inversion recurs: it has lower AUROC but lower noisy FAR than TCN in the clean regime, and bandpass raises its AUROC while also raising its FAR. Training: 20–37 epochs, median epoch 14–20 s, 64 min for the batch.

## 5d. Verified Fold-9 headline results — Bi-LSTM (protocol D-38, max 50 epochs D-44)
Source: `results/tables/phase3b2_val_bilstm.csv`, `phase3b2_sens_bilstm.csv`, `phase3b2_train_bilstm.csv`; four-model table `results/tables/phase3_val_baselines.md`. Tuned: lr 2.856e-3, warmup 3 (cap), min_lr_ratio 1.72e-3; noise-aware wd 1.573e-2 / dropout 0.138; clean wd 2.577e-3 / dropout 0.163.

| Metric | Clean-trained | Noise-aware |
|---|---|---|
| Clean AUROC | 0.9093 ± 0.0021 | 0.9129 ± 0.0024 |
| 0 dB / −6 dB AUROC | 0.8545 / 0.7550 | 0.8983 / 0.8806 |
| Clean / 0 dB / −6 dB FAR@95 | 0.4084 / 0.6581 / 0.8932 | 0.3832 / 0.4625 / 0.5967 |
| BP 0 / −6 dB FAR@95 (`clean_fold9_bp`) | 0.5519 / 0.7910 | 0.4510 / 0.6052 |
| Clean / −6 dB ECE | 0.0431 / 0.1642 | 0.0456 / 0.0511 |
| Native-noisy AUROC / FAR@95 | 0.9005 / 0.4186 | 0.9080 / 0.3831 |

The noise-aware Bi-LSTM has the best clean and native-noisy AUROC/FAR of the four baselines (within about 1 SD of TCN). It is second at −6 dB (FAR 0.597, against ResNet18 0.563). Clean-trained at −6 dB, per seed (42/123/456): NORM 0.539 / 0.545 / 0.449 (a CNN-like collapse), HYP 0.746 / 0.832 / 0.981 (seed-dependent, like ResNet18 but milder). Macro calibration slope 0.88 shows no TCN-style under-confidence. Bandpass gives the lowest clean-regime FAR of the four, but partly by suppressing NORM and HYP sensitivity. Training: 17–31 epochs, best epoch 8–22, median epoch 21.5–27.5 s, peak VRAM 0.90 GB, 84.3 min for the batch.

## 5e. Phase 4A engineering results (no SSM training yet)
- **S4D:** fused bidirectional FFT convolution (D-48), exact (float64 ≤ 1e-15; fp32 logits 5.4e-7). Steady train epoch 69–70 s → 41–44 s, deterministic epoch with validation 45.9 s, peak VRAM 1.66 → 1.22 GB on the RTX 4050. Local HPO + finals estimated at ~5.5 h.
- **BiMamba-2:** unchanged pure-PyTorch SSD by default; the optional official `mamba_ssm` scan is used on a cloud GPU only after `scripts/verify_mamba2_equivalence.py` passes. Local HPO + finals estimated at ~17–20 h (Phase 1/2 epoch costs).
- **Cloud kit:** `cloud/` (bundle builder, runner, notebook, `split_checksums.json`) and `scripts/import_cloud_runs.py`; T4 runs are refused at non-bf16 precision unless the PI approves the deviation.

## 5f. Phase 4B-1a S4D HPO (Fold 9, `results/hpo/s4d_hpo.csv`)
- Noise-aware best macro AUROC 0.9022 (lr 7.01e-4, wd 1.01e-3, dropout 0.190, warmup 0, min_lr_ratio 0.0159); clean best 0.9041 (wd 4.95e-4, dropout 0.194). 5/10 noise-aware trials pruned; `warmup_epochs = 0` is on the search-space edge.
- 2.48 h wall-clock, epoch median 48.5 s (HPO mode), peak VRAM 1.22 GB, GPU ≤ 53 °C, zero standby stalls.
- 4B-1b projection: 6 finals ~2.2 h expected (script), ~2.2–3.3 h planning range, 4.4 h ceiling.

## 5g. Verified Fold-9 headline results — S4D (protocol D-38, max 50 epochs D-44; `results/tables/phase4b1_val_s4d_summary.md`)
| Metric | clean | noise_aware |
|---|---|---|
| Clean AUROC | 0.9030 ± 0.0006 | 0.9081 ± 0.0006 |
| 0 dB / −6 dB AUROC | 0.8262 / 0.7055 | 0.8944 / 0.8750 |
| Clean / 0 dB / −6 dB FAR@95 | 0.4154 / 0.6496 / 0.7262 | 0.4057 / 0.4705 / 0.5859 |
| −6 dB calibration slope | 0.5519 ± 0.2169 | 0.8502 ± 0.0821 |
- Clean-trained S4D is the most noise-fragile of the five models (lowest 0/−6 dB AUROC); its low −6 dB FAR comes with lost disease sensitivity (STTC 0.879, CD 0.925, HYP 0.607), and it drifts over-confident under noise (D-47). Noise-aware S4D sits within the baseline pack. 5-model table: `results/tables/phase4b1_val_5models.md`.

## 5h. Phase 4B-2 BiMamba-2 HPO (Fold 9, `results/hpo/bimamba2_hpo.csv`; local RTX 4050, chunked, D-57)
- Noise-aware best macro AUROC 0.9056 (trial 1: lr 1.33e-3, wd 5.63e-4, dropout 0.268, warmup 3, min_lr_ratio 5.85e-3); clean best 0.9092 (wd 4.95e-4, dropout 0.194). 5/10 noise-aware trials pruned, 0/4 clean; `warmup_epochs = 3` is on the search-space edge (as for the Transformer and Bi-LSTM).
- 7.45 h over 3 sessions, epoch median 153.25 s (HPO mode), peak VRAM 3.14 GB, GPU ≤ 64 °C, zero standby stalls (clean trial 3 slowed by interactive laptop use; timing only).
- Finals projection: 3 clean ~2.3–3.0 h, 3 noise-aware ~3.1–4.5 h, ceiling ~7.4 h per chunk.

## 5i. Verified Fold-9 headline results — BiMamba-2 (protocol D-38, max 50 epochs D-44; `results/tables/phase4b2_val_bimamba2_summary.md`)
| Metric | clean | noise_aware |
|---|---|---|
| Clean AUROC | 0.9071 ± 0.0003 | 0.9098 ± 0.0021 |
| 0 dB / −6 dB AUROC | 0.8566 / 0.7638 | 0.8976 / 0.8760 |
| Clean / 0 dB / −6 dB FAR@95 | 0.4240 / 0.7328 / 0.8581 | 0.4073 / 0.5232 / 0.6666 |
| −6 dB calibration slope | 0.975 ± 0.149 | 0.829 ± 0.043 |
- Clean-trained BiMamba-2 is clearly more noise-robust than clean-trained S4D (−6 dB AUROC 0.764 vs 0.706, disease sensitivity kept, slope near 1); noise-aware, the two SSMs converge (−6 dB AUROC 0.876 vs 0.875). Noise-aware BiMamba-2 has the highest −6 dB FAR of the six models (0.667 ± 0.101; ResNet18-1D lowest at 0.563), with −6 dB macro sensitivity 0.976 at the clean thresholds. Per-class sensitivity: `results/tables/phase4b2_sens_bimamba2.md`; 6-model table: `results/tables/phase4_val_6models.md`.
- Cost: deterministic epoch ~153 s (3.3× S4D), VRAM 3.13 GB, 6 finals 5.9 h; zero standby stalls.

## 5j. Phase 5A ablations (Fold 9; `results/tables/phase5a_val_*.md`; ablation runs `results/runs/ablation_*`)
- **Threshold policy (read-only):** `mixed_snr_fold9` locking lowers BiMamba-2's −6 dB FAR only 0.667 → 0.625 (−0.041 ± 0.040; macro sens 0.976 → 0.970); TCN −0.060, ResNet18-1D/Transformer slightly worse. Not a fix.
- **5A-1 `fa_asymmetric` (γ₊ 0, γ₋ 2, m 0.05), noise-aware:** FAR worse everywhere (−6 dB: ResNet18-1D 0.563 → 0.601, TCN 0.617 → 0.700), AUROC −0.002 to −0.005, calibration broken (−6 dB slope ~2.0, ECE ~0.18). H5 not supported for these two models.
- **5A-2 matched `bandpass_train`, clean:** −6 dB AUROC below inference-only filtering (ResNet18-1D 0.766 vs 0.790, TCN 0.794 vs 0.830); TCN's lower FAR (0.828) comes with HYP sens 0.607 and NORM 0.099. Band-pass harm is not a mismatch artefact.
- **5B `fa_asymmetric` on BiMamba-2 (D-59, `phase5_val_fa_loss_3models.md`):** −6 dB FAR@95 0.667 → 0.718 (Δ +0.051 ± 0.069, per seed +0.010/+0.013/+0.131; `mixed_snr_fold9` 0.625 → 0.662), −6 dB AUROC 0.876 → 0.874, −6 dB cal. slope 0.828 → 1.664, ECE 0.047 → 0.167; −6 dB macro sens 0.976 → 0.981. H5 not supported for any of the 3 models at the locked parameterisation (γ₋/m grid not searched — scope note).

## 5k. Phase 6B Fold-10 TEST results (`results/tables/phase6_test_*.md`; D-60, frozen Fold-9 thresholds, B = 2000)
- **F1/H1 (BiMamba-2 NA − ResNet18-1D NA):** −6 dB FAR@95 0.686 vs 0.568, Δ +0.118 [+0.065, +0.143], Holm p 0.004 (BiMamba-2 worse); −6 dB AUROC 0.8716 vs 0.8718 (n.s.); native-noisy and clean FAR n.s. **H1 not supported.**
- **F2/H2:** BiMamba-2 NA clean AUROC 0.9070 vs TCN clean 0.9089, Δ −0.0020, NI lower bound −0.0048 > −0.01. **Supported.**
- **F3/H4:** NA − clean −6 dB FAR from −0.135 (S4D) to −0.304 (TCN), all Holm p 0.006. **Supported.** Clean-trained −6 dB NORM sens 0.37–0.55.
- **F4/H5:** FA − BCE −6 dB FAR +0.036 (ResNet18-1D, n.s.), +0.077 (TCN), +0.043 (BiMamba-2) (both significantly worse); clean AUROC non-inferior. **Not supported.**
- Exploratory: BiMamba-2's −6 dB oracle FAR 0.566 ≈ ResNet18-1D 0.564, so its deficit is threshold shift (+0.120 vs +0.004); SNR-avg FAR BiMamba-2 0.485 (worst of 6 NA); `em` hardest single artifact; FA loss over-predicts (α ≈ −1.1) on Fold 10 as on Fold 9.

## 5l. Phase 7A (D-61; `results/tables/phase7_*.md`, `results/figures/`, `results/tables/latex/`)
- **Deployment (RTX 4050 bf16, per ECG):** GPU batch-1 latency 4.45 ms (TCN) to 31.37 ms (BiMamba-2); batch 64 0.080 ms (ResNet18-1D) to 2.739 ms (BiMamba-2); training 10.8 s/epoch (ResNet18-1D) to 153.3 s/epoch (BiMamba-2); CPU batch 1 4.03 ms (ResNet18-1D) to 243.5 ms (S4D). Pure-PyTorch SSM scans.
- **D-43 (Fold 9, 1D-Transformer NA):** −6 dB AUROC 0.850 / 0.856 / 0.853 and −6 dB FAR 0.627 / 0.603 ± 0.055 / 0.665 for warmup 3 / 5 / 8; no consistent trend beyond seed variability. Warmup 3 retained; Phase 6 results stand.
- **500 Hz:** records500 absent; BiMamba-2 at L = 5000 OOMs at batch 64 and spills at batch 32 (6 GB GPU); batch 16 ≈ 12.6 min/epoch GPU-only. Recommendation: No-Go (equal-treatment break + new data/noise pipeline); optional ResNet18-1D-only descriptive check at PI discretion.

## 5m. Phase 7B (D-62; EXPLORATORY post-hoc numbers in `results/tables/phase7_test_posthoc_exploratory.md`)
- **SNR-matched Fold-9 thresholds on Fold 10 at −6 dB (noise-aware):** BiMamba-2 FAR 0.686 (clean_fold9) → 0.554 vs oracle 0.566 (gap +0.120 → −0.012); TCN 0.654 → 0.500; pathology-macro sensitivity 0.939–0.949 (below the 0.95 target) for all six. BiMamba-2 − ResNet18-1D shrinks from +0.118 to +0.030. Confirmatory H1 verdict unchanged.
- **Recalibration (Fold-9 clean fit):** Platt repairs FA calibration on clean Fold 10 (α ≈ −1.1 → +0.005…+0.015, ECE 0.134–0.156 → 0.033–0.036, mean P → 0.257–0.258 vs prevalence 0.259); temperature cannot (intercept shift); −6 dB slope stays 1.40–1.77. FAR@95 invariant (max |Δ| = 0).
- **S4D CPU:** `aten::exp` = 87.5 % of self CPU time (per-forward SSM kernel regeneration).

## 6. Important paths
| What | Path |
|---|---|
| Decision log (D-01…D-60) | `docs/decision_log.md` |
| Phase reports | `docs/PHASE_*_REPORT.md` |
| Base configs | `configs/base_clean.yaml`, `configs/base_noise_aware.yaml` (all 6 architectures) |
| Tuned configs (frozen) | `configs/tuned/{resnet18,tcn,transformer1d}_{clean,noise_aware}.yaml` (max 40), `configs/tuned/{bilstm,s4d,bimamba2}_{clean,noise_aware}.yaml` (max 50) |
| Frozen data/noise config | `configs/phase1_data_noise.yaml`, `data/splits/nstdb_partitions.json` |
| HPO logs | `results/hpo/{resnet1d18,tcn,transformer1d,bilstm,s4d,bimamba2}_hpo.csv`, `results/hpo/trials/` (Optuna `.db` git-ignored) |
| Active final runs | `results/runs/final_<model>_<regime>_bce_s<seed>/` (7 files incl. `best.pt`; git-ignored) |
| Archived cosine runs (superseded, D-42) | `results/runs/_archive_cosine_resnet18/`; tables `results/tables/phase3a1_cosine_*`; logs `logs/_archive_cosine_resnet18/` |
| Superseded dirty run (kept) | `results/runs/_superseded_dirty/final_resnet1d18_clean_bce_s42/` |
| Aggregated tables | `results/tables/phase3a1_{val,train,sens}_resnet18.*`, `phase3a2_{val,train,sens}_tcn.*`, `phase3b1_{val,train,sens}_transformer1d.*`, `phase3b2_{val,train,sens}_bilstm.*`, `phase3a_val_cnn_baselines.{csv,md}`, `phase3_val_baselines.{csv,md}`, `phase4b1_{val,train,sens}_s4d.*`, `phase4b2_{val,train,sens}_bimamba2.*`, `phase4_val_6models.{csv,md}` (cumulative, all 6), `phase3a1b_before_after_resnet18.md` |
| Phase 1 benchmark (epoch time / VRAM, all models) | `results/tables/phase1_epoch_benchmark.json`, `docs/computational_feasibility.md` |
| Exit-crash evidence | `logs/phase2_exit_crash_evidence.txt` |
| Code | `src/data/` (ptbxl, noise_injector, dataset, seal), `src/preprocessing/filters.py`, `src/models/` (registry), `src/evaluation/` (metrics, thresholding, bootstrap, report), `src/training/` (trainer, schedule, losses), `src/utils/` (run_io, seed) |
| Cloud kit (Phase 4) | `cloud/build_bundle.py`, `cloud/run_cloud_phase4.py`, `cloud/phase4_ssm_runner.ipynb`, `cloud/split_checksums.json`, `scripts/verify_mamba2_equivalence.py`, `scripts/import_cloud_runs.py`; bundles go to `cloud/dist/` (git-ignored) |
| Ablations (Phase 5) | `configs/ablations/` (from `scripts/make_ablation_configs.py`), `experiments/run_ablation.py`, `experiments/phase5a_tables.py`, tables `results/tables/phase5a_*`, `results/tables/phase5_{val,train}_fa_loss_3models.*` |
| Phase 6 (D-60) | `experiments/eval_test_fold10.py` (only Fold-10 entry point), `experiments/phase6_stats.py`, `experiments/phase6_diagnostics.py`, plan `src/evaluation/phase6_plan.py`, engine `src/evaluation/phase6.py`, `experiments/phase6_tables.py`; Fold-9 diagnostics `results/tables/phase6a_val_diag_*`; Fold-10 tables `results/tables/phase6_test_{confirmatory,exploratory,6models,diag_*}.*`; per-run `test_preds.npz` / `test_metrics.json` (git-ignored npz) |
| Entry points | `experiments/train.py`, `experiments/hpo.py`, `experiments/run_final.py`, `experiments/aggregate_val.py`, `experiments/compare_protocols.py`, `experiments/compare_baselines.py`, `experiments/inspect_run.py` |

## 7. Known limitations (to report)
1. Clean Fold-9 AUROC ≈ 0.906 vs published ≈ 0.928–0.930 (Strodthoff et al. 2021, Fold 10, 2.5 s crops + multi-crop test). Not directly comparable (D-39); not an LR artefact (3A-1b).
2. 100 Hz (50 Hz Nyquist) removes EMG energy above 50 Hz, so the `ma` stress is milder. 500 Hz arm NO-GO (D-62): infeasible under equal treatment on the 6 GB GPU (BiMamba-2 L = 5000 cannot run batch 64).
3. Synthetic NSTDB noise only. PTB-XL native noise is mild (flagged ≈ unflagged AUROC). No prospective or wearable data.
4. Per-lead effective SNR is uneven under the single-gain definition.
5. Small NSTDB test pool (~239 s per channel and type). HYP thresholds are unstable (bootstrap CI widths up to ~108% of the threshold in Phase 2 smoke runs).
6. Pure-PyTorch SSM implementations; official `mamba-ssm` kernels are Linux-only (D-09).
7. Laptop timing varies up to ~2× (thermal state, background apps). Windows Modern Standby stalled the 3A-2 batch; since 3B-1, `src/utils/keep_awake.py` guards HPO and final batches. 3B-1 and the 3B-2 finals had zero stalls, but one 13-minute stall still happened during 3B-2 HPO (trial 8, epoch 1; probably lid or power policy overriding the guard). Only timing was affected. For 3A-2, compare median epoch time, not wall-clock.
8. The shared HPO space caps warmup at 3 epochs and lr at 3e-3. The Transformer's best trials all chose warmup 3, and the Bi-LSTM chose warmup 3 with lr 2.86e-3. Equal treatment was kept (D-43); the Phase 7A warmup 5/8 check showed no consistent benefit (warmup 3 adequate).
9. ~~BiMamba-2 on Colab with Colab's torch build (D-56).~~ Retired by D-57: BiMamba-2 runs locally on the RTX 4050 with torch 2.11.0+cu128 and bf16, like the other five models. Its pure-PyTorch SSD backend is used (no official `mamba-ssm` kernels on Windows; see item 6). It also runs in chunks: HPO sessions resume the same Optuna study with the saved sampler state.

## 8. Roadmap
Approved or explicitly scheduled by the PI:
- **3A-2:** TCN — done.
- **3B-1:** 1D-Transformer — done.
- **3B-2:** Bi-LSTM — done (awaiting PI review).
- **4A:** S4D profiling, cloud kit, import harness — done, approved (D-53).
- **4B-1a:** S4D HPO (local) — done, approved.
- **4B-1b:** S4D 6 deterministic final runs (local) — done, approved (D-55).
- **4B-2a:** Colab pre-upload audit + bundle — done; Colab placement superseded by D-57 (kit kept for Phase 7).
- **4B-2.1:** BiMamba-2 local noise-aware HPO trials 0–4 (D-57) — done, approved.
- **4B-2.2a / 4B-2.2b:** noise-aware trials 5–9 + 4 clean trials, tuned configs committed — done, approved.
- **4B-2.3 / 4B-2.4:** 3 clean, then 3 noise-aware deterministic finals (same clean commit) + 6-model comparison — done, approved. **Phase 4 complete.**
- **4 (gate):** approved (D-58).
- **5A:** threshold-policy audit + FA-loss and bandpass_train ablations on ResNet18-1D/TCN — done, approved (D-59).
- **5B:** BiMamba-2 `fa_asymmetric` noise-aware (3 seeds; no BiMamba-2 `bandpass_train`, D-59) — done, approved. **Phase 5 complete.**
- **6A:** pre-unlock engine, D-60 preregistration draft, dry runs — done, approved (D-60 adopted).
- **6B:** one-time audited Fold-10 unlock, frozen-threshold inference (51 runs + single-noise), confirmatory/exploratory statistics, diagnostics, 6-model test table — done, approved.
- **7A:** deployment profiling, D-43 warmup check (Fold 9), 500 Hz feasibility probe, publication figures + LaTeX tables — done, approved (D-62).
- **7B:** 500 Hz NO-GO; full SNR grid; exploratory post-hoc check; manuscript handoff package — done (awaiting PI review). **Experiments & Artifacts Complete — Ready for Manuscript Drafting.**
- **8:** IEEEtran manuscript draft + number audit — done (awaiting PI review).
- **8B:** author metadata, 21 verified references, Overleaf zip — done (awaiting PI review).
- **8C:** last 8 references verified (0 `% TODO_VERIFY_BIB`), local TinyTeX compile, layout polish — done (awaiting PI review). **Final Compiled PDF Complete.**
- **9A:** reviewer concerns 2 (FAR terminology) and 3 (pre-specification framing, public-repository readiness), D-63, zero numerical changes - done (awaiting PI review).
- **9B.1:** blind SQI/SNR routing, Fold-9 gate GO, Georgia harness and D-64 draft - done (awaiting PI review).
- **9B.1b:** D-64 approved and locked (table hashes, frozen-artifact digests, E1-E4 stats script) - done.
- **9B.2:** G12EC download (20,688 files, SHA-256 verified), ONE audited `--allow-external-eval` run at `a9d802c`, E1-E4 statistics, fig6/tab6, manuscript external-validation sections, D-65 - done, approved (`55ec0d8`).
- **10:** Elsevier BSPC submission package in `submission_bspc/` (manuscript/ untouched) - done (awaiting PI review). No further external or Fold-10 evaluation without a new decision.
- **6:** also the architecture-dependent calibration-drift analysis (D-47).
- **6:** Fold-10 unsealing; test CIs with joint Fold-9 threshold re-locking + Fold-10 patient resampling (Phase 2 rec. 3).
- **7:** Transformer warmup 5/8 sensitivity check (D-43); BiMamba-1 vs official Linux `mamba-ssm` kernel equivalence and latency; 500 Hz check on top models at 0 and −6 dB with 50 Hz notch.

Implied by the protocol but **not yet scheduled by the PI** (phase numbers to be confirmed):
- FA-aware loss on the remaining architectures (Transformer, Bi-LSTM, S4D) and any Fold-9 tuning of γ₋/m (not scheduled; 5A result negative).
- Ablations (held-out `em`, ρ = 0.5 correlated noise, per-lead/QRS SNR, denoise-then-classify).
- Efficiency profiling.
- Statistical testing (Holm-corrected paired patient bootstrap).
- Manuscript (Phases 8–9).

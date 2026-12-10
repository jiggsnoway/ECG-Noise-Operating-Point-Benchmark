# Reproducibility and artifact map

Noise-stress, FAR-controlled multi-label ECG benchmark (PTB-XL superclasses, NSTDB noise; selective SSMs vs baselines).
Status, phase history and per-phase commits are in `PROJECT_STATUS.md` (section 3). The rationale for every
protocol choice is in `docs/decision_log.md` (D-01 … D-63). Headline numbers for writing: `docs/MANUSCRIPT_NUMBERS.md`.

Terminology (D-63): **clean-locked FAR** ($\mathrm{FAR}_{\tau_{95}}$) = macro false-alarm rate (MI/STTC/CD/HYP) at
per-class thresholds frozen at 95 % sensitivity on clean Fold 9, read with the realised test sensitivity; also
mixed-SNR-locked and Fold-9 SNR-matched FAR. **Oracle FAR@95%** (iso-sensitivity) is only the in-sample Fold-10
reference. CSV columns keep their historical names (`far95`, `far95_macro_*`). The confirmatory analysis was
**internally pre-specified prior to test unlock** (local Git history), not deposited in an external registry.

## 1. Stack
| Item | Value (source) |
|---|---|
| OS | Windows 11 (`env_meta.json` → `platform`) |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB (`env_meta.json`, `results/tables/phase7_deployment_profile_meta.json`) |
| CPU (profiling) | AMD Ryzen 7 7735HS, 8 torch threads (`phase7_deployment_profile_meta.json`) |
| Python / PyTorch / CUDA | 3.12.10 / 2.11.0+cu128 / 12.8 (`env_meta.json`); all pins in `requirements.lock.txt` |
| Precision | bf16 autocast for all six architectures (D-49, D-53); deterministic finals (D-38) |
| SSM backends | S4D: fused FFT convolution; BiMamba-2: pure-PyTorch SSD scan (D-52, D-57; official `mamba-ssm` kernels are Linux-only) |

Environment: `python -m venv .venv` then `.venv\Scripts\pip install -r requirements.lock.txt`. git is not on PATH in
agent shells on the development machine (see `CLAUDE.md`).

## 2. Data
- PTB-XL v1.0.3 (files verified against SHA256SUMS, `docs/PHASE_1_REPORT.md`), 100 Hz records (`data/raw/ptb-xl/records100/`); 500 Hz records were not used (D-62, No-Go).
- MIT-BIH Noise Stress Test Database v1.0.0 (bw, ma, em) at 360 Hz, split in time into train / val / test partitions
  with 30 s guards (`data/splits/nstdb_partitions.json`, D-60 (2)); Fold 10 noise comes only from the test partition.
- Folds 1–8 train, Fold 9 validation (early stopping, threshold locking), Fold 10 test (one audited unlock).
- Data, checkpoints, prediction files and `results/runs/` are git-ignored (CLAUDE.md rule 9).

## 3. Fold-10 seal audit trail
1. Phases 0–5: Fold 10 sealed (`src/data/seal.py`; `--allow-sealed-test` never passed).
2. `eec3e74` (Phase 6A): evaluation engine and the D-60 analysis-plan draft (the decision log calls it the
   "preregistration"; D-63 clarifies it is an internal pre-specification); analysis plan frozen in
   `src/evaluation/phase6_plan.py`.
3. `94a5d69` (Phase 6B): PI sign-off of D-60 and the single authorised unlock,
   `experiments.eval_test_fold10 --split test --allow-sealed-test --include-single-noise` over 51 frozen runs.
   `logs/test_unlock_audit.log` holds exactly that one entry; SHA-256
   `318cb9536129f2bbbf197a376e63b52ce535c0faf93dca41061c8c044442e200` (checked by
   `tests/test_phase6_eval.py`, `tests/test_phase7a_sensitivity.py`, `tests/test_phase7_artifacts.py`).
4. Phase 7A/7B: no Fold-10 inference. Fold-10 numbers come only from the stored `test_preds.npz` /
   `test_metrics.json` of step 3, read-only (D-61, D-62).
5. `logs/` is git-ignored, so a byte-identical, read-only copy of the one-line audit record is tracked at
   `docs/test_unlock_audit_record.txt` (no end-of-line conversion, `.gitattributes`). The original
   `logs/test_unlock_audit.log` is never edited.

### Verifying the pre-unlock chronology from a public clone
The protocol was pre-specified internally (local Git commits), not in an external timestamped registry, so the
chronology is checked from the released, un-squashed history:
```powershell
git clone <public repository URL>; cd <repository>
git log --oneline --reverse                       # full history; must not be squashed or rewritten
git merge-base --is-ancestor eec3e74 94a5d69; $?  # True: analysis plan (Phase 6A) precedes the unlock commit
git log --format="%h %ad %s" --date=iso -- src/evaluation/phase6_plan.py   # plan frozen before 94a5d69
git show 94a5d69 --stat                           # the unlock commit (PI sign-off of D-60)
Get-FileHash docs\test_unlock_audit_record.txt -Algorithm SHA256
#   expect 318CB9536129F2BBBF197A376E63B52CE535C0FAF93DCA41061C8C044442E200
Get-Content docs\test_unlock_audit_record.txt     # one line: timestamp, commit=94a5d69..., runs=51
```
Every `results/runs/<exp_id>/env_meta.json` (released with the archived results, e.g. on Zenodo) records the
exact commit and `dirty: false`, so each frozen run can be placed in the history relative to `eec3e74` and
`94a5d69`. `tests/test_phase7_artifacts.py` and `tests/test_phase8_manuscript.py` check the audit-log hash.

## 4. Rebuilding the results
```powershell
# training (per architecture; see CLAUDE.md for the full workflow): HPO, then 6 deterministic finals
.\.venv\Scripts\python.exe -u -m experiments.hpo --model tcn --stage noise_aware --n-trials 10
.\.venv\Scripts\python.exe -u -m experiments.run_final --model tcn
# Phase 6B Fold-10 statistics and diagnostics from the stored test predictions (no unlock)
.\.venv\Scripts\python.exe -m experiments.phase6_stats
.\.venv\Scripts\python.exe -m experiments.phase6_diagnostics --split test
.\.venv\Scripts\python.exe -m experiments.phase6_tables
# Phase 7
.\.venv\Scripts\python.exe -u -m experiments.profile_deployment
.\.venv\Scripts\python.exe -u -m experiments.probe_500hz
.\.venv\Scripts\python.exe -u -m experiments.run_sensitivity
.\.venv\Scripts\python.exe -m experiments.phase7_warmup_table
.\.venv\Scripts\python.exe -m experiments.phase7_snr_grid
.\.venv\Scripts\python.exe -m experiments.phase7_posthoc_check
.\.venv\Scripts\python.exe -m experiments.profile_s4d_cpu
.\.venv\Scripts\python.exe -m experiments.generate_phase7_artifacts
.\.venv\Scripts\python.exe -m experiments.make_manuscript_numbers
# verification (must be 100 % green, 0 skipped)
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```
Never re-run the Fold-10 unlock (CLAUDE.md rule 1).

## 5. Artifact map
Commit provenance of each artifact: `git log --oneline -- <path>`. Figures and LaTeX tables are generated, never
hand-edited; `tests/test_phase7_artifacts.py` regenerates every `.tex` and `docs/MANUSCRIPT_NUMBERS.md` and requires
an exact (line-ending-normalised) match.

### Figures (`results/figures/`, `.pdf` + 300 DPI `.png`)
| Artifact | Content | Source tables | Command |
|---|---|---|---|
| `fig1_snr_degradation` | macro-AUROC and clean-locked FAR over clean + 24…−6 dB, clean-trained vs noise-aware, ± seed SD | `phase6_test_snr_grid.csv` | `phase7_snr_grid`, then `generate_phase7_artifacts` |
| `fig2_threshold_shift_and_sensitivity` | (a) −6 dB clean-locked FAR vs Oracle FAR@95% (iso-sensitivity); (b) per-class sensitivity heatmap at −6 dB | `phase6_test_diag_oracle.csv`, `phase6_test_diag_sensitivity.csv` | `generate_phase7_artifacts` |
| `fig3_single_noise_and_calibration` | single-artifact FAR; ECE and slope vs SNR; FA probability shift | `phase6_test_6models.csv`, `phase6_test_diag_calibration.csv` | `generate_phase7_artifacts` |
| `fig4_pareto_efficiency` | −6 dB FAR / AUROC vs GPU batch-1 latency | `phase6_test_6models.csv`, `phase7_deployment_profile.csv` | `generate_phase7_artifacts` |
| `fig5_confirmatory_forest` | the 17 D-60 confirmatory contrasts | `phase6_test_confirmatory.csv` | `generate_phase7_artifacts` |
| `fig6_external_georgia` | GEORGIA G12EC (separate cohort): (a) -6 dB clean-locked vs blind-routed vs Georgia oracle FAR, (b) E1-E4 forest | `phase9b2_external_6models.csv`, `phase9b2_external_confirmatory.csv` | `phase9b_external_tables`, then `generate_phase7_artifacts` |

### LaTeX tables (`results/tables/latex/`, booktabs)
| Artifact | Content | Source tables | Command |
|---|---|---|---|
| `tab1_confirmatory_d60.tex` | 17 confirmatory contrasts (Δ, 95 % CI, Holm p, decision) | `phase6_test_confirmatory.csv` | `generate_phase7_artifacts` |
| `tab2_fold10_6models.tex` | 6 models × 2 regimes, AUROC, FAR, per-class sensitivity at −6 dB | `phase6_test_6models.csv` | `generate_phase7_artifacts` |
| `tab3_ablations_and_oracle.tex` | FA loss (F4), band-pass training (X5), frozen vs oracle thresholds | `phase6_test_confirmatory.csv`, `phase6_test_exploratory.csv`, `phase6_test_diag_oracle.csv` | `generate_phase7_artifacts` |
| `tab4_deployment_profile.tex` | params, checkpoint, GPU/CPU latency, VRAM, training cost | `phase7_deployment_profile.csv` (+ `_meta.json`) | `profile_deployment`, then `generate_phase7_artifacts` |
| `tab5_posthoc_exploratory.tex` | EXPLORATORY: SNR-matched Fold-9 thresholds; FA-model recalibration | `phase7_test_posthoc_exploratory.csv` | `phase7_posthoc_check`, then `generate_phase7_artifacts` |
| `tab6_external_georgia.tex` | GEORGIA G12EC: 6 models x 2 regimes, AUROC, clean-locked / blind-routed / oracle FAR, sensitivity | `phase9b2_external_6models.csv`, `phase9b2_external_cohort.csv` | `phase9b_external_tables`, then `generate_phase7_artifacts` |
| `tabA4_georgia_crosswalk.tex` | Georgia SNOMED-CT -> PTB-XL crosswalk | `configs/external/georgia_snomed_map.yaml` | `scripts/sync_manuscript_assets.py` |
| `tabA5_georgia_mi_posthoc.tex` | POST HOC: MI Clopper-Pearson CIs, MI-excluded sensitivity | `phase10_georgia_mi_posthoc.csv` | `phase10_mi_posthoc`, then `scripts/sync_manuscript_assets.py` |

### Result tables (`results/tables/`)
| Table | Producer | Reads |
|---|---|---|
| `phase6_test_{confirmatory,exploratory}.*`, `phase6_test_meta.json` | `experiments.phase6_stats` | stored `test_preds.npz`, `val_preds.npz` |
| `phase6_test_diag_{calibration,sensitivity,thresholds,oracle}.*` | `experiments.phase6_diagnostics --split test` | stored predictions / metrics |
| `phase6_test_6models.*` | `experiments.phase6_tables` | stored `test_metrics.json` |
| `phase6_test_snr_grid.*` | `experiments.phase7_snr_grid` | stored `test_metrics.json` (read-only, D-62) |
| `phase7_deployment_profile.*` | `experiments.profile_deployment` | `best.pt` (seed 42 noise-aware), training tables |
| `phase7_500hz_probe.*` | `experiments.probe_500hz` | synthetic input only |
| `phase7_val_transformer_warmup.*` | `experiments.phase7_warmup_table` | Fold-9 `val_metrics.json`, `env_meta.json` |
| `phase7_test_posthoc_exploratory.*` | `experiments.phase7_posthoc_check` | stored `val_preds.npz`, `test_preds.npz`, `thresholds_fold9.json` (read-only) |
| `phase7_s4d_cpu_profile.*` | `experiments.profile_s4d_cpu` | `final_s4d_noise_aware_bce_s42/best.pt` |
| `phase9b1_val_blind_sqi_*`, `results/sqi/*` | `experiments.train_blind_sqi`, `experiments.eval_blind_sqi_fold9` | Folds 1-8 / Fold 9 + NSTDB train / val partitions |
| `phase9b2_external_{confirmatory,summary,sensitivity}.*` | `experiments.phase9b_external_stats` (locked at `a9d802c`) | `results/external/georgia/` (git-ignored, from the single audited run) |
| `phase9b2_external_{6models,cohort}.csv` | `experiments.phase9b_external_tables --vram-log logs/phase9b2_vram.log` | same saved predictions (descriptive, both regimes) |
| `phase10_georgia_mi_posthoc.{csv,md}` | `experiments.phase10_mi_posthoc` (POST HOC, exploratory) | same saved Georgia predictions (read-only); feeds appendix Table `tabA5` / Supplementary Table S5 |

Georgia (D-65): `experiments.eval_external_georgia --data-dir data/external/georgia --allow-external-eval` ran once at
`a9d802c` (refuses a dirty tree; one line in `logs/external_eval_audit.log`, tracked copy
`docs/external_eval_audit_record.txt`, SHA-256 `834aceb7...f34e`). It must not be re-run. The 20,688 downloaded
files matched the PhysioNet `SHA256SUMS.txt` manifest.

### Documents
| Document | Content |
|---|---|
| `docs/MANUSCRIPT_NUMBERS.md` | every headline number with its source CSV (script-generated) |
| `docs/PHASE_6B_REPORT.md` | Fold-10 confirmatory and exploratory results |
| `docs/PHASE_7A_REPORT.md`, `docs/PHASE_7B_REPORT.md` | deployment, D-43, 500 Hz, figures, post-hoc check |
| `docs/decision_log.md` | all protocol decisions (D-60 analysis plan, D-61, D-62, D-63 terminology and pre-specification framing) |
| `docs/test_unlock_audit_record.txt` | tracked byte-identical copy of the one-line Fold-10 unlock audit record |

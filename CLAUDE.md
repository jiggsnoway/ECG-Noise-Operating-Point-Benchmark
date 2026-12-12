# CLAUDE.md — Operational guardrails

Read `PROJECT_STATUS.md` first for the current state, the next phase and headline results. The full rationale is in `docs/decision_log.md`.

## Environment (Windows 11, PowerShell, RTX 4050 6 GB)
- Python: project venv only. Run `.\.venv\Scripts\python.exe` and never modify the global Python.
- git is **not on PATH** in agent shells. Use `& "C:\Program Files\Git\cmd\git.exe" <args>`.
- PyTorch 2.11.0+cu128. Pinned versions are in `requirements.lock.txt`; re-freeze after any install.
- Close GPU-using apps (games, launchers) before training. GPU temperature is logged in `env_meta.json`.

## Commands
```powershell
# full test suite (~5 min; must be 100% green before any run batch)
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider

# HPO for one architecture (resume-safe; Optuna DB in results/hpo/)
.\.venv\Scripts\python.exe -u -m experiments.hpo --model tcn --stage noise_aware --n-trials 10
.\.venv\Scripts\python.exe -u -m experiments.hpo --model tcn --stage clean --n-trials 4 --project-final
#   -> writes configs/tuned/<short>_{noise_aware,clean}.yaml and results/hpo/<model>_hpo.csv
# chunked (D-57): pause/resume the same study; the tuned config is written only at the full budget
.\.venv\Scripts\python.exe -u -m experiments.hpo --model bimamba2 --stage noise_aware --stop-after-trials 5

# 6 deterministic final runs (seeds 42/123/456 x clean/noise_aware; skips verified runs)
.\.venv\Scripts\python.exe -u -m experiments.run_final --model tcn *> logs\final_tcn_driver.log
#   --regime clean | noise_aware runs one regime's 3 seeds (both chunks must launch from one clean commit)

# Phase 5 ablations (D-58): tuned config with ONE key changed (configs/ablations/), run ids ablation_*
.\.venv\Scripts\python.exe scripts\make_ablation_configs.py --check
.\.venv\Scripts\python.exe -u -m experiments.run_ablation --models resnet1d18 tcn --ablations fa_loss bandpass_train *> logs\phase5a_ablations.log
.\.venv\Scripts\python.exe -u -m experiments.run_ablation --models bimamba2 --ablations fa_loss *> logs\phase5b_bimamba2_fa.log   # 5B (D-59)
.\.venv\Scripts\python.exe -m experiments.phase5a_tables --only fa_loss_3models   # -> results/tables/phase5_val_fa_loss_3models.*

# Phase 6A (D-60, Fold 10 still sealed): inventory, Fold-9 replay, synthetic stats dry run, Fold-9 diagnostics
.\.venv\Scripts\python.exe -m experiments.eval_test_fold10 --inventory-only            # 51 runs, exit 0 = ready
.\.venv\Scripts\python.exe -u -m experiments.eval_test_fold10 --split val --include-single-noise --report <scratch>\dry.json *> logs\phase6a_dryrun_fold9.log
.\.venv\Scripts\python.exe -m experiments.phase6_stats --synthetic --n-boot 200 --out <scratch dir>
.\.venv\Scripts\python.exe -m experiments.phase6_diagnostics --split val               # -> results/tables/phase6a_val_diag_*
# Phase 6B: DONE 2026-12-08 (the one authorised unlock, commit 94a5d69; audit log has 1 entry). NEVER re-run the unlock.
#   Fold-10 tables only (read stored test_preds/test_metrics, no seal): phase6_stats, phase6_diagnostics --split test, phase6_tables
#   .\.venv\Scripts\python.exe -u -m experiments.eval_test_fold10 --split test --allow-sealed-test [--include-single-noise]
#   .\.venv\Scripts\python.exe -m experiments.phase6_stats ; .\.venv\Scripts\python.exe -m experiments.phase6_diagnostics --split test

# Phase 7A (D-61, no Fold-10 access): profiling, 500 Hz probe, D-43 warmup check (Fold 9), figures + LaTeX
.\.venv\Scripts\python.exe -u -m experiments.profile_deployment        # -> results/tables/phase7_deployment_profile.*
.\.venv\Scripts\python.exe -u -m experiments.probe_500hz               # -> results/tables/phase7_500hz_probe.*
.\.venv\Scripts\python.exe -u -m experiments.run_sensitivity *> logs\phase7a_warmup_check.log   # 6 sensitivity_* runs
.\.venv\Scripts\python.exe -m experiments.generate_phase7_artifacts    # -> results/figures/, results/tables/latex/

# Phase 7B (D-62, read-only over stored Fold-10 outputs; no inference, no writes to results/runs/)
.\.venv\Scripts\python.exe -m experiments.phase7_snr_grid            # -> results/tables/phase6_test_snr_grid.* (fig1)
.\.venv\Scripts\python.exe -m experiments.phase7_posthoc_check       # EXPLORATORY -> phase7_test_posthoc_exploratory.*
.\.venv\Scripts\python.exe -m experiments.profile_s4d_cpu            # -> phase7_s4d_cpu_profile.*
.\.venv\Scripts\python.exe -m experiments.generate_phase7_artifacts  # fig1-5 + tab1-5 (run after the two above)
.\.venv\Scripts\python.exe -m experiments.make_manuscript_numbers    # -> docs/MANUSCRIPT_NUMBERS.md (artifact map: REPRODUCIBILITY.md)

# Phase 8 (manuscript, no experiments): sync generated figures/tables into manuscript/, then audit every number
.\.venv\Scripts\python.exe scripts\sync_manuscript_assets.py         # --check = verify only
.\.venv\Scripts\python.exe scripts\audit_manuscript_numbers.py       # must print AUDIT PASSED
.\.venv\Scripts\python.exe scripts\package_overleaf_zip.py           # -> manuscript_overleaf.zip (git-ignored)
.\.venv\Scripts\python.exe scripts\build_manuscript_pdf.py           # 8C: TinyTeX (%APPDATA%\TinyTeX) pdflatex->bibtex->2x pdflatex in a temp dir
#   -> manuscript/main.pdf + ECG_Noise_Robustness_Benchmark_Paper.pdf (both git-ignored); exit 1 on errors/undefined refs/overfull >10pt

# Phase 9B.1 (D-64 draft, Fold 9 only, no Fold-10, no external data): blind SQI estimator + Fold-9 routing gate
.\.venv\Scripts\python.exe -u -m experiments.train_blind_sqi *> logs\phase9b1_train_sqi.log   # -> results/sqi/
.\.venv\Scripts\python.exe -m experiments.eval_blind_sqi_fold9   # -> results/tables/phase9b1_val_blind_sqi_*, results/sqi/fold9_snr_thresholds.json
# Phase 9B.2: DONE 2026-12-09 (D-65). The single audited Georgia run at a9d802c is USED UP: NEVER re-run --allow-external-eval.
#   logs/external_eval_audit.log = docs/external_eval_audit_record.txt (1 line, sha 834aceb7...f34e); check it with the Fold-10 log at every gate.
#   Read-only over results/external/georgia/ (git-ignored):
#   .\.venv\Scripts\python.exe -m experiments.phase9b_external_stats    # -> results/tables/phase9b2_external_{confirmatory,summary,sensitivity}.*
#   .\.venv\Scripts\python.exe -m experiments.phase9b_external_tables --vram-log logs\phase9b2_vram.log   # -> phase9b2_external_{6models,cohort}.csv
#   .\.venv\Scripts\python.exe -m experiments.generate_phase7_artifacts # also fig6/tab6 (fig1-5, tab1-5 unchanged)

# Phase 10 (BSPC submission, no experiments; never edit manuscript/): generated package in submission_bspc/
.\.venv\Scripts\python.exe scripts\generate_bspc_graphical_abstract.py   # -> BSPC_Graphical_Abstract.{png,tiff,pdf}
.\.venv\Scripts\python.exe scripts\build_bspc_package.py                 # sources, docx/txt, 2 PDFs, flat zip (--check)
.\.venv\Scripts\python.exe scripts\audit_bspc_package.py                 # must print BSPC AUDIT PASSED
.\.venv\Scripts\python.exe -m experiments.phase10_mi_posthoc                  # POST HOC (D-66): Georgia MI CIs, MI-excluded sens (stored preds only)
.\.venv\Scripts\python.exe scripts\build_anonymized_package.py            # double-anonymized copies -> submission_anonymized/ (must print ANONYMIZED PACKAGE PASSED)
.\.venv\Scripts\python.exe scripts\build_arxiv_package.py                 # arXiv: plain article class -> arxiv_submission/ (must print ARXIV PACKAGE PASSED)

# aggregate (val, train, per-class sensitivity tables)
.\.venv\Scripts\python.exe -m experiments.aggregate_val --model tcn --tag phase3a2

# single run / smoke / HPO-trial mode
.\.venv\Scripts\python.exe -m experiments.train --config configs/base_noise_aware.yaml --model resnet1d18 --epochs 2 --smoke-test
.\.venv\Scripts\python.exe -m experiments.train --config configs/base_noise_aware.yaml --model tcn --hpo-trial

# Phase 4 cloud kit (SSM arm): bundle a clean commit, run on Kaggle/Colab, validate + import the export
.\.venv\Scripts\python.exe cloud\build_bundle.py                       # -> cloud/dist/ecg_bundle_<commit>.tar.gz
.\.venv\Scripts\python.exe scripts\import_cloud_runs.py <export.tar.gz> --dry-run
#   precision: bf16 only (D-49); T4 = deviation needing PI approval. BiMamba-2 backend via ECG_SSM_BACKEND (D-52)

# inspect a run
.\.venv\Scripts\python.exe -m experiments.inspect_run results/runs/<exp_id>
```
Model names: `resnet1d18`, `bilstm`, `tcn`, `transformer1d`, `s4d`, `bimamba2` (`bimamba` = Mamba-1, for Phase 7 only).
Long jobs: run in the background, redirect output to `logs/*.log` (git-ignored), and wait on an exit-marker file.

## Hard rules (non-negotiable)
1. **Fold 10 was unlocked ONCE in Phase 6B (D-60, audit entry at 94a5d69); no further Fold-10 inference without a new PI decision.** Never pass `--allow-sealed-test`; never build `PTBXLNoiseDataset(split="test")`. That unlock (`experiments.eval_test_fold10 --split test --allow-sealed-test`, PI sign-off of D-60) is used up; `src/evaluation/phase6_plan.py` is the frozen analysis plan. All tuning, early stopping and threshold locking use Fold 9 only. `logs/test_unlock_audit.log` must contain exactly that one entry (never delete or edit it); check it at every phase gate.
2. **Provenance (D-41).** `git commit` all code and config changes **before** launching final runs; `git status --porcelain` must be empty at launch. **While a training batch is running, do not create or edit any non-ignored file in the repo.** Draft new scripts in the scratchpad and move them in after the batch exits. Every `env_meta.json` must show the exact commit with `dirty: false`; if one doesn't, move that run aside (never delete it) and re-run it.
3. **No cuDNN multi-layer RNN dropout on Windows (D-28).** `nn.LSTM/GRU(num_layers>1, dropout>0)` crashes the process at shutdown with `0xC0000409` (reported as "exit code 9"). Use stacked single-layer RNNs with an explicit `nn.Dropout` between them. `tests/test_phase2_engine.py` enforces this.
4. **Per-class sensitivity always accompanies FAR@95%Sens (D-40; in the manuscript, figures and tables this frozen-threshold value is called clean-locked FAR, $\mathrm{FAR}_{\tau_{95}}$, and "oracle FAR@95%" is reserved for the in-sample Fold-10 oracle, D-63; never write "preregistered", the plan was internally pre-specified):** NORM, MI, STTC, CD, HYP at clean, 0 dB and −6 dB at minimum. Macro FAR is over MI/STTC/CD/HYP.
5. **Never fabricate** metrics, citations, results or dataset facts. Read every number from the artifacts (`results/runs/*/val_metrics.json`, `results/tables/*.csv`, `results/hpo/*.csv`). Mark anything unverified `[UNVERIFIED]`. Tables and figures are generated by scripts, never hand-typed.
6. **Stop at every phase gate.** Report, then wait for explicit PI approval. Do not start the next architecture or phase on your own initiative.
7. **Locked protocol; do not change it without PI approval and a decision-log entry:**
   - full 10 s single-pass input at 100 Hz, no crops (D-39);
   - NSTDB temporal split + 9-electrode projection + single-gain 12-lead SNR;
   - 3 seeds (42/123/456);
   - HPO: 15-epoch cosine trials, 10 noise-aware + 4 clean;
   - finals: warmup + ReduceLROnPlateau (0.5 / 3 / 1e-6), early stop 9, max 50 epochs (D-44; ResNet18/TCN/Transformer ran under max 40, all early-stopped ≤ 37), deterministic (D-38);
   - equal treatment of all architectures.
8. Don't modify frozen artifacts: `data/raw/`, `data/splits/nstdb_partitions.json`, `configs/phase1_data_noise.yaml`, existing `configs/tuned/*.yaml`, or results of completed runs. Superseded runs go to `results/runs/_archive_*` or `_superseded_*`.
9. Never commit data, checkpoints (`*.pt`), prediction files (`*.npz`), Optuna DBs or `results/runs/`. These are already in `.gitignore`.
10. Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Phase workflow (per architecture)
1. `pytest` green, then commit, then check that `git status` is clean.
2. HPO, noise-aware stage (10 trials), then HPO clean stage (4 trials). Tuned configs are written to `configs/tuned/`.
3. Commit the tuned configs and HPO CSV **before** step 4.
4. `run_final` (6 runs). Verify every run: exit 0, all 6 files, `dirty: false`.
5. `aggregate_val` with the phase tag, run `pytest` again (the round trip uses the latest run), write `docs/PHASE_<x>_REPORT.md`, commit.
6. Confirm the audit log still holds exactly the one Phase 6B entry, then STOP and report.

## Run directory contract (`results/runs/<exp_id>/`)
`config.yaml`, `env_meta.json`, `train_history.csv`, `val_preds.npz`, `thresholds_fold9.json`, `val_metrics.json` (+ `best.pt`, git-ignored). Metrics are recomputable from `val_preds.npz` (tested to 1e-6).

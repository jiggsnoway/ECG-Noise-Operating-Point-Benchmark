# Noise Moves the Operating Point

Code and reproducibility artifacts for *Noise Moves the Operating Point: A Pre-Specified Benchmark of State-Space
Models for High-Sensitivity 12-Lead ECG Classification* (manuscript in `manuscript/`).

Six architectures (ResNet18-1D, TCN, 1D-Transformer, Bi-LSTM, S4D, BiMamba-2) are trained on PTB-XL diagnostic
superclasses under clean and noise-aware regimes with equal tuning budgets and three seeds, and evaluated under
MIT-BIH NSTDB noise from a time-disjoint partition. The primary endpoint is the **clean-locked false-alarm rate**
($\mathrm{FAR}_{\tau_{95}}$): the macro false-alarm rate over MI/STTC/CD/HYP at per-class thresholds frozen to
achieve 95 % sensitivity on clean Fold 9, reported together with the realised per-class test sensitivity. The
**oracle iso-sensitivity FAR@95%**, which re-locks thresholds on the test data, is only an exploratory, in-sample
reference (decision D-63).

## Pre-specification and the single test unlock
The confirmatory analysis (17 tests, decision D-60, `src/evaluation/phase6_plan.py`) was **internally
pre-specified prior to test unlock**: it was committed to this Git repository before Fold 10 was opened, once, in
an audited session at commit `94a5d69`. It was **not** deposited in an external timestamped registry (e.g. OSF)
before test evaluation. The chronology can be verified from the un-squashed history:

```powershell
git log --oneline --reverse                       # full, un-squashed history
git merge-base --is-ancestor eec3e74 94a5d69; $?  # True: analysis plan committed before the unlock commit
git log --format="%h %ad %s" --date=iso -- src/evaluation/phase6_plan.py
Get-FileHash docs\test_unlock_audit_record.txt -Algorithm SHA256
#   expect 318CB9536129F2BBBF197A376E63B52CE535C0FAF93DCA41061C8C044442E200 (one line, commit=94a5d69...)
```

`docs/test_unlock_audit_record.txt` is a tracked, byte-identical copy of the git-ignored
`logs/test_unlock_audit.log`. Every run's `env_meta.json` records its commit and `dirty: false`. Details, the full
artifact map and the commands that regenerate every table and figure are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Prospective external validation (Georgia G12EC)
A second confirmatory protocol (decision D-64: blind SQI threshold routing, SNOMED-CT crosswalk, 17 tests E1-E4) was
committed as `a9d802c` and published as the release
[`d64-protocol-lock`](https://github.com/jiggsnoway/ECG-Noise-Operating-Point-Benchmark/releases/tag/d64-protocol-lock)
before any Georgia recording was downloaded. The 36 core checkpoints were then evaluated once, zero-shot, on 8,064
G12EC records (PhysioNet Challenge 2021 v1.0.3) in an audited session (decision D-65). The tracked copy of that
one-line audit log is `docs/external_eval_audit_record.txt`:

```powershell
Get-FileHash docs\external_eval_audit_record.txt -Algorithm SHA256
#   expect 834ACEB72F0F495B04989F7124FDCFCB449F84D036C6A19DAEF4C0661C26F34E (one line, commit=a9d802c...)
```

Georgia results are reported separately from Fold 10 (`tab6_external_georgia`, `fig6_external_georgia`,
`results/tables/phase9b2_external_*`, Section 9B of `docs/MANUSCRIPT_NUMBERS.md`). The data stay git-ignored under
`data/external/georgia/`.

## Layout
| Path | Content |
|---|---|
| `src/` | data loading (PTB-XL, NSTDB noise model, Fold-10 seal), models, training, evaluation |
| `experiments/` | HPO, final runs, ablations, Fold-10 statistics, figures and tables |
| `configs/` | base, tuned (`configs/tuned/`) and ablation configurations |
| `results/tables/`, `results/figures/` | script-generated result tables, LaTeX tables and figures |
| `manuscript/` | IEEEtran manuscript; `scripts/build_manuscript_pdf.py` compiles it |
| `docs/` | decision log (D-01 to D-63), phase reports, manuscript number sheet |
| `tests/` | pytest suite (must pass 100 %, 0 skipped) |

Data (PTB-XL v1.0.3, NSTDB v1.0.0 from PhysioNet), checkpoints, prediction files and `results/runs/` are not
tracked; see REPRODUCIBILITY.md for where they come from.

## Quick start (Windows, Python 3.12)
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

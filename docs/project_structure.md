# Proposed Repository Structure

Not created yet (Phase 1). Principle: one config → one run directory → one `metrics.json`; every table/figure is built from run directories by a script.

```
Medical ECG Classification/
├── README.md
├── pyproject.toml / requirements.lock     # pinned versions
├── .gitignore                             # data/, results/runs/, logs/, .venv/
├── docs/                                  # Phase 0 documents, decision log, manuscript notes
├── configs/
│   ├── data/          ptbxl_100hz.yaml, nstdb_partitions.yaml
│   ├── noise/         mixed_train.yaml, eval_grid.yaml, correlated_rho05.yaml
│   ├── model/         resnet18_1d.yaml, bilstm.yaml, tcn.yaml, transformer1d.yaml, s4d.yaml, bimamba.yaml
│   ├── loss/          bce.yaml, fa_asymmetric.yaml
│   ├── train/         clean.yaml, noise_aware.yaml
│   └── experiment/    grid_main.yaml, ablation_*.yaml     # composes the above
├── data/                                  # never committed
│   ├── raw/           ptb-xl-1.0.3/, nstdb-1.0.0/         # downloaded, read-only, SHA256 checked
│   ├── processed/     ptbxl_100hz.npy, labels.parquet
│   ├── splits/        ptbxl_folds.json, nstdb_partitions.json (+ hashes)
│   └── frozen_test_noise/   fold10_<type>_<snr>.npy (+ manifest with hashes)
├── src/ecgnoise/
│   ├── data/          ptbxl.py, nstdb.py, labels.py, splits.py
│   ├── noise/         resample.py, electrode_projection.py, snr.py, mixer.py, frozen.py
│   ├── models/        resnet1d.py, bilstm.py, tcn.py, transformer1d.py, s4d.py,
│   │                  mamba/ (selective_scan_torch.py, bimamba.py, kernel_backend.py)
│   ├── losses/        bce.py, fa_asymmetric.py
│   ├── train/         loop.py, early_stopping.py, seed.py
│   ├── eval/          metrics.py (AUROC, AUPRC, F1, FPR@Sens, FDP, ECE),
│   │                  thresholds.py (Fold-9 locking), bootstrap.py, stats.py
│   ├── profiling/     latency.py, memory.py, flops.py
│   └── utils/         config.py, logging.py, provenance.py (git hash, pip freeze, GPU info)
├── experiments/                           # entry-point scripts
│   ├── prepare_data.py
│   ├── freeze_test_noise.py
│   ├── tune.py                            # Optuna, Fold 9 only
│   ├── train.py
│   ├── evaluate.py                        # requires --unlock-test for Fold 10; logs unlock
│   └── profile.py
├── results/
│   ├── runs/<run_id>/  config.yaml, metrics.json, predictions.npz, provenance.json
│   ├── tables/        generated .csv/.tex only
│   └── figures/       generated only
├── logs/                                  # training logs, test-unlock audit log
├── notebooks/                             # exploration only; never a source of reported numbers
└── tests/
    ├── test_splits.py            # patient disjointness, fold sizes
    ├── test_nstdb_partitions.py  # time disjointness, guard gaps, loader pairing
    ├── test_resample.py          # anti-alias attenuation
    ├── test_projection.py        # Einthoven / Goldberger identities
    ├── test_snr.py               # achieved SNR within 0.01 dB
    ├── test_thresholds.py        # thresholds computed on Fold 9 only
    ├── test_metrics.py           # against sklearn on toy data
    ├── test_scan_equivalence.py  # pure-PyTorch vs reference scan (CPU ref locally; kernel on Colab)
    └── test_no_test_access.py    # tuning/training code cannot open Fold 10
```

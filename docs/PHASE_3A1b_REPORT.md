# Phase 3A-1b Report — Protocol Lock, LR-Schedule Fix, Clean ResNet18-1D Re-run

**Date:** 2026-12-02 · **Status:** complete; stopped before TCN.
**Fold 10 sealed:** `--allow-sealed-test` never passed; `logs/test_unlock_audit.log` does not exist.
**Sources:** `results/tables/phase3a1_*` (new protocol) and `results/tables/phase3a1_cosine_*` (archived 50-epoch-cosine runs), all script-generated. Before/after table: `results/tables/phase3a1b_before_after_resnet18.md`.

## 1. Engine, provenance, tests
- `src/training/schedule.py`: `LRController` (HPO: warmup + 15-epoch cosine; finals: warmup + `ReduceLROnPlateau` on the Fold-9 selection macro-AUROC, factor 0.5, patience 3, threshold 1e-4 rel, min_lr 1e-6) and `EarlyStopper` (patience 9). Max 40 epochs. Decisions D-38…D-42.
- Base and tuned ResNet18 configs switched; tuned lr / weight decay / dropout / warmup kept (no HPO re-run).
- Superseded cosine runs archived to `results/runs/_archive_cosine_resnet18/`.
- Aggregation now emits per-class sensitivity and per-class FAR tables (`phase3a1_sens_resnet18.csv/.md`).
- Code committed **before** the runs (`cca6961`, clean tree).
- **pytest: 109 passed, 0 failed, 0 skipped** (`logs/pytest_phase3a1b.log`), including 8 new scheduler tests and the run-IO round trip on a new run.

**Provenance incident (resolved).** While the batch was running I created a new untracked script (`experiments/compare_protocols.py`), which made the tree dirty. The first run to finish, clean-regime seed 42, recorded `dirty: true`. I removed the file from the repo immediately (the 5 later runs recorded `dirty: false`), moved that run to `results/runs/_superseded_dirty/` (kept, not deleted), and re-ran it from the clean tree. The re-run is **bit-identical** on all 115 logged training values (losses, AUROC, FAR, LR over 23 epochs; only wall-clock timing differs), which also confirms determinism. **All 6 active runs: commit `cca6961`, `dirty: false`.**

## 2. Before vs after (Fold 9, mean ± SD over seeds 42/123/456; macro FAR over MI/STTC/CD/HYP; clean_fold9 thresholds)
| Metric | Regime | Old: 50-ep cosine | New: ReduceLROnPlateau | Δ |
|---|---|---|---|---|
| Clean AUROC | clean | 0.9057 ± 0.0017 | 0.9056 ± 0.0008 | −0.0001 |
| Clean AUROC | noise-aware | 0.9060 ± 0.0016 | 0.9062 ± 0.0012 | +0.0001 |
| 0 dB AUROC | clean | 0.8579 ± 0.0074 | 0.8556 ± 0.0024 | −0.0023 |
| 0 dB AUROC | noise-aware | 0.8947 ± 0.0015 | 0.8958 ± 0.0027 | +0.0011 |
| −6 dB AUROC | clean | 0.7823 ± 0.0181 | 0.7770 ± 0.0097 | −0.0052 |
| −6 dB AUROC | noise-aware | 0.8759 ± 0.0020 | 0.8780 ± 0.0011 | +0.0021 |
| Clean FAR@95 | clean | 0.4128 ± 0.0058 | 0.4148 ± 0.0045 | +0.0020 |
| Clean FAR@95 | noise-aware | 0.4050 ± 0.0109 | 0.4010 ± 0.0149 | −0.0040 |
| 0 dB FAR@95 | clean | 0.6681 ± 0.0418 | 0.6762 ± 0.0456 | +0.0081 |
| 0 dB FAR@95 | noise-aware | 0.4949 ± 0.0259 | **0.4485 ± 0.0060** | **−0.0463** |
| −6 dB FAR@95 | clean | 0.8541 ± 0.0755 | 0.8522 ± 0.1000 | −0.0019 |
| −6 dB FAR@95 | noise-aware | 0.6419 ± 0.0483 | **0.5634 ± 0.0233** | **−0.0785** |

| Regime | Protocol | Best epoch | Epochs run | LR reductions after epoch | LR at best epoch | Final LR | Wall-clock (min) |
|---|---|---|---|---|---|---|---|
| clean | old cosine | 9 / 13 / 15 | 17 / 21 / 23 | — | 1.26e-3 / 1.15e-3 / 1.08e-3 | 1.01e-3 / 8.5e-4 / 7.7e-4 | 6.7 / 7.6 / 7.5 |
| clean | new plateau | 14 / 13 / 15 | 23 / 22 / 24 | 18,22 / 17,21 / 19,23 | 1.36e-3 (all) | 3.41e-4 (all) | 7.4 / 7.0 / 7.1 |
| noise-aware | old cosine | 14 / 19 / 15 | 22 / 27 / 23 | — | 1.12e-3 / 9.3e-4 / 1.08e-3 | 8.1e-4 / 6.0e-4 / 7.7e-4 | 8.0 / 9.1 / 8.0 |
| noise-aware | new plateau | 12 / 13 / 15 | 21 / 22 / 24 | 16,20 / 17,21 / 10,19,23 | 1.36e-3 / 1.36e-3 / 6.8e-4 | 3.41e-4 / 3.41e-4 / 1.70e-4 | 7.2 / 7.6 / 8.4 |

Every new run had ≥ 2 LR reductions before stopping. Wall-clock: 44.6 min for the 6 runs (plus 7.6 min for the clean-s42 re-run).

## 3. Per-class sensitivity (clean_fold9 thresholds, mean ± SD; per-seed values in `phase3a1_sens_resnet18.csv`)
| Regime | Condition | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|
| clean-trained | clean | 0.951 ± 0.001 | 0.951 ± 0.001 | 0.951 ± 0.000 | 0.952 ± 0.001 | 0.954 ± 0.002 |
| clean-trained | 0 dB | 0.842 ± 0.022 | 0.983 ± 0.007 | 0.994 ± 0.005 | 0.983 ± 0.014 | **0.846 ± 0.108** |
| clean-trained | −6 dB | **0.483 ± 0.066** | 0.995 ± 0.005 | 0.997 ± 0.005 | 0.999 ± 0.001 | **0.739 ± 0.264** |
| noise-aware | clean | 0.951 ± 0.000 | 0.950 ± 0.000 | 0.951 ± 0.000 | 0.952 ± 0.000 | 0.951 ± 0.000 |
| noise-aware | 0 dB | 0.963 ± 0.009 | 0.944 ± 0.005 | 0.974 ± 0.008 | 0.943 ± 0.009 | 0.929 ± 0.013 |
| noise-aware | −6 dB | 0.955 ± 0.018 | 0.958 ± 0.012 | 0.989 ± 0.005 | 0.949 ± 0.012 | 0.943 ± 0.029 |

**The HYP collapse persists under proper LR annealing.** Clean-trained HYP sensitivity at −6 dB is 0.854 / 0.437 / 0.925 (seeds 42 / 123 / 456), and 0.869 / 0.728 / 0.940 at 0 dB. Noise-aware models keep HYP at 0.910–0.966 at −6 dB.

## 4. Observations
1. **The schedule fix leaves the clean regime unchanged** (all Δ within seed SD). For **noise-aware** models it materially lowers FAR under noise (−0.046 at 0 dB, −0.079 at −6 dB) and halves the seed SD of FAR.
2. **Clean-regime ResNet18 peaks at full LR.** In 5 of 6 runs the best epoch came before the first LR reduction; the reductions did not improve the Fold-9 selection AUROC afterwards. With this capacity and regularisation, ResNet18 is limited by overfitting, not by LR annealing. Validation loss rises after the best epoch, as in Phase 3A-1.
3. **Clean AUROC stays ≈ 0.906** under both schedules, so the gap to Strodthoff et al. (2021) is not an LR artefact. Under D-39 it is attributed to the protocol difference (single-pass full 10 s window vs 2.5 s crops with multi-crop test aggregation, Fold 9 vs Fold 10) and will be stated as such.
4. Per-class FAR under noise for clean-trained models is ≥ 0.90 for MI/STTC/CD at −6 dB (almost everything is flagged). HYP and NORM FAR look low only because those classes are under-called. Per-class sensitivity must accompany every FAR (D-40).

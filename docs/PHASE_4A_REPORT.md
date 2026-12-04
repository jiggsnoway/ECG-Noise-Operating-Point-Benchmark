# Phase 4A Report: S4D speed profiling, cloud SSM kit (S4D, BiMamba-2) and import harness

**Date:** 2026-12-04 · **Status:** complete; stopped before Phase 4B (no S4D/BiMamba-2 HPO or final training was run).
**Fold 10 sealed:** `--allow-sealed-test` never passed; `logs/test_unlock_audit.log` does not exist. The cloud runner
refuses the flag and aborts if the audit log appears.
**Decisions:** D-45 to D-52 in `docs/decision_log.md` (D-48 to D-52 proposed for approval at this gate).

## 1. What was built
| Item | Path | Purpose |
|---|---|---|
| Fused S4D layer | `src/models/s4d.py` | One circular FFT convolution per bidirectional layer (D-48); Phase 1 layer kept as `forward_reference` |
| Precision policy | `src/utils/precision.py`, `src/training/trainer.py` | bf16 default (Phase 3 behaviour, bit-identical); fp16 + GradScaler / fp32 only on explicit request; plan recorded in `config.yaml` and `env_meta.json` (D-49) |
| BiMamba-2 backend switch | `src/models/ecg_mamba2.py` | `ssm_backend: pytorch | mamba_ssm | auto`; mamba_ssm swaps only the scan kernel (D-52) |
| Kernel equivalence | `scripts/verify_mamba2_equivalence.py` | Scan- and model-level forward/gradient comparison + speed, writes `results/tables/mamba2_kernel_equivalence.json` (cloud) |
| Data parity manifest | `src/data/split_checksums.py`, `cloud/split_checksums.json` | SHA-256 + statistics of splits, labels, signal rows, NSTDB noise, Fold-9 reference waveforms (D-50) |
| Bundle builder | `cloud/build_bundle.py` | `git archive HEAD` + `BUNDLE_MANIFEST.json`; refuses a dirty tree |
| Bundle provenance | `src/utils/run_io.py` (`bundle_git_info`) | On the cloud: commit from the manifest; dirty if any bundled file changed (D-51) |
| Cloud runner | `cloud/run_cloud_phase4.py` | preflight / hpo / finals / all; seal, parity, precision, backend and provenance guards; export archive |
| Notebook | `cloud/phase4_ssm_runner.ipynb` | Kaggle/Colab front end for the runner |
| Import harness | `scripts/import_cloud_runs.py` | Validates an export (hashes, seal, 7 files, commit, dirty, ≤ 1e-6 metric round trip) before copying anything |
| 6-model comparison | `experiments/compare_baselines.py` | `--tables-dir`; per-class sensitivity at band-passed views (D-46) |
| Tests | `tests/test_phase4a_cloud_kit.py` | 25 tests (below) |

## 2. S4D profiling (4A.1)
Full detail in `docs/computational_feasibility.md` §9.

- **Root cause.** The Vandermonde kernel generation is cheap. The cost is that each bidirectional layer ran two FFT convolutions. The backward direction meant flipping u, two zero-padded `rfft(u)`, two `rfft(k)`, two `irfft`, the complex multiplies and their backward, plus copies for the flips. Together these made up about 80% of CUDA time.
- **Fix (D-48).** The forward kernel, the backward kernel and the D skip combine exactly into one length-2L circular kernel, so each layer needs one rfft(u), one rfft(k) and one irfft.
- **Equivalence:**
  - float64 on CUDA: forward and every gradient agree to ≤ 1e-15.
  - true fp32 (TF32 off): logits 5.4e-7, gradients 7.1e-8. The 1e-5 criterion is met.
  - Parameter count is 1,575,173, the same as before. Stride, receptive field and layers are unchanged.
  - Why TF32 has to be off: with cuDNN's default `allow_tf32=True`, the "fp32" 1×1 convolutions round to TF32. Then even the Phase 1 layer differs from itself under any reordering by about 2e-4.
- **Speed on the RTX 4050:**

  | | Before | After |
  |---|---|---|
  | Steady train epoch | 69–70 s | 41–44 s (about −40%) |
  | Full deterministic epoch incl. Fold-9 validation | — | 45.9 s |
  | Peak VRAM | 1.66 GB | 1.22 GB |

- **Side finding.** On this machine the CPU (MKL) float64 FFT backward intermittently gave wrong gradients, up to about 3e-4, when one model object was reused. It happened with the Phase 1 layer too. CUDA never showed it. The cause is not investigated [UNVERIFIED]. Training uses CUDA only, and the float64 test runs on CUDA.
- **Recommendation: train S4D locally.** The estimate is about 5.5 h for HPO plus finals, on the same GPU, bf16 and deterministic cuDNN as the four baselines. That avoids the cloud parity, precision and quota risks entirely.

## 3. Precision and backend safety (4A.2)
- **Precision matrix (D-49):**

  | GPU | Precision | GradScaler | Matches protocol? |
  |---|---|---|---|
  | SM ≥ 8.0 (A100, L4, RTX 30xx/40xx) | bf16 | no | yes |
  | SM 7.x (T4, `auto`) | fp16 | yes | no |
  | SM < 7.0 (P100) | fp32 | no | no |

  - An explicit bf16 request on SM < 8.0 is an error.
  - The cloud runner refuses training at any non-bf16 precision without `--accept-precision-deviation`.
  - Preflight never trains, so it may run on a T4 to diagnose.
- **Local behaviour is unchanged.** A deterministic 1-epoch, 3-batch Bi-LSTM run with the new trainer reproduced the Phase 3B-2 determinism run bit for bit: 38/38 prediction arrays and the training history.
- **Backend (D-52).**
  - `pytorch` is the default everywhere, including Windows.
  - `mamba_ssm` calls `mamba_chunk_scan_combined` with our fp32 inputs and the same recurrence; every parameter stays ours, so the state_dict is identical (1,621,045 parameters).
  - `auto` picks mamba_ssm only on Linux CUDA when the kernel imports.
  - The cloud runner trains with mamba_ssm only if `verify_mamba2_equivalence.py` passes on that GPU.
  - Locally, the adapter's argument plumbing is tested with a stand-in kernel that has the documented semantics. Whether the real Triton kernel matches can only be tested in the cloud [UNVERIFIED until Phase 4B preflight].
- **T4 and mamba-ssm.** Whether the Mamba-2 Triton kernels run on SM 7.5 (shared-memory limits, no TF32/bf16 tensor cores) is not verified here [UNVERIFIED]. The runner catches kernel errors, records them and falls back to `pytorch`.
- **Multi-GPU.** On Kaggle 2×T4, CUDA_VISIBLE_DEVICES is pinned to GPU 0. One model trains at batch 64 with no DataParallel, so determinism and batch size match the protocol.

## 4. Cloud kit (4A.3)
- `cloud/split_checksums.json` was computed from the local Phase 1 data in 9 s and self-verifies exactly. It covers:
  - train: 17,084 records; val: 2,146 records.
  - NSTDB train/val noise for bw, ma and em.
  - 8 Fold-9 records × 8 conditions, including band-passed −6 dB.
  - A test checks that it still matches local data.
- **Runner flow:**
  1. Seal guard.
  2. Bundle check: manifest present, not dirty, no file changed.
  3. Optional pinned install: torch 2.11.0 from the cu128 index, the rest from `requirements.lock.txt`, then a mamba-ssm attempt.
  4. Environment report: GPU, SM, driver, CUDA, CPUs, precision plan.
  5. Precision guard.
  6. Data: PhysioNet download with official SHA-256 checks, signal cache, bit-exact parity check.
  7. Backend equivalence (BiMamba-2).
  8. 3-batch smoke run.
  9. The stage itself: hpo or finals.
  10. Seal re-check.
  11. Export `phase4_<model>_<stage>_export.tar.gz`: tuned configs, HPO CSV/DB/trials, runs, equivalence JSON, logs, and `EXPORT_MANIFEST.json` with hashes. Raw data is never included.
- **Resume safety.** `--restore <previous export>` reloads the Optuna DB and completed runs. Both `experiments.hpo` and `experiments.run_final` already skip completed work.
- **Provenance (D-51).** HPO and finals run in separate sessions, with a local import and commit of the tuned configs in between. `--stage all` would run finals on uncommitted configs, so it needs an explicit, recorded flag.

## 5. Import harness and 6-model aggregation (4A.4)
- `scripts/import_cloud_runs.py` copies nothing unless the archive passes every check:
  - safe archive and complete hash manifest;
  - no audit log, and no run config requesting the test split;
  - all 7 files per run;
  - `commit` equals the bundle commit and exists in local git history, with `dirty: false`;
  - `val_metrics.json` and `thresholds_fold9.json` recompute from `val_preds.npz` to ≤ 1e-6;
  - no overwrite of an existing different file or run directory.
- **6 models.** `compare_baselines.py` is generic in the number of models. A test runs it with 6 pairs (S4D and BiMamba-2 stood in by copies of the Bi-LSTM table) and checks the 12 model/regime columns and the D-46 band-passed sensitivity blocks.

## 6. Tests and verification (4A.5)
`tests/test_phase4a_cloud_kit.py`, 25 tests:
- **S4D (5):** parameter count; kernel vs direct convolution; float64 CUDA equivalence for 3 seeds; fp32 CUDA within 1e-5.
- **Precision (3):** full matrix; default and env override; bf16 identical to the Phase 3 autocast, plus an fp16 GradScaler step.
- **Backend (2):** resolution rules; adapter plumbing with a stand-in kernel.
- **Bundle (3):** clean archive, manifest and bundle provenance; dirty tree refused unless forced (and then marked dirty); checksums must be committed.
- **Parity (2):** committed manifest equals local data; exact / near / mismatch logic.
- **Import (5):** valid export accepted; corrupted metrics, missing file, tampered file, dirty run, unknown commit, audit log and unsafe archive all rejected.
- **Runner, notebook, 6-model table (4):** guards; the runner's own `export()` archive passes `import_cloud_runs.validate` (regression test for the fix in §7).

Full suite: 143 passed, 0 skipped (§7).

## 7. Verification
- **pytest: 143 passed, 0 failed, 0 skipped** (`logs/pytest_4a_final.log`, 1,334 s; an earlier run took 636 s): 118 existing + 25 Phase 4A tests. The round-trip test still validates `final_bilstm_noise_aware_bce_s456`.
- Audit log `logs/test_unlock_audit.log`: absent.
- Profiling and check runs were moved out of the run store (`results/runs/_profiling/`, `results/runs/_detcheck/`). No `final_*` run was created or changed.
- **End-to-end dry run of the cloud runner** (local, from the real bundle extracted outside the repo, using `--stage preflight` only, so nothing trained beyond the 3-batch smoke run):
  - Both models: parity EXACT, bf16 plan, bundle provenance (`dirty: false`), smoke run, export.
  - BiMamba-2: mamba-ssm is unavailable on Windows, so the runner fell back to the `pytorch` backend.
  - **Bug found and fixed.** The first `import_cloud_runs.py --dry-run` of a runner export was **rejected** with a sha256 mismatch on `logs/cloud/EXPORT_MANIFEST.json`. Cause: `export()` hashed a stale manifest, and the still-growing `runner.log`, before writing the archive.
  - The fix: `export()` now snapshots each file's bytes once, hashes and archives exactly those bytes, and writes the manifest only inside the archive.
  - A regression test runs the real `export()` and then `validate()`. The import validator was right to reject the bad archive.
  - **Re-check after the fix** (bundle `9ee1c0514070`, S4D preflight run twice in one directory, so the second export meets a stale manifest): `import_cloud_runs.py --dry-run` reports **VALID** for both exports.

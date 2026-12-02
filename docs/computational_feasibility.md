# Phase 0D — Computational Feasibility Audit

Audit date: 2026-12-01. All checks read-only; nothing installed or modified.

## 1. Local environment (measured)

| Item | Finding |
|---|---|
| OS | Windows 11 Home Single Language 10.0.26300 |
| CPU | AMD Ryzen 7 7735HS, 16 logical cores |
| RAM | 15.19 GB usable (16 GB nominal) |
| GPU | NVIDIA GeForce RTX 4050 Laptop, **6,141 MiB**, WDDM driver model, 20 W cap at idle reading |
| NVIDIA driver | 582.05, supports CUDA runtime up to 13.0 |
| CUDA toolkit (`nvcc`) | **Not installed**; `CUDA_PATH` unset |
| MSVC Build Tools | **Not found** (no `vswhere.exe`) |
| WSL | **Not installed** |
| Python | 3.12.10 (system install, `AppData\Local\Programs\Python\Python312`) |
| PyTorch | **Not installed** |
| Present packages | numpy 2.5.4, scipy 1.18.1, pandas 3.1.0, scikit-learn 1.9.1, matplotlib, seaborn, PyYAML, Jupyter |
| Missing for project | torch, wfdb, optuna, (mamba-ssm) |
| conda | Not found |
| **git** | **Not found** — required for the reproducibility principle (commit hash per run) |
| Free disk (C:) | 189.2 GB |
| Project folder | Empty before Phase 0; not a git repository |

Other GPU clients were running at audit time (Epic Games Launcher, a game renderer, WhatsApp, Copilot). Under WDDM these take VRAM and add latency jitter; close them during training and profiling.

## 2. `mamba-ssm` / `causal-conv1d` on Windows

Evidence (fetched 2026-12-01):
- state-spaces/mamba README lists requirements "Linux", "Python 3.10+", "PyTorch 1.12+"; NVIDIA GPU and CUDA 11.6+ for the CUDA extension. Windows is not listed.
- PyPI `mamba-ssm` latest **2.3.2.post1 (May 9, 2026)**: only an sdist, no wheels; classifier "Operating System :: Unix".
- Community Windows wheels exist (GitHub/Hugging Face), each pinned to one Python/PyTorch/CUDA combination.

Assessment:
- **Native Windows build: not realistic.** Needs CUDA toolkit + MSVC (both missing) and the package officially targets Linux. Expect patching. High time risk.
- **Community wheels: rejected.** Unofficial binaries from unverified sources (security policy: no untrusted executables) and version-locked.

### Strategy (recommended)

| Tier | Where | Use |
|---|---|---|
| **A. Pure-PyTorch selective scan** | Local Windows | Development and all local training. Implement the S6 recurrence in PyTorch with a **chunked parallel scan** (chunk 32–64, within-chunk cumulative products in log space, sequential across chunks) to avoid a 250-step Python loop. |
| **B. Official kernels** | Colab / Kaggle (Linux) | (1) Numerical equivalence test: our scan vs `mamba_ssm` selective_scan on random inputs, max abs error < 1e-4 FP32. (2) Latency/VRAM profiling for H6. (3) Optional overflow training. |
| C. WSL2 + official kernels | Local, optional | Would allow kernels locally. Requires installing WSL (admin, user decision). Not needed if A + B work. |

Rule: **latency of Mamba is only claimed from tier B (fused kernel)**. Tier-A latency is reported but labelled as a naive implementation.

## 3. Memory estimates

### 3.1 Data
- 100 Hz tensor: 21,799 × 12 × 1,000 float32 = 1.05 × 10⁹ B ≈ **0.97 GiB** (float16: 0.49 GiB). Fits in RAM with room for frozen test noise (Fold 10 ≈ 2.2k records × 25 conditions × 48 kB ≈ 2.6 GB float32, or 1.3 GB float16; store as memory-mapped `.npy`).
- NSTDB at 100 Hz: 3 records × 2 ch × ~180k samples — negligible.

### 3.2 GPU, pure-PyTorch Mamba (the binding constraint)
A naive selective scan keeps hidden states of size B × L × D_inner × N for backprop:

| Setting | Memory per block-direction (FP32) |
|---|---|
| B = 64, L = 1,000, D_inner = 256, N = 16 | 64·1000·256·16·4 B = **1.05 GB** → 4 blocks × 2 directions ≈ 8.4 GB: **does not fit** |
| B = 64, **L = 250** (stride-4 stem), D_inner = 256, N = 16 | **0.26 GB** → × 8 ≈ 2.1 GB: fits |
| B = 32, L = 250, same | 0.13 GB → ≈ 1.05 GB |

Decision: conv stem with total stride 4 (L = 250) for M, and the same downsampling offered to B2/B4/B5 (so sequence length is not a hidden advantage). AMP (bf16/fp16 autocast with fp32 scan accumulation) and gradient checkpointing per block are fallbacks.

Other models (B1–B5) at B = 64: < 2 GB expected **[estimate; measure in Phase 1]**.

## 4. Time estimates **[estimates — to be replaced by measured numbers in Phase 1]**

| Model | Est. time / epoch (17k samples, B = 64, local) | Basis |
|---|---|---|
| 1D-ResNet18 | 10–30 s | ~0.3 GFLOP/sample forward; laptop GPU at partial utilisation |
| Bi-LSTM (L = 500) | 30–60 s | cuDNN LSTM |
| TCN | 10–30 s | convolutions |
| 1D-Transformer (L = 40–100 tokens) | 10–30 s | short token sequence |
| S4D | 20–60 s | FFT convolution |
| BiMamba (pure PyTorch, chunked) | 40–120 s | ~267 batches × launch-bound scan |

Budget:
- Final runs: 120 runs × ≤ 50 epochs × ~0.5–2 min ≈ **50–200 GPU-hours**.
- Tuning: 6 arch × 2 regimes × 20 trials, 20–25 epochs each, ≈ **40–120 GPU-hours**.
- Evaluation: 125 models × 25 conditions × 2.2k records — inference only, ≈ a few GPU-hours.
- **Total ≈ 100–320 GPU-hours.** On one laptop GPU running ~10 h/day that is 2–5 weeks. Colab/Kaggle can take a share (free quotas change; check before relying on them — **[UNVERIFIED current quotas]**).
- If the measured cost is at the high end: drop to 3 seeds for the loss factor (keep 5 for the primary BCE vs FA-aware decision) and tune with 10 trials. Log the change.

Thermals: a laptop GPU at sustained load will throttle; log GPU clock and temperature during profiling runs.

## 5. Software stack proposal (to install in Phase 1, after approval)

- Project-local virtual environment (`.venv`), not the global Python.
- PyTorch with a CUDA 12.x wheel matching driver 582.05 (wheels bundle the CUDA runtime; `nvcc` not needed).
- `wfdb`, `optuna`, `torchmetrics` (or own metric code with unit tests), `pyyaml`, `hydra-core` or plain YAML loader, `pytest`.
- `git` for Windows (required).
- Pin all versions in `requirements.lock` / `pip freeze` per run.

## 6. Phase 1 measurements (2026-12-01) — replaces the §4 estimates

Setup: RTX 4050 Laptop (6 GB, ~4.8–4.95 GB free with background apps), PyTorch 2.11.0+cu128, bf16 autocast, AdamW, batch 64, 4 DataLoader workers, noise-aware regime (p = 0.8, on-the-fly NSTDB noise), one epoch over folds 1–8 (17,084 labelled records, 266 batches). Source: `results/tables/phase1_epoch_benchmark.json` (`experiments/benchmark_epoch.py`), `results/tables/phase1_mamba1_profile.jsonl` (`experiments/profile_mamba.py`).

"Steady" = epoch time extrapolated from batches 11–266 (excludes Windows worker start-up and cuDNN autotune; with persistent workers this is the per-epoch cost from epoch 2 on). "Val" = warm inference pass over clean Fold 9 (2,146 records, batch 256).

| Model | Params | Train epoch, steady (s) | Wall incl. start-up (s) | ms/batch | Val pass (s) | Peak VRAM train (GB, alloc / reserved) | Peak VRAM val (GB) |
|---|---|---|---|---|---|---|---|
| ResNet18-1D | 2,466,005 | 6.4 | 14.3 | 24 | 0.5 | 0.12 / 0.14 | 0.16 |
| Bi-LSTM | 1,512,197 | 15.8 | 18.0 | 59 | 1.1 | 0.44 / 0.46 | 0.89 |
| TCN | 1,390,853 | 11.8 | 16.3 | 45 | 1.9 | 0.39 / 0.45 | 0.27 |
| 1D-Transformer | 2,142,565 | 11.9 | 13.7 | 45 | 0.8 | 0.38 / 0.46 | 0.26 |
| S4D (bidirectional) | 1,575,173 | 70.4 | 74.2 | 265 | 3.3 | 1.66 / 1.82 | 0.96 |
| **BiMamba-2 (SSD)** | 1,621,045 | 138.2 | 140.2 | 520 | 6.3 | 3.15 / 3.37 | 1.16 |
| BiMamba-1 (log-space scan, ckpt) | 1,615,685* | ≈ 2,393 (from 5 steps, batch 16) | — | 2,241 per 16 | — | 2.39 / 2.59 at batch 16 | — |

\* BiMamba-1 at d_model = 160. Its batch-16 step costs 2.24 s; batch 64 needs ~9.5 GB (extrapolated) and, without checkpointing, 7.46 GB at batch 16. Both exceed the 6 GB card. The **first full-epoch attempt at batch 64 ran more than 30 minutes without finishing**: memory hit 5.8 / 6.1 GB, consistent with the WDDM driver spilling into shared system RAM. It was stopped.

All losses finite; one epoch dropped training loss from ~0.65–0.69 to 0.27–0.41 for every model (sanity check only, not a result).

Data loading: at steady state the 4-worker loader with on-the-fly 12-lead noise synthesis keeps up even with ResNet18 (6.4 s/epoch). Spawning Windows workers costs 10–65 s once per DataLoader; use persistent workers.

### 6.1 Why Mamba-1 is slow here, and the Mamba-2 alternative

A pure-PyTorch Mamba-1 scan must materialise the (batch × L × d_inner × d_state) state tensor: 64 × 250 × 320 × 16 = 82 M values per op. It is memory-bandwidth-bound, and every elementwise op over it costs ~1 ms on this GPU. Micro-benchmarks for one mixer, forward + backward, batch 16 (scratch script; numbers logged in the decision log D-19):

| Scan | ms | Peak GB | Max abs error vs sequential |
|---|---|---|---|
| Sequential loop | 608 | 0.29 | — |
| Log-space (current BiMamba-1 default; exact) | 361 | 1.51 | 1.9e-4 |
| Chunked cumprod, chunk 16 | 119 | 0.65 | 1.1e-5 (needs a log a ≥ −5 clamp) |
| Chunked cumprod, chunk 32 | 78 | 0.64 | NaN (overflow) |
| **Mamba-2 SSD (matmul), batch 64, block 50** | **34** | 0.48 | 4.2e-5 |

Mamba-2's scalar-per-head decay turns the scan into matrix multiplications, which is about 30× faster per mixer at 4× the batch.

### 6.2 Projected GPU-hours for Phase 2 (measured costs; upper bound with 50 epochs, no early stopping)

Per-epoch cost = steady train + one validation pass. Per run = 50 epochs + ~1 min start-up.

| Model | s/epoch | min/run (50 ep) |
|---|---|---|
| ResNet18-1D | 6.9 | 7 |
| Bi-LSTM | 16.9 | 15 |
| TCN | 13.7 | 12 |
| 1D-Transformer | 12.7 | 12 |
| S4D | 73.7 | 62 |
| BiMamba-2 | 144.5 | 121 |
| **All six, one config** | | **229 min = 3.8 h** |

| Block | Runs | GPU-h |
|---|---|---|
| Final grid: 6 arch × 2 regimes × 2 losses × 5 seeds | 120 | **76** |
| Literature reference R (clean, 5 seeds, ResNet-class) | 5 | ~1 |
| Tuning as specified (20 trials × 6 arch × 2 regimes, 25 epochs) | 240 | **76** |
| Loss-HP tuning (10 trials × 6 × 2, 25 epochs) | 120 | **38** |
| Fold-10 evaluation: 125 models × 25 conditions | — | ~3 |
| Ablations (BiMamba-2 + best baseline, ~6 ablations × 3 seeds) | ~36 | ~40 |
| **Total (protocol as written)** | | **≈ 234 GPU-h** |

S4D + BiMamba-2 account for ≈ 80% of the cost. Proposed reductions are in the Phase 1 report (equal trial budget kept across architectures): Optuna median pruning; tune once in the noise-aware regime and reuse for clean; 15-epoch tuning trials. Together these cut tuning from 114 h to ~35–45 h, for a total of **≈ 150–160 GPU-h**, i.e. ~15–16 days at ~10 GPU-h/day locally, less with Kaggle/Colab offload of S4D/BiMamba-2 runs.

With BiMamba-1 instead of BiMamba-2, the Mamba runs alone would cost ~2,393 s × 50 epochs ≈ 33 h per run at batch 16, ~660 GPU-h for the 20 final runs. **Not feasible locally.**

## 7. Verdict

**Feasible with conditions:** (1) pure-PyTorch scan with stride-4 stem locally; (2) official-kernel runs on Linux cloud for equivalence and latency; (3) install git and a project venv; (4) measure real epoch times early in Phase 1 and resize the grid if needed.

## 8. Phase 2 trainer timings (2026-12-02)

Measured with `experiments/train.py` (deterministic cuDNN: `benchmark=False`, `deterministic=True`; bf16 autocast; batch 64; 4 persistent workers):

| Item | ResNet18-1D | BiMamba-2 |
|---|---|---|
| Epoch, steady (train + 2 Fold-9 val sets) | 12.2 s | ~172 s (1 epoch only; includes start-up) |
| Fold-9 final evaluation (12 conditions) | 66 s | 130 s |
| Thresholds + metrics with 1,000-resample patient bootstraps | ~90 s (CPU) | ~90 s (CPU) |

Notes:
- Deterministic cuDNN roughly doubles ResNet18 epoch time versus the Phase 1 benchmark mode (6.4 s → ~12 s). For S4D/BiMamba-2 (non-cuDNN kernels) the effect is small.
- Repeated benchmark runs on this laptop varied by up to ~2× for the fast models (thermal state and background apps); the Phase 2 projections keep the Phase 1 numbers for S4D/BiMamba-2, which dominate cost and were stable (70–71 s and 138–142 s across 4 runs).
- Fixed per-run overhead ≈ 2.5–4 min (final evaluation + bootstraps). This is negligible for the 72 final runs (~4 h total) but must be **skipped in HPO trials**: trials need only the selection metric.

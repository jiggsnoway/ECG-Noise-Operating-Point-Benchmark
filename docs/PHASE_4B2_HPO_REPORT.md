# Phase 4B-2.1 – 4B-2.2b Report: BiMamba-2 bounded HPO (local RTX 4050, chunked, D-57)

**Dates:** 2026-12-05 to 2026-12-06 · **Status:** complete (10 noise-aware + 4 clean trials). Stopped before Phase 4B-2.3; no BiMamba-2 final run was started.
**Fold 10 sealed:** `--allow-sealed-test` was never passed, and `logs/test_unlock_audit.log` does not exist.
**Code commit for every HPO session:** `bc50ace` (D-57 chunking flags; 150 tests passed, 0 skipped). No tracked file changed during any session.

Sources (no number below is hand-computed):
- `results/hpo/bimamba2_hpo.csv`
- `results/hpo/trials/bimamba2_*/{train_history.csv,hpo_result.json,config.yaml}`
- `logs/hpo_bimamba2_chunk{1,2a,2b}.log` (git-ignored)
- Windows System event log

## 1. Protocol (identical to the five completed architectures)
- **Search space** (`experiments/hpo.py`, unchanged since Phase 3A): lr log 3e-4–3e-3, weight_decay log 1e-5–1e-1, dropout 0–0.3, warmup_epochs integer 0–3, min_lr_ratio log 1e-3–1e-1.
- **Budget:** 10 noise-aware trials, then 4 clean trials. The clean stage tunes only weight_decay and dropout; lr, warmup and min_lr_ratio are fixed to the noise-aware winner, and its first trial is the winner's (weight_decay, dropout).
- **Training:** ≤ 15-epoch cosine trials, `cudnn.benchmark`, bf16, full 10 s windows, HPO seed 42. TPE sampler (seed 0, 5 start-up trials); MedianPruner (3 start-up trials, no decision before epoch 6).
- **Selection:** Fold-9 macro AUROC on `mixed_snr` (noise-aware) and on clean Fold 9 (clean).
- **Model:** BiMamba-2, pure-PyTorch SSD backend (`ssm_backend: pytorch`, D-52), torch 2.11.0+cu128, same laptop as the other five architectures (D-57).
- **Chunks (D-57):**

  | Chunk | Command | Trials | Window |
  |---|---|---|---|
  | 4B-2.1 | `--stage noise_aware --stop-after-trials 5` | noise-aware 0–4 | 2026-12-05 21:08:53 – 23:36:56 |
  | 4B-2.2a | `--stage noise_aware` (resumed the same study) | noise-aware 5–9 | 2026-12-06 12:23:38 – 14:39:44 |
  | 4B-2.2b | `--stage clean --project-final` | clean 0–3 | 2026-12-06 15:41:11 – 18:23:56 |

  The resumed session reloaded the saved TPE sampler state (`results/hpo/bimamba2_noise_aware_sampler.pkl`, git-ignored), so trials 5–9 are what an uninterrupted session would have sampled (`tests/test_phase4b2_chunking.py`). Trials 0–4 were not changed by the resume.

## 2. Noise-aware stage (10 trials)
| Trial | Status | Best Fold-9 mixed-SNR macro AUROC | Best epoch | lr | weight_decay | dropout | warmup | min_lr_ratio |
|---|---|---|---|---|---|---|---|---|
| 0 | complete | 0.9025 | 9 | 1.06e-3 | 7.26e-3 | 0.181 | 2 | 7.04e-3 |
| **1** | **complete** | **0.9056** | **14** | **1.33e-3** | **5.63e-4** | **0.268** | **3** | **5.85e-3** |
| 2 | complete | 0.9034 | 13 | 1.86e-3 | 1.30e-3 | 0.170 | 3 | 1.39e-3 |
| 3 | pruned at epoch 6 | 0.8965 | — | 3.67e-4 | 1.2e-5 | 0.250 | 3 | 5.50e-2 |
| 4 | pruned at epoch 6 | 0.8921 | — | 2.86e-3 | 1.57e-2 | 0.138 | 3 | 1.72e-3 |
| 5 | complete | 0.9047 | 10 | 4.40e-4 | 3.7e-5 | 0.182 | 0 | 1.34e-2 |
| 6 | complete | 0.9042 | 10 | 4.62e-4 | 6.06e-2 | 0.010 | 3 | 2.80e-3 |
| 7 | pruned at epoch 6 | 0.8966 | — | 1.50e-3 | 2.0e-5 | 0.245 | 3 | 1.26e-2 |
| 8 | pruned at epoch 8 | 0.9017 | — | 8.70e-4 | 2.5e-5 | 0.269 | 1 | 1.27e-3 |
| 9 | pruned at epoch 8 | 0.9021 | — | 1.16e-3 | 4.8e-5 | 0.031 | 2 | 1.77e-3 |

Pruned values are the last reported epoch.
- **Winner: trial 1, 0.9056.** 5 of 10 trials pruned (same count as S4D).
- **Flat landscape:** the five completed trials span 0.9025–0.9056 (gap 0.0031).
- **Search-space boundary:** the winner's `warmup_epochs = 3` is on the upper edge of its range, as for the 1D-Transformer and Bi-LSTM winners (D-43, limitation 8). lr 1.33e-3 is 0.65 decades above the lower edge and 0.35 below the upper. dropout 0.268 is near, not on, the 0.3 edge. weight_decay and min_lr_ratio are inside their ranges (min_lr_ratio is cosine-only, unused by the final plateau schedule).
- **Still improving at the cap:** the winner peaked at epoch 14 of 15, trial 2 at 13.

## 3. Clean stage (4 trials; lr 1.33e-3, warmup 3, min_lr_ratio 5.85e-3 fixed)
| Trial | Status | Best clean Fold-9 macro AUROC | Best epoch | weight_decay | dropout |
|---|---|---|---|---|---|
| 0 (noise-aware winner's values) | complete | 0.9082 | 7 | 5.63e-4 | 0.268 |
| 1 | complete | 0.9078 | 7 | 1.57e-3 | 0.215 |
| 2 | complete | 0.9068 | 6 | 2.58e-3 | 0.163 |
| **3** | **complete** | **0.9092** | **7** | **4.95e-4** | **0.194** |

- **Winner: trial 3, 0.9092.** No trial was pruned; the four span 0.9068–0.9092.
- **Clean models peak early and overfit:** all four peaked at epoch 6–7 and ended epoch 15 at 0.8899–0.8931. Training loss fell to 0.022–0.043 while validation loss rose from a minimum of 0.297–0.303 to 0.516–0.546.
- **Same sampled values as S4D's clean trial 3:** clean trials 1–3 are all random start-up draws (fewer than 5 trials), and the sampler seed is 0 for every architecture, so the same weight_decay and dropout draws recur across architectures. S4D's clean winner (weight_decay 4.95e-4, dropout 0.194) is the same draw. This follows from the shared protocol, not from a carried-over configuration.

## 4. Tuned configs (for the final runs)
`configs/tuned/bimamba2_noise_aware.yaml` and `configs/tuned/bimamba2_clean.yaml` both carry `epochs: 50`, `scheduler: reduce_on_plateau` (factor 0.5, patience 3, threshold 1e-4 relative, min_lr 1e-6), `early_stopping.patience: 9` and `deterministic: true`.

| Regime | lr | weight_decay | dropout | warmup | min_lr_ratio | HPO selection AUROC |
|---|---|---|---|---|---|---|
| noise_aware | 1.33e-3 | 5.63e-4 | 0.268 | 3 | 5.85e-3 | 0.9056 (mixed-SNR) |
| clean | 1.33e-3 | 4.95e-4 | 0.194 | 3 | 5.85e-3 | 0.9092 (clean) |

## 5. Cost, thermals and standby check
| Chunk | Wall-clock | Trial wall time sum | Epochs ≥ 2: median (range, n) | Epoch 1 | Peak VRAM (completed trials) | GPU temp: per-trial mean / max |
|---|---|---|---|---|---|---|
| 4B-2.1 | 2.47 h | 8,874 s | 153.1 s (152.3–154.6, 52) | 169–176 s | 3.12–3.14 GB | 49.5–50.3 / 50–51 °C |
| 4B-2.2a | 2.27 h | 8,112 s | 153.3 s (152.4–155.4, 47) | 170–178 s | 3.12–3.14 GB | 50.3–50.8 / 51–52 °C |
| 4B-2.2b | 2.71 h | 9,755 s | 153.5 s (151.5–222.4, 56) | 169–194 s | 3.12–3.14 GB | 49.7–57.3 / 50–64 °C |

- **Total HPO: 7.45 h** over 14 trials. All 155 epochs from epoch 2 onward: median 153.25 s.
- Wall-clock minus trial sum = process start-up (about 1 min per session); trials ran back to back.
- **Standby: no stalls in any chunk.** The System log shows no Kernel-Power 506/507 (or other sleep/standby) events in any of the three windows. Both the script keep-awake guard and the app keep-awake hold were active.
- **Slow epochs in clean trial 3 (timing only).** Epochs 1–10 (17:38 to about 18:12) took 175–222 s, then returned to 156–158 s; that trial's GPU maximum was 64 °C (others ≤ 56 °C) and its wall time 2,753 s (others 2,311–2,363 s). The System log shows Windows Settings re-applying the power scheme at 18:03, i.e. the laptop was in interactive use. Epochs were slower, not suspended. HPO trials are non-deterministic (`cudnn.benchmark`), and nothing in the protocol depends on epoch time, so the result is unaffected.

## 6. Projection for the final runs (estimates, not measurements)
`experiments.hpo --project-final --det-epoch-sec 153.3` (measured BiMamba-2 epoch; deterministic and benchmark epochs were within 3 % for S4D, whose kernels are also non-cuDNN): ~51.5 min per run at ~18 epochs, 6 runs ~5.2 h, ceiling 13.3 h. With the Phase 2 single-epoch figure of 172 s: 6 runs ~5.7 h, ceiling 14.9 h. (The 253 s/epoch printed by the chunk-2b `--project-final` call applies the ResNet18 cuDNN factor 1.65, which does not apply to BiMamba-2.)

That script uses one epoch count for both regimes. Per regime, using the S4D pattern (clean finals stopped at 15–19 epochs, noise-aware at 22–27) and the BiMamba-2 HPO best epochs (clean 6–7; noise-aware winner 14):
- **4B-2.3, 3 clean runs:** ~16–19 epochs each, ~2.3–3.0 h.
- **4B-2.4, 3 noise-aware runs:** ~22–30 epochs each, ~3.1–4.5 h.
- **Ceiling per chunk:** ~7.4 h (3 × 50 epochs at 172 s plus evaluation).
The final Fold-9 evaluation time per run is not yet measured for BiMamba-2 (S4D: 83–86 s); about 5 min is assumed.

## 7. Gate checks
- `logs/test_unlock_audit.log`: absent.
- No run was written to `results/runs/`. Trial checkpoints are not kept.
- Committed together after the 14th trial (D-57): both tuned configs, `results/hpo/bimamba2_hpo.csv`, the 14 trial folders, this report and `PROJECT_STATUS.md`. The Optuna DBs and sampler pickles stay git-ignored (CLAUDE.md rule 9).

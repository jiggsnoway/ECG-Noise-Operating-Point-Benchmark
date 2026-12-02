## Fold-9 metrics (macro; FAR over MI/STTC/CD/HYP; clean_fold9 thresholds; mean ± SD, n = 3)

| Metric | Regime | Old: 50-ep cosine | New: ReduceLROnPlateau | Δ (new − old) |
|---|---|---|---|---|
| Clean AUROC | clean | 0.9057 ± 0.0017 | 0.9056 ± 0.0008 | -0.0001 |
| Clean AUROC | noise_aware | 0.9060 ± 0.0016 | 0.9062 ± 0.0012 | +0.0001 |
| 0 dB AUROC | clean | 0.8579 ± 0.0074 | 0.8556 ± 0.0024 | -0.0023 |
| 0 dB AUROC | noise_aware | 0.8947 ± 0.0015 | 0.8958 ± 0.0027 | +0.0011 |
| −6 dB AUROC | clean | 0.7823 ± 0.0181 | 0.7770 ± 0.0097 | -0.0052 |
| −6 dB AUROC | noise_aware | 0.8759 ± 0.0020 | 0.8780 ± 0.0011 | +0.0021 |
| Clean FAR@95 | clean | 0.4128 ± 0.0058 | 0.4148 ± 0.0045 | +0.0020 |
| Clean FAR@95 | noise_aware | 0.4050 ± 0.0109 | 0.4010 ± 0.0149 | -0.0040 |
| 0 dB FAR@95 | clean | 0.6681 ± 0.0418 | 0.6762 ± 0.0456 | +0.0081 |
| 0 dB FAR@95 | noise_aware | 0.4949 ± 0.0259 | 0.4485 ± 0.0060 | -0.0463 |
| −6 dB FAR@95 | clean | 0.8541 ± 0.0755 | 0.8522 ± 0.1000 | -0.0019 |
| −6 dB FAR@95 | noise_aware | 0.6419 ± 0.0483 | 0.5634 ± 0.0233 | -0.0785 |

## Training dynamics (per seed 42 / 123 / 456)

| Regime | Protocol | Best epoch | Epochs run | LR reductions after epoch | LR at best epoch | Final LR | Wall-clock (min) |
|---|---|---|---|---|---|---|---|
| clean | old cosine | 9 / 13 / 15 | 17 / 21 / 23 | n/a (cosine) / n/a (cosine) / n/a (cosine) | 1.26e-03 / 1.15e-03 / 1.08e-03 | 1.01e-03 / 8.54e-04 / 7.70e-04 | 6.7 / 7.6 / 7.5 |
| clean | new plateau | 14 / 13 / 15 | 23 / 22 / 24 | 18 22 / 17 21 / 19 23 | 1.36e-03 / 1.36e-03 / 1.36e-03 | 3.41e-04 / 3.41e-04 / 3.41e-04 | 7.4 / 7.0 / 7.1 |
| noise_aware | old cosine | 14 / 19 / 15 | 22 / 27 / 23 | n/a (cosine) / n/a (cosine) / n/a (cosine) | 1.12e-03 / 9.34e-04 / 1.08e-03 | 8.12e-04 / 6.00e-04 / 7.70e-04 | 8.0 / 9.1 / 8.0 |
| noise_aware | new plateau | 12 / 13 / 15 | 21 / 22 / 24 | 16 20 / 17 21 / 10 19 23 | 1.36e-03 / 1.36e-03 / 6.81e-04 | 3.41e-04 / 3.41e-04 / 1.70e-04 | 7.2 / 7.6 / 8.4 |

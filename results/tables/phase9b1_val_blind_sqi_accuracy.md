# Phase 9B.1 blind SQI/SNR estimator on Fold 9 (val NSTDB partition; trained on Folds 1-8, train partition)

Overall (clean = 30 dB sentinel + 6 mixed levels): MAE 2.22 dB, RMSE 3.21 dB, R2 0.928, n = 15022. Noisy levels only: MAE 2.52 dB, R2 0.887.
Batch-1 CPU latency (features + prediction): median 19.70 ms [18.36, 20.63].

| condition | true SNR (dB) | predicted mean ± SD (dB) | MAE (dB) | bias (dB) | n |
|---|---|---|---|---|---|
| clean | 30 | 29.74 ± 1.12 | 0.47 | -0.26 | 2146 |
| mixed_+24dB | 24 | 18.96 ± 3.24 | 5.08 | -5.04 | 2146 |
| mixed_+18dB | 18 | 17.12 ± 3.07 | 2.24 | -0.88 | 2146 |
| mixed_+12dB | 12 | 13.16 ± 2.99 | 2.55 | +1.16 | 2146 |
| mixed_+6dB | 6 | 6.88 ± 2.36 | 1.97 | +0.88 | 2146 |
| mixed_+0dB | 0 | 0.81 ± 1.80 | 1.54 | +0.81 | 2146 |
| mixed_-6dB | -6 | -4.30 ± 1.22 | 1.71 | +1.70 | 2146 |
| bw_+0dB | 0 | 1.28 ± 3.01 | 2.55 | +1.28 | 2146 |
| bw_-6dB | -6 | -3.47 ± 1.95 | 2.54 | +2.53 | 2146 |
| ma_+0dB | 0 | -0.36 ± 1.69 | 1.26 | -0.36 | 2146 |
| ma_-6dB | -6 | -4.81 ± 1.06 | 1.21 | +1.19 | 2146 |
| em_+0dB | 0 | 1.07 ± 2.64 | 2.24 | +1.07 | 2146 |
| em_-6dB | -6 | -3.45 ± 1.77 | 2.55 | +2.55 | 2146 |

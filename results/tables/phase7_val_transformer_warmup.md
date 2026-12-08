# Phase 7A D-43 warmup sensitivity: 1D-Transformer, noise-aware (Fold 9 validation)

Warmup 3 = frozen finals (final_transformer1d_noise_aware_bce_s*); warmup 5/8 = sensitivity_transformer_noise_aware_w{5,8}_s* (tuned config, only optim.warmup_epochs changed; D-61). Mean ± SD over seeds 42/123/456. clean_fold9 thresholds; FAR@95 macro over MI/STTC/CD/HYP; calibration macro over 5 classes. Fold 10 not used.

### Discrimination and false alarms

| Warmup | clean AUROC | 0 dB AUROC | −6 dB AUROC | clean FAR | 0 dB FAR | −6 dB FAR |
|---|---|---|---|---|---|---|
| 3 | 0.904 ± 0.003 | 0.884 ± 0.002 | 0.850 ± 0.003 | 0.414 ± 0.006 | 0.505 ± 0.018 | 0.627 ± 0.015 |
| 5 | 0.902 ± 0.001 | 0.884 ± 0.001 | 0.856 ± 0.003 | 0.433 ± 0.008 | 0.502 ± 0.020 | 0.603 ± 0.055 |
| 8 | 0.903 ± 0.001 | 0.883 ± 0.001 | 0.853 ± 0.006 | 0.437 ± 0.005 | 0.531 ± 0.009 | 0.665 ± 0.005 |

### Calibration

| Warmup | clean cal β | clean ECE | −6 dB cal β | −6 dB ECE |
|---|---|---|---|---|
| 3 | 0.774 ± 0.067 | 0.035 ± 0.004 | 0.929 ± 0.089 | 0.035 ± 0.001 |
| 5 | 0.819 ± 0.011 | 0.034 ± 0.002 | 0.965 ± 0.037 | 0.040 ± 0.019 |
| 8 | 0.766 ± 0.078 | 0.037 ± 0.012 | 0.903 ± 0.077 | 0.033 ± 0.011 |

### Per-class sensitivity at −6 dB (D-40)

| Warmup | −6 dB sens NORM | −6 dB sens MI | −6 dB sens STTC | −6 dB sens CD | −6 dB sens HYP |
|---|---|---|---|---|---|
| 3 | 0.965 ± 0.009 | 0.956 ± 0.006 | 0.958 ± 0.019 | 0.935 ± 0.031 | 0.963 ± 0.013 |
| 5 | 0.961 ± 0.008 | 0.939 ± 0.009 | 0.954 ± 0.019 | 0.954 ± 0.018 | 0.954 ± 0.016 |
| 8 | 0.957 ± 0.008 | 0.976 ± 0.003 | 0.968 ± 0.006 | 0.962 ± 0.016 | 0.964 ± 0.008 |

### Training

| Warmup | Best epoch | Epochs run | Commit(s) | dirty=false |
|---|---|---|---|---|
| 3 | 23.3 ± 5.7 | 32.3 ± 5.7 | 99cea68 | True |
| 5 | 17.7 ± 3.1 | 26.7 ± 3.1 | 8df1a16 | True |
| 8 | 20.0 ± 2.6 | 29.0 ± 2.6 | 8df1a16 | True |

### Per seed

| Run | Best epoch | −6 dB AUROC | −6 dB FAR |
|---|---|---|---|
| final_transformer1d_noise_aware_bce_s42 | 28 | 0.8488 | 0.6105 |
| final_transformer1d_noise_aware_bce_s123 | 25 | 0.8481 | 0.6295 |
| final_transformer1d_noise_aware_bce_s456 | 17 | 0.8536 | 0.6399 |
| sensitivity_transformer_noise_aware_w5_s42 | 17 | 0.8530 | 0.6381 |
| sensitivity_transformer_noise_aware_w5_s123 | 15 | 0.8588 | 0.5397 |
| sensitivity_transformer_noise_aware_w5_s456 | 21 | 0.8549 | 0.6307 |
| sensitivity_transformer_noise_aware_w8_s42 | 23 | 0.8588 | 0.6667 |
| sensitivity_transformer_noise_aware_w8_s123 | 19 | 0.8505 | 0.6682 |
| sensitivity_transformer_noise_aware_w8_s456 | 18 | 0.8483 | 0.6589 |

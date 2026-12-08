# Phase 7B EXPLORATORY post-hoc mechanism check (Fold 9 fit → Fold 10 evaluate; D-62)

**Exploratory, post hoc, not preregistered.** Read-only over stored val_preds.npz / test_preds.npz (no inference). Does not alter any D-60 confirmatory result. Mean ± SD over seeds 42/123/456.

## (A) Threshold policies on Fold 10 at mixed_-6dB (noise-aware models)

| Model | FAR clean_fold9 | FAR mixed_snr_fold9 | FAR SNR-matched Fold 9 | FAR oracle Fold 10 | gap clean→oracle | gap SNR-matched→oracle | sens (path. macro), SNR-matched | sens NORM / MI / STTC / CD / HYP, SNR-matched |
|---|---|---|---|---|---|---|---|---|
| ResNet18-1D | 0.568 ± 0.030 | 0.573 ± 0.028 | 0.524 ± 0.024 | 0.564 ± 0.012 | +0.004 | -0.040 | 0.939 ± 0.006 | 0.952 / 0.933 / 0.932 / 0.947 / 0.943 |
| TCN | 0.654 ± 0.047 | 0.586 ± 0.038 | 0.500 ± 0.008 | 0.527 ± 0.017 | +0.127 | -0.027 | 0.942 ± 0.002 | 0.947 / 0.936 / 0.925 / 0.951 / 0.954 |
| 1D-Transformer | 0.650 ± 0.014 | 0.674 ± 0.016 | 0.632 ± 0.001 | 0.635 ± 0.018 | +0.015 | -0.003 | 0.949 ± 0.004 | 0.939 / 0.942 / 0.939 / 0.958 / 0.955 |
| Bi-LSTM | 0.604 ± 0.032 | 0.583 ± 0.013 | 0.506 ± 0.017 | 0.538 ± 0.013 | +0.066 | -0.032 | 0.940 ± 0.004 | 0.949 / 0.930 / 0.929 / 0.951 / 0.949 |
| S4D | 0.580 ± 0.066 | 0.573 ± 0.052 | 0.534 ± 0.022 | 0.558 ± 0.008 | +0.021 | -0.024 | 0.941 ± 0.007 | 0.951 / 0.924 / 0.944 / 0.950 / 0.947 |
| BiMamba-2 | 0.686 ± 0.099 | 0.647 ± 0.064 | 0.554 ± 0.010 | 0.566 ± 0.009 | +0.120 | -0.012 | 0.947 ± 0.004 | 0.944 / 0.945 / 0.949 / 0.952 / 0.943 |

## (A) Threshold policies on Fold 10 at mixed_+0dB (noise-aware models)

| Model | FAR clean_fold9 | FAR mixed_snr_fold9 | FAR SNR-matched Fold 9 | FAR oracle Fold 10 | gap clean→oracle | gap SNR-matched→oracle | sens (path. macro), SNR-matched | sens NORM / MI / STTC / CD / HYP, SNR-matched |
|---|---|---|---|---|---|---|---|---|
| ResNet18-1D | 0.447 ± 0.016 | 0.451 ± 0.017 | 0.461 ± 0.017 | 0.481 ± 0.006 | -0.034 | -0.020 | 0.943 ± 0.002 | 0.956 / 0.952 / 0.940 / 0.943 / 0.939 |
| TCN | 0.480 ± 0.010 | 0.432 ± 0.008 | 0.427 ± 0.011 | 0.459 ± 0.010 | +0.021 | -0.032 | 0.940 ± 0.003 | 0.952 / 0.954 / 0.939 / 0.925 / 0.943 |
| 1D-Transformer | 0.516 ± 0.013 | 0.542 ± 0.016 | 0.513 ± 0.022 | 0.526 ± 0.017 | -0.009 | -0.013 | 0.944 ± 0.010 | 0.940 / 0.949 / 0.942 / 0.934 / 0.950 |
| Bi-LSTM | 0.468 ± 0.019 | 0.454 ± 0.005 | 0.449 ± 0.005 | 0.476 ± 0.013 | -0.008 | -0.026 | 0.943 ± 0.006 | 0.950 / 0.946 / 0.944 / 0.948 / 0.936 |
| S4D | 0.466 ± 0.035 | 0.460 ± 0.026 | 0.447 ± 0.004 | 0.488 ± 0.021 | -0.023 | -0.041 | 0.940 ± 0.003 | 0.949 / 0.939 / 0.942 / 0.942 / 0.939 |
| BiMamba-2 | 0.534 ± 0.061 | 0.497 ± 0.026 | 0.462 ± 0.020 | 0.482 ± 0.013 | +0.052 | -0.020 | 0.946 ± 0.002 | 0.957 / 0.944 / 0.944 / 0.941 / 0.955 |

## (B) Recalibration fitted on Fold 9 clean, evaluated on Fold 10 (macro over 5 classes)

| Arm | Fold-10 condition | method | α | β | ECE | mean P | prevalence |
|---|---|---|---|---|---|---|---|
| ResNet18-1D | clean | none | -0.186 | 0.825 | 0.0463 | 0.275 | 0.259 |
| ResNet18-1D | clean | temperature | -0.230 | 0.951 | 0.0433 | 0.278 | 0.259 |
| ResNet18-1D | clean | platt | +0.004 | 0.992 | 0.0212 | 0.259 | 0.259 |
| ResNet18-1D | mixed_-6dB | none | -0.051 | 1.058 | 0.0471 | 0.267 | 0.259 |
| ResNet18-1D | mixed_-6dB | temperature | -0.131 | 1.216 | 0.0516 | 0.275 | 0.259 |
| ResNet18-1D | mixed_-6dB | platt | +0.083 | 1.272 | 0.0384 | 0.251 | 0.259 |
| TCN | clean | none | -0.033 | 0.774 | 0.0417 | 0.263 | 0.259 |
| TCN | clean | temperature | -0.136 | 0.972 | 0.0307 | 0.270 | 0.259 |
| TCN | clean | platt | -0.002 | 0.998 | 0.0180 | 0.259 | 0.259 |
| TCN | mixed_-6dB | none | +0.078 | 1.152 | 0.0412 | 0.253 | 0.259 |
| TCN | mixed_-6dB | temperature | -0.080 | 1.441 | 0.0529 | 0.269 | 0.259 |
| TCN | mixed_-6dB | platt | +0.024 | 1.487 | 0.0520 | 0.258 | 0.259 |
| 1D-Transformer | clean | none | -0.045 | 0.761 | 0.0370 | 0.262 | 0.259 |
| 1D-Transformer | clean | temperature | -0.136 | 0.944 | 0.0246 | 0.271 | 0.259 |
| 1D-Transformer | clean | platt | -0.008 | 0.984 | 0.0193 | 0.259 | 0.259 |
| 1D-Transformer | mixed_-6dB | none | +0.065 | 0.897 | 0.0344 | 0.255 | 0.259 |
| 1D-Transformer | mixed_-6dB | temperature | -0.092 | 1.114 | 0.0314 | 0.271 | 0.259 |
| 1D-Transformer | mixed_-6dB | platt | +0.020 | 1.163 | 0.0283 | 0.257 | 0.259 |
| Bi-LSTM | clean | none | -0.261 | 0.720 | 0.0496 | 0.278 | 0.259 |
| Bi-LSTM | clean | temperature | -0.314 | 0.924 | 0.0360 | 0.285 | 0.259 |
| Bi-LSTM | clean | platt | -0.005 | 0.966 | 0.0205 | 0.259 | 0.259 |
| Bi-LSTM | mixed_-6dB | none | -0.215 | 0.913 | 0.0533 | 0.283 | 0.259 |
| Bi-LSTM | mixed_-6dB | temperature | -0.320 | 1.170 | 0.0539 | 0.298 | 0.259 |
| Bi-LSTM | mixed_-6dB | platt | -0.025 | 1.227 | 0.0326 | 0.262 | 0.259 |
| S4D | clean | none | -0.109 | 0.684 | 0.0497 | 0.267 | 0.259 |
| S4D | clean | temperature | -0.218 | 0.939 | 0.0343 | 0.277 | 0.259 |
| S4D | clean | platt | +0.003 | 0.994 | 0.0189 | 0.259 | 0.259 |
| S4D | mixed_-6dB | none | +0.007 | 0.826 | 0.0521 | 0.263 | 0.259 |
| S4D | mixed_-6dB | temperature | -0.185 | 1.134 | 0.0472 | 0.281 | 0.259 |
| S4D | mixed_-6dB | platt | +0.018 | 1.202 | 0.0333 | 0.259 | 0.259 |
| BiMamba-2 | clean | none | +0.115 | 0.661 | 0.0543 | 0.254 | 0.259 |
| BiMamba-2 | clean | temperature | -0.112 | 0.993 | 0.0300 | 0.269 | 0.259 |
| BiMamba-2 | clean | platt | +0.013 | 1.007 | 0.0199 | 0.258 | 0.259 |
| BiMamba-2 | mixed_-6dB | none | +0.121 | 0.828 | 0.0462 | 0.252 | 0.259 |
| BiMamba-2 | mixed_-6dB | temperature | -0.170 | 1.238 | 0.0463 | 0.280 | 0.259 |
| BiMamba-2 | mixed_-6dB | platt | -0.060 | 1.257 | 0.0444 | 0.267 | 0.259 |
| ResNet18-1D FA | clean | none | -1.145 | 1.283 | 0.1557 | 0.414 | 0.259 |
| ResNet18-1D FA | clean | temperature | -1.081 | 0.871 | 0.1115 | 0.370 | 0.259 |
| ResNet18-1D FA | clean | platt | +0.010 | 1.015 | 0.0334 | 0.258 | 0.259 |
| ResNet18-1D FA | mixed_-6dB | none | -1.038 | 1.886 | 0.1779 | 0.432 | 0.259 |
| ResNet18-1D FA | mixed_-6dB | temperature | -0.878 | 1.259 | 0.1257 | 0.384 | 0.259 |
| ResNet18-1D FA | mixed_-6dB | platt | +0.155 | 1.478 | 0.0578 | 0.241 | 0.259 |
| TCN FA | clean | none | -1.125 | 1.176 | 0.1376 | 0.394 | 0.259 |
| TCN FA | clean | temperature | -0.950 | 0.875 | 0.0964 | 0.353 | 0.259 |
| TCN FA | clean | platt | +0.005 | 1.007 | 0.0360 | 0.258 | 0.259 |
| TCN FA | mixed_-6dB | none | -1.013 | 2.044 | 0.1760 | 0.427 | 0.259 |
| TCN FA | mixed_-6dB | temperature | -0.803 | 1.540 | 0.1282 | 0.380 | 0.259 |
| TCN FA | mixed_-6dB | platt | +0.110 | 1.774 | 0.0765 | 0.244 | 0.259 |
| BiMamba-2 FA | clean | none | -1.096 | 1.181 | 0.1339 | 0.392 | 0.259 |
| BiMamba-2 FA | clean | temperature | -0.946 | 0.883 | 0.0957 | 0.353 | 0.259 |
| BiMamba-2 FA | clean | platt | +0.015 | 1.010 | 0.0336 | 0.257 | 0.259 |
| BiMamba-2 FA | mixed_-6dB | none | -1.024 | 1.646 | 0.1673 | 0.423 | 0.259 |
| BiMamba-2 FA | mixed_-6dB | temperature | -0.893 | 1.224 | 0.1310 | 0.385 | 0.259 |
| BiMamba-2 FA | mixed_-6dB | platt | +0.075 | 1.399 | 0.0610 | 0.247 | 0.259 |

## (B) Recalibration fitted on Fold 9 mixed_snr, evaluated on Fold 10 (macro over 5 classes)

| Arm | Fold-10 condition | method | α | β | ECE | mean P | prevalence |
|---|---|---|---|---|---|---|---|
| ResNet18-1D | clean | none | -0.186 | 0.825 | 0.0463 | 0.275 | 0.259 |
| ResNet18-1D | clean | temperature | -0.224 | 0.896 | 0.0432 | 0.276 | 0.259 |
| ResNet18-1D | clean | platt | -0.037 | 0.929 | 0.0233 | 0.262 | 0.259 |
| ResNet18-1D | mixed_-6dB | none | -0.051 | 1.058 | 0.0471 | 0.267 | 0.259 |
| ResNet18-1D | mixed_-6dB | temperature | -0.111 | 1.145 | 0.0465 | 0.271 | 0.259 |
| ResNet18-1D | mixed_-6dB | platt | +0.057 | 1.191 | 0.0299 | 0.253 | 0.259 |
| TCN | clean | none | -0.033 | 0.774 | 0.0417 | 0.263 | 0.259 |
| TCN | clean | temperature | -0.112 | 0.907 | 0.0309 | 0.268 | 0.259 |
| TCN | clean | platt | -0.021 | 0.915 | 0.0218 | 0.261 | 0.259 |
| TCN | mixed_-6dB | none | +0.078 | 1.152 | 0.0412 | 0.253 | 0.259 |
| TCN | mixed_-6dB | temperature | -0.039 | 1.343 | 0.0458 | 0.264 | 0.259 |
| TCN | mixed_-6dB | platt | +0.029 | 1.363 | 0.0420 | 0.256 | 0.259 |
| 1D-Transformer | clean | none | -0.045 | 0.761 | 0.0370 | 0.262 | 0.259 |
| 1D-Transformer | clean | temperature | -0.132 | 0.913 | 0.0245 | 0.270 | 0.259 |
| 1D-Transformer | clean | platt | -0.033 | 0.934 | 0.0208 | 0.261 | 0.259 |
| 1D-Transformer | mixed_-6dB | none | +0.065 | 0.897 | 0.0344 | 0.255 | 0.259 |
| 1D-Transformer | mixed_-6dB | temperature | -0.083 | 1.078 | 0.0287 | 0.270 | 0.259 |
| 1D-Transformer | mixed_-6dB | platt | +0.008 | 1.103 | 0.0239 | 0.258 | 0.259 |
| Bi-LSTM | clean | none | -0.261 | 0.720 | 0.0496 | 0.278 | 0.259 |
| Bi-LSTM | clean | temperature | -0.306 | 0.885 | 0.0362 | 0.284 | 0.259 |
| Bi-LSTM | clean | platt | -0.008 | 0.914 | 0.0221 | 0.260 | 0.259 |
| Bi-LSTM | mixed_-6dB | none | -0.215 | 0.913 | 0.0533 | 0.283 | 0.259 |
| Bi-LSTM | mixed_-6dB | temperature | -0.306 | 1.120 | 0.0503 | 0.295 | 0.259 |
| Bi-LSTM | mixed_-6dB | platt | -0.018 | 1.161 | 0.0272 | 0.261 | 0.259 |
| S4D | clean | none | -0.109 | 0.684 | 0.0497 | 0.267 | 0.259 |
| S4D | clean | temperature | -0.210 | 0.902 | 0.0340 | 0.276 | 0.259 |
| S4D | clean | platt | -0.005 | 0.945 | 0.0209 | 0.259 | 0.259 |
| S4D | mixed_-6dB | none | +0.007 | 0.826 | 0.0521 | 0.263 | 0.259 |
| S4D | mixed_-6dB | temperature | -0.172 | 1.089 | 0.0439 | 0.279 | 0.259 |
| S4D | mixed_-6dB | platt | +0.018 | 1.142 | 0.0270 | 0.258 | 0.259 |
| BiMamba-2 | clean | none | +0.115 | 0.661 | 0.0543 | 0.254 | 0.259 |
| BiMamba-2 | clean | temperature | -0.086 | 0.928 | 0.0313 | 0.267 | 0.259 |
| BiMamba-2 | clean | platt | +0.034 | 0.939 | 0.0219 | 0.257 | 0.259 |
| BiMamba-2 | mixed_-6dB | none | +0.121 | 0.828 | 0.0462 | 0.252 | 0.259 |
| BiMamba-2 | mixed_-6dB | temperature | -0.141 | 1.157 | 0.0404 | 0.276 | 0.259 |
| BiMamba-2 | mixed_-6dB | platt | -0.034 | 1.170 | 0.0326 | 0.263 | 0.259 |
| ResNet18-1D FA | clean | none | -1.145 | 1.283 | 0.1557 | 0.414 | 0.259 |
| ResNet18-1D FA | clean | temperature | -1.090 | 0.798 | 0.1055 | 0.363 | 0.259 |
| ResNet18-1D FA | clean | platt | -0.049 | 0.924 | 0.0332 | 0.263 | 0.259 |
| ResNet18-1D FA | mixed_-6dB | none | -1.038 | 1.886 | 0.1779 | 0.432 | 0.259 |
| ResNet18-1D FA | mixed_-6dB | temperature | -0.862 | 1.151 | 0.1185 | 0.377 | 0.259 |
| ResNet18-1D FA | mixed_-6dB | platt | +0.112 | 1.343 | 0.0466 | 0.246 | 0.259 |
| TCN FA | clean | none | -1.125 | 1.176 | 0.1376 | 0.394 | 0.259 |
| TCN FA | clean | temperature | -0.950 | 0.787 | 0.0887 | 0.345 | 0.259 |
| TCN FA | clean | platt | -0.038 | 0.890 | 0.0331 | 0.262 | 0.259 |
| TCN FA | mixed_-6dB | none | -1.013 | 2.044 | 0.1760 | 0.427 | 0.259 |
| TCN FA | mixed_-6dB | temperature | -0.776 | 1.381 | 0.1166 | 0.370 | 0.259 |
| TCN FA | mixed_-6dB | platt | +0.083 | 1.564 | 0.0641 | 0.247 | 0.259 |
| BiMamba-2 FA | clean | none | -1.096 | 1.181 | 0.1339 | 0.392 | 0.259 |
| BiMamba-2 FA | clean | temperature | -0.951 | 0.812 | 0.0911 | 0.347 | 0.259 |
| BiMamba-2 FA | clean | platt | -0.015 | 0.919 | 0.0346 | 0.261 | 0.259 |
| BiMamba-2 FA | mixed_-6dB | none | -1.024 | 1.646 | 0.1673 | 0.423 | 0.259 |
| BiMamba-2 FA | mixed_-6dB | temperature | -0.879 | 1.122 | 0.1224 | 0.379 | 0.259 |
| BiMamba-2 FA | mixed_-6dB | platt | +0.057 | 1.271 | 0.0496 | 0.250 | 0.259 |

## FAR invariance under recalibration

Max |Δ FAR@95| over all arms, seeds, methods, fit sources, both threshold rules and both Fold-10 conditions: 0 (monotone per-class maps preserve every per-class ranking, so re-locked 95 %-sensitivity thresholds select the same Fold-10 alarms).

## Summary (computed from the rows above)

- (A) ResNet18-1D, −6 dB: FAR − oracle FAR +0.004 (frozen clean_fold9) → -0.040 (Fold-9 SNR-matched); Fold-10 pathology-macro sensitivity 0.939 (target 0.95).
- (A) TCN, −6 dB: FAR − oracle FAR +0.127 (frozen clean_fold9) → -0.027 (Fold-9 SNR-matched); Fold-10 pathology-macro sensitivity 0.942 (target 0.95).
- (A) 1D-Transformer, −6 dB: FAR − oracle FAR +0.015 (frozen clean_fold9) → -0.003 (Fold-9 SNR-matched); Fold-10 pathology-macro sensitivity 0.949 (target 0.95).
- (A) Bi-LSTM, −6 dB: FAR − oracle FAR +0.066 (frozen clean_fold9) → -0.032 (Fold-9 SNR-matched); Fold-10 pathology-macro sensitivity 0.940 (target 0.95).
- (A) S4D, −6 dB: FAR − oracle FAR +0.021 (frozen clean_fold9) → -0.024 (Fold-9 SNR-matched); Fold-10 pathology-macro sensitivity 0.941 (target 0.95).
- (A) BiMamba-2, −6 dB: FAR − oracle FAR +0.120 (frozen clean_fold9) → -0.012 (Fold-9 SNR-matched); Fold-10 pathology-macro sensitivity 0.947 (target 0.95).
- (B) ResNet18-1D FA, Fold-10 clean, Platt fitted on Fold-9 clean: α -1.145 → +0.010, ECE 0.1557 → 0.0334, mean P 0.414 → 0.258 (prevalence 0.259); FAR@95 unchanged (max |Δ| 0).
- (B) TCN FA, Fold-10 clean, Platt fitted on Fold-9 clean: α -1.125 → +0.005, ECE 0.1376 → 0.0360, mean P 0.394 → 0.258 (prevalence 0.259); FAR@95 unchanged (max |Δ| 0).
- (B) BiMamba-2 FA, Fold-10 clean, Platt fitted on Fold-9 clean: α -1.096 → +0.015, ECE 0.1339 → 0.0336, mean P 0.392 → 0.257 (prevalence 0.259); FAR@95 unchanged (max |Δ| 0).


# Phase 6 exploratory contrasts (D-60)

Fold-10 test estimates at FROZEN Fold-9 thresholds; mean ± SD over seeds 42/123/456 (single models, no ensembling). Δ = A − B. CI: paired patient bootstrap B = 2000 (threshold metrics: joint Fold-9 re-lock + Fold-10 resampling). Holm within family; α = 0.05. Non-inferiority (margin 0.01): one-sided 95 % lower bound, H0 Δ ≤ −margin.

## X1_allpairs_na_far_m6 (Holm m = 15)

| id | A | B | endpoint | A | B | Δ | 95 % CI | p raw | p Holm | reject H0 |
|---|---|---|---|---|---|---|---|---|---|---|
| X1.1 | resnet1d18 NA | tcn NA | mixed_-6dB far95 [clean_fold9] | 0.5680 ± 0.0296 | 0.6535 ± 0.0472 | -0.0856 | [-0.1134, -0.0334] | 0.0010 | 0.0150 | yes |
| X1.2 | resnet1d18 NA | transformer1d NA | mixed_-6dB far95 [clean_fold9] | 0.5680 ± 0.0296 | 0.6500 ± 0.0138 | -0.0820 | [-0.1216, -0.0261] | 0.0030 | 0.0300 | yes |
| X1.3 | resnet1d18 NA | bilstm NA | mixed_-6dB far95 [clean_fold9] | 0.5680 ± 0.0296 | 0.6037 ± 0.0316 | -0.0357 | [-0.0713, +0.0092] | 0.1319 | 0.7256 | no |
| X1.4 | resnet1d18 NA | s4d NA | mixed_-6dB far95 [clean_fold9] | 0.5680 ± 0.0296 | 0.5797 ± 0.0663 | -0.0118 | [-0.0467, +0.0343] | 0.6737 | 1.0000 | no |
| X1.5 | resnet1d18 NA | bimamba2 NA | mixed_-6dB far95 [clean_fold9] | 0.5680 ± 0.0296 | 0.6858 ± 0.0991 | -0.1179 | [-0.1433, -0.0646] | 0.0010 | 0.0150 | yes |
| X1.6 | tcn NA | transformer1d NA | mixed_-6dB far95 [clean_fold9] | 0.6535 ± 0.0472 | 0.6500 ± 0.0138 | +0.0035 | [-0.0483, +0.0446] | 0.9915 | 1.0000 | no |
| X1.7 | tcn NA | bilstm NA | mixed_-6dB far95 [clean_fold9] | 0.6535 ± 0.0472 | 0.6037 ± 0.0316 | +0.0498 | [+0.0015, +0.0830] | 0.0440 | 0.3518 | no |
| X1.8 | tcn NA | s4d NA | mixed_-6dB far95 [clean_fold9] | 0.6535 ± 0.0472 | 0.5797 ± 0.0663 | +0.0738 | [+0.0244, +0.1082] | 0.0040 | 0.0360 | yes |
| X1.9 | tcn NA | bimamba2 NA | mixed_-6dB far95 [clean_fold9] | 0.6535 ± 0.0472 | 0.6858 ± 0.0991 | -0.0323 | [-0.0685, +0.0065] | 0.1209 | 0.7256 | no |
| X1.10 | transformer1d NA | bilstm NA | mixed_-6dB far95 [clean_fold9] | 0.6500 ± 0.0138 | 0.6037 ± 0.0316 | +0.0463 | [+0.0000, +0.0864] | 0.0510 | 0.3568 | no |
| X1.11 | transformer1d NA | s4d NA | mixed_-6dB far95 [clean_fold9] | 0.6500 ± 0.0138 | 0.5797 ± 0.0663 | +0.0702 | [+0.0252, +0.1094] | 0.0010 | 0.0150 | yes |
| X1.12 | transformer1d NA | bimamba2 NA | mixed_-6dB far95 [clean_fold9] | 0.6500 ± 0.0138 | 0.6858 ± 0.0991 | -0.0358 | [-0.0682, +0.0108] | 0.1439 | 0.7256 | no |
| X1.13 | bilstm NA | s4d NA | mixed_-6dB far95 [clean_fold9] | 0.6037 ± 0.0316 | 0.5797 ± 0.0663 | +0.0239 | [-0.0191, +0.0643] | 0.2859 | 0.8576 | no |
| X1.14 | bilstm NA | bimamba2 NA | mixed_-6dB far95 [clean_fold9] | 0.6037 ± 0.0316 | 0.6858 ± 0.0991 | -0.0821 | [-0.1109, -0.0361] | 0.0020 | 0.0220 | yes |
| X1.15 | s4d NA | bimamba2 NA | mixed_-6dB far95 [clean_fold9] | 0.5797 ± 0.0663 | 0.6858 ± 0.0991 | -0.1061 | [-0.1341, -0.0601] | 0.0010 | 0.0150 | yes |

## X2_allpairs_na_auroc_m6 (Holm m = 15)

| id | A | B | endpoint | A | B | Δ | 95 % CI | p raw | p Holm | reject H0 |
|---|---|---|---|---|---|---|---|---|---|---|
| X2.1 | resnet1d18 NA | tcn NA | mixed_-6dB auroc | 0.8718 ± 0.0025 | 0.8806 ± 0.0013 | -0.0088 | [-0.0121, -0.0055] | 0.0010 | 0.0150 | yes |
| X2.2 | resnet1d18 NA | transformer1d NA | mixed_-6dB auroc | 0.8718 ± 0.0025 | 0.8401 ± 0.0053 | +0.0317 | [+0.0250, +0.0381] | 0.0010 | 0.0150 | yes |
| X2.3 | resnet1d18 NA | bilstm NA | mixed_-6dB auroc | 0.8718 ± 0.0025 | 0.8763 ± 0.0011 | -0.0045 | [-0.0085, -0.0005] | 0.0300 | 0.1499 | no |
| X2.4 | resnet1d18 NA | s4d NA | mixed_-6dB auroc | 0.8718 ± 0.0025 | 0.8693 ± 0.0032 | +0.0025 | [-0.0017, +0.0068] | 0.2629 | 0.7886 | no |
| X2.5 | resnet1d18 NA | bimamba2 NA | mixed_-6dB auroc | 0.8718 ± 0.0025 | 0.8716 ± 0.0023 | +0.0002 | [-0.0037, +0.0040] | 0.8916 | 0.8916 | no |
| X2.6 | tcn NA | transformer1d NA | mixed_-6dB auroc | 0.8806 ± 0.0013 | 0.8401 ± 0.0053 | +0.0405 | [+0.0339, +0.0467] | 0.0010 | 0.0150 | yes |
| X2.7 | tcn NA | bilstm NA | mixed_-6dB auroc | 0.8806 ± 0.0013 | 0.8763 ± 0.0011 | +0.0043 | [+0.0005, +0.0078] | 0.0310 | 0.1499 | no |
| X2.8 | tcn NA | s4d NA | mixed_-6dB auroc | 0.8806 ± 0.0013 | 0.8693 ± 0.0032 | +0.0113 | [+0.0073, +0.0149] | 0.0010 | 0.0150 | yes |
| X2.9 | tcn NA | bimamba2 NA | mixed_-6dB auroc | 0.8806 ± 0.0013 | 0.8716 ± 0.0023 | +0.0090 | [+0.0051, +0.0126] | 0.0010 | 0.0150 | yes |
| X2.10 | transformer1d NA | bilstm NA | mixed_-6dB auroc | 0.8401 ± 0.0053 | 0.8763 ± 0.0011 | -0.0362 | [-0.0426, -0.0300] | 0.0010 | 0.0150 | yes |
| X2.11 | transformer1d NA | s4d NA | mixed_-6dB auroc | 0.8401 ± 0.0053 | 0.8693 ± 0.0032 | -0.0292 | [-0.0355, -0.0227] | 0.0010 | 0.0150 | yes |
| X2.12 | transformer1d NA | bimamba2 NA | mixed_-6dB auroc | 0.8401 ± 0.0053 | 0.8716 ± 0.0023 | -0.0315 | [-0.0374, -0.0254] | 0.0010 | 0.0150 | yes |
| X2.13 | bilstm NA | s4d NA | mixed_-6dB auroc | 0.8763 ± 0.0011 | 0.8693 ± 0.0032 | +0.0070 | [+0.0028, +0.0112] | 0.0020 | 0.0150 | yes |
| X2.14 | bilstm NA | bimamba2 NA | mixed_-6dB auroc | 0.8763 ± 0.0011 | 0.8716 ± 0.0023 | +0.0047 | [+0.0010, +0.0082] | 0.0180 | 0.1079 | no |
| X2.15 | s4d NA | bimamba2 NA | mixed_-6dB auroc | 0.8693 ± 0.0032 | 0.8716 ± 0.0023 | -0.0023 | [-0.0064, +0.0018] | 0.2849 | 0.7886 | no |

## X3_h1_mixed_snr_policy (Holm m = 1)

| id | A | B | endpoint | A | B | Δ | 95 % CI | p raw | p Holm | reject H0 |
|---|---|---|---|---|---|---|---|---|---|---|
| X3.1 | bimamba2 NA | resnet1d18 NA | mixed_-6dB far95 [mixed_snr_fold9] | 0.6471 ± 0.0642 | 0.5732 ± 0.0279 | +0.0739 | [+0.0344, +0.1077] | 0.0010 | 0.0010 | yes |

## X4_h1_snr_grid (Holm m = 6)

| id | A | B | endpoint | A | B | Δ | 95 % CI | p raw | p Holm | reject H0 |
|---|---|---|---|---|---|---|---|---|---|---|
| X4.0 | bimamba2 NA | resnet1d18 NA | SNR-avg(-6..24 dB) far95 [clean_fold9] | 0.4854 ± 0.0402 | 0.4342 ± 0.0119 | +0.0513 | [+0.0098, +0.0754] | 0.0150 | 0.0750 | no |
| X4.1 | bimamba2 NA | resnet1d18 NA | mixed_+0dB far95 [clean_fold9] | 0.5338 ± 0.0614 | 0.4469 ± 0.0161 | +0.0869 | [+0.0425, +0.1153] | 0.0010 | 0.0060 | yes |
| X4.2 | bimamba2 NA | resnet1d18 NA | mixed_+6dB far95 [clean_fold9] | 0.4483 ± 0.0301 | 0.4043 ± 0.0105 | +0.0441 | [+0.0043, +0.0688] | 0.0290 | 0.1159 | no |
| X4.3 | bimamba2 NA | resnet1d18 NA | mixed_+12dB far95 [clean_fold9] | 0.4221 ± 0.0202 | 0.3961 ± 0.0137 | +0.0260 | [-0.0123, +0.0494] | 0.2299 | 0.6897 | no |
| X4.4 | bimamba2 NA | resnet1d18 NA | mixed_+18dB far95 [clean_fold9] | 0.4124 ± 0.0195 | 0.3946 ± 0.0147 | +0.0178 | [-0.0200, +0.0401] | 0.5027 | 1.0000 | no |
| X4.5 | bimamba2 NA | resnet1d18 NA | mixed_+24dB far95 [clean_fold9] | 0.4101 ± 0.0158 | 0.3952 ± 0.0155 | +0.0149 | [-0.0224, +0.0383] | 0.5787 | 1.0000 | no |

## X5_bandpass_train_vs_inference_bp (Holm m = 2)

| id | A | B | endpoint | A | B | Δ | 95 % CI | p raw | p Holm | reject H0 |
|---|---|---|---|---|---|---|---|---|---|---|
| X5.1 | abl:resnet1d18 clean_bp | resnet1d18 clean | mixed_-6dB_bp auroc | 0.7603 ± 0.0174 | 0.7788 ± 0.0157 | -0.0185 | [-0.0246, -0.0122] | 0.0010 | 0.0020 | yes |
| X5.2 | abl:tcn clean_bp | tcn clean | mixed_-6dB_bp auroc | 0.7915 ± 0.0042 | 0.8273 ± 0.0120 | -0.0359 | [-0.0412, -0.0305] | 0.0010 | 0.0020 | yes |

## X6_single_artifact_h1 (Holm m = 3)

| id | A | B | endpoint | A | B | Δ | 95 % CI | p raw | p Holm | reject H0 |
|---|---|---|---|---|---|---|---|---|---|---|
| X6.1 | bimamba2 NA | resnet1d18 NA | bw_-6dB far95 [clean_fold9] | 0.5324 ± 0.1049 | 0.4659 ± 0.0210 | +0.0665 | [+0.0189, +0.0928] | 0.0030 | 0.0030 | yes |
| X6.2 | bimamba2 NA | resnet1d18 NA | ma_-6dB far95 [clean_fold9] | 0.6729 ± 0.0919 | 0.5161 ± 0.0280 | +0.1568 | [+0.1056, +0.1833] | 0.0010 | 0.0030 | yes |
| X6.3 | bimamba2 NA | resnet1d18 NA | em_-6dB far95 [clean_fold9] | 0.7908 ± 0.0893 | 0.6957 ± 0.0433 | +0.0952 | [+0.0458, +0.1220] | 0.0010 | 0.0030 | yes |

Integrity: {"n_fold9_records": 2146, "n_fold9_patients": 1917, "n_fold10_records": 2158, "n_fold10_patients": 1877, "fold9_fold10_overlap": 0, "fold10_folds1to8_overlap": 0, "fold9_folds1to8_overlap": 0, "synthetic": false, "point_vs_test_metrics_checked": 348}

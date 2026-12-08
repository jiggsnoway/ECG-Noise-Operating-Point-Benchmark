# Phase 6 confirmatory contrasts (D-60)

Fold-10 test estimates at FROZEN Fold-9 thresholds; mean ± SD over seeds 42/123/456 (single models, no ensembling). Δ = A − B. CI: paired patient bootstrap B = 2000 (threshold metrics: joint Fold-9 re-lock + Fold-10 resampling). Holm within family; α = 0.05. Non-inferiority (margin 0.01): one-sided 95 % lower bound, H0 Δ ≤ −margin.

## F1_H1_architecture (Holm m = 4)

| id | A | B | endpoint | A | B | Δ | 95 % CI | p raw | p Holm | reject H0 |
|---|---|---|---|---|---|---|---|---|---|---|
| F1.1 | bimamba2 NA | resnet1d18 NA | mixed_-6dB far95 [clean_fold9] | 0.6858 ± 0.0991 | 0.5680 ± 0.0296 | +0.1179 | [+0.0646, +0.1433] | 0.0010 | 0.0040 | yes |
| F1.2 | bimamba2 NA | resnet1d18 NA | mixed_-6dB auroc | 0.8716 ± 0.0023 | 0.8718 ± 0.0025 | -0.0002 | [-0.0040, +0.0037] | 0.8916 | 1.0000 | no |
| F1.3 | bimamba2 NA | resnet1d18 NA | clean@native_noisy far95 [clean_fold9] | 0.4082 ± 0.0249 | 0.3831 ± 0.0180 | +0.0251 | [-0.0130, +0.0505] | 0.2049 | 0.6147 | no |
| F1.4 | bimamba2 NA | resnet1d18 NA | clean far95 [clean_fold9] | 0.4084 ± 0.0165 | 0.3956 ± 0.0147 | +0.0129 | [-0.0248, +0.0359] | 0.6837 | 1.0000 | no |

## F2_H2_clean_noninferiority (Holm m = 1)

| id | A | B | endpoint | A | B | Δ | 95 % CI | p raw | p Holm | reject H0 |
|---|---|---|---|---|---|---|---|---|---|---|
| F2.1 | bimamba2 NA | tcn clean | clean auroc (NI) | 0.9070 ± 0.0018 | 0.9089 ± 0.0007 | -0.0020 | [-0.0048, ∞] | 0.0005 | 0.0005 | yes |

## F3_H4_threshold_transfer (Holm m = 6)

| id | A | B | endpoint | A | B | Δ | 95 % CI | p raw | p Holm | reject H0 |
|---|---|---|---|---|---|---|---|---|---|---|
| F3.1 | resnet1d18 NA | resnet1d18 clean | mixed_-6dB far95 [clean_fold9] | 0.5680 ± 0.0296 | 0.8496 ± 0.0964 | -0.2816 | [-0.3201, -0.2118] | 0.0010 | 0.0060 | yes |
| F3.2 | tcn NA | tcn clean | mixed_-6dB far95 [clean_fold9] | 0.6535 ± 0.0472 | 0.9576 ± 0.0349 | -0.3041 | [-0.3665, -0.2450] | 0.0010 | 0.0060 | yes |
| F3.3 | transformer1d NA | transformer1d clean | mixed_-6dB far95 [clean_fold9] | 0.6500 ± 0.0138 | 0.9169 ± 0.0227 | -0.2669 | [-0.2958, -0.2237] | 0.0010 | 0.0060 | yes |
| F3.4 | bilstm NA | bilstm clean | mixed_-6dB far95 [clean_fold9] | 0.6037 ± 0.0316 | 0.8899 ± 0.0592 | -0.2862 | [-0.3198, -0.2205] | 0.0010 | 0.0060 | yes |
| F3.5 | s4d NA | s4d clean | mixed_-6dB far95 [clean_fold9] | 0.5797 ± 0.0663 | 0.7147 ± 0.0982 | -0.1349 | [-0.1825, -0.0849] | 0.0010 | 0.0060 | yes |
| F3.6 | bimamba2 NA | bimamba2 clean | mixed_-6dB far95 [clean_fold9] | 0.6858 ± 0.0991 | 0.8621 ± 0.0726 | -0.1762 | [-0.2169, -0.1314] | 0.0010 | 0.0060 | yes |

## F4_H5_loss (Holm m = 6)

| id | A | B | endpoint | A | B | Δ | 95 % CI | p raw | p Holm | reject H0 |
|---|---|---|---|---|---|---|---|---|---|---|
| F4.1 | abl:resnet1d18 NA_fa | resnet1d18 NA | mixed_-6dB far95 [clean_fold9] | 0.6036 ± 0.0829 | 0.5680 ± 0.0296 | +0.0356 | [-0.0134, +0.0506] | 0.2499 | 0.2499 | no |
| F4.2 | abl:tcn NA_fa | tcn NA | mixed_-6dB far95 [clean_fold9] | 0.7309 ± 0.0385 | 0.6535 ± 0.0472 | +0.0774 | [+0.0382, +0.1041] | 0.0010 | 0.0030 | yes |
| F4.3 | abl:bimamba2 NA_fa | bimamba2 NA | mixed_-6dB far95 [clean_fold9] | 0.7288 ± 0.1044 | 0.6858 ± 0.0991 | +0.0430 | [+0.0069, +0.0774] | 0.0210 | 0.0420 | yes |
| F4.4 | abl:resnet1d18 NA_fa | resnet1d18 NA | clean auroc (NI) | 0.8985 ± 0.0026 | 0.9023 ± 0.0013 | -0.0037 | [-0.0055, ∞] | 0.0005 | 0.0030 | yes |
| F4.5 | abl:tcn NA_fa | tcn NA | clean auroc (NI) | 0.9061 ± 0.0003 | 0.9076 ± 0.0013 | -0.0016 | [-0.0030, ∞] | 0.0005 | 0.0030 | yes |
| F4.6 | abl:bimamba2 NA_fa | bimamba2 NA | clean auroc (NI) | 0.9030 ± 0.0034 | 0.9070 ± 0.0018 | -0.0040 | [-0.0062, ∞] | 0.0005 | 0.0030 | yes |

Integrity: {"n_fold9_records": 2146, "n_fold9_patients": 1917, "n_fold10_records": 2158, "n_fold10_patients": 1877, "fold9_fold10_overlap": 0, "fold10_folds1to8_overlap": 0, "fold9_folds1to8_overlap": 0, "synthetic": false, "point_vs_test_metrics_checked": 348}

# Phase 9B.2 confirmatory contrasts on georgia_g12ec (D-64)

B = 2000 record-level bootstrap resamples (seed 20261209), seed-averaged paired contrasts, Holm within family, alpha 0.05. G12EC has no patient identifier: CIs ignore within-patient correlation. Cohort: {"n_headers": 10344, "short": 46, "zero_mapped": 1650, "bad_leads": 0, "longer_than_10s": 0, "n_included": 8064, "n_included_broad_sttc": 8648, "zero_mapped_primary_only": 584}

| Test | Contrast | Arch | A mean ± SD | B mean ± SD | Delta | CI | p raw | p Holm | Reject H0 |
|---|---|---|---|---|---|---|---|---|---|
| E1_resnet1d18 | NA - clean-trained, clean-locked FAR, -6 dB | ResNet18-1D | 0.698 ± 0.011 | 0.871 ± 0.094 | -0.173 | (-inf, -0.168] | 5.0e-04 | 0.0030 | yes |
| E1_bilstm | NA - clean-trained, clean-locked FAR, -6 dB | BiLSTM | 0.709 ± 0.024 | 0.907 ± 0.051 | -0.198 | (-inf, -0.193] | 5.0e-04 | 0.0030 | yes |
| E1_tcn | NA - clean-trained, clean-locked FAR, -6 dB | TCN | 0.754 ± 0.038 | 0.965 ± 0.029 | -0.210 | (-inf, -0.205] | 5.0e-04 | 0.0030 | yes |
| E1_transformer1d | NA - clean-trained, clean-locked FAR, -6 dB | Transformer-1D | 0.741 ± 0.001 | 0.935 ± 0.018 | -0.194 | (-inf, -0.189] | 5.0e-04 | 0.0030 | yes |
| E1_s4d | NA - clean-trained, clean-locked FAR, -6 dB | S4D | 0.696 ± 0.052 | 0.743 ± 0.104 | -0.047 | (-inf, -0.041] | 5.0e-04 | 0.0030 | yes |
| E1_bimamba2 | NA - clean-trained, clean-locked FAR, -6 dB | BiMamba-2 | 0.771 ± 0.079 | 0.887 ± 0.064 | -0.117 | (-inf, -0.112] | 5.0e-04 | 0.0030 | yes |
| E2_far | BiMamba-2 NA - ResNet18-1D NA, clean-locked FAR, -6 dB | bimamba2 vs resnet1d18 | 0.771 ± 0.079 | 0.698 ± 0.011 | +0.073 | [0.069, 0.077] | 1.0e-03 | 0.0020 | yes |
| E2_auroc | BiMamba-2 NA - ResNet18-1D NA, macro AUROC, -6 dB | bimamba2 vs resnet1d18 | 0.765 ± 2.0e-05 | 0.765 ± 0.002 | -0.000 | [-0.015, 0.014] | 0.9975 | 0.9975 | no |
| E3_bimamba2 | NA: blind-routed - clean-locked FAR, -6 dB | BiMamba-2 | 0.666 ± 0.010 | 0.771 ± 0.079 | -0.105 | [-0.108, -0.102] | 1.0e-03 | 0.0030 | yes |
| E3_tcn | NA: blind-routed - clean-locked FAR, -6 dB | TCN | 0.643 ± 0.005 | 0.754 ± 0.038 | -0.112 | [-0.115, -0.109] | 1.0e-03 | 0.0030 | yes |
| E3_resnet1d18 | NA: blind-routed - clean-locked FAR, -6 dB | ResNet18-1D | 0.658 ± 0.019 | 0.698 ± 0.011 | -0.040 | [-0.043, -0.038] | 1.0e-03 | 0.0030 | yes |
| E4_resnet1d18 | NA: blind-routed - clean-locked FAR, clean as-recorded (NI margin +0.02) | ResNet18-1D | 0.574 ± 0.018 | 0.568 ± 0.019 | +0.006 | (-inf, 0.007] | 5.0e-04 | 0.0030 | yes |
| E4_bilstm | NA: blind-routed - clean-locked FAR, clean as-recorded (NI margin +0.02) | BiLSTM | 0.556 ± 0.021 | 0.550 ± 0.017 | +0.006 | (-inf, 0.006] | 5.0e-04 | 0.0030 | yes |
| E4_tcn | NA: blind-routed - clean-locked FAR, clean as-recorded (NI margin +0.02) | TCN | 0.548 ± 0.005 | 0.552 ± 0.006 | -0.004 | (-inf, -0.004] | 5.0e-04 | 0.0030 | yes |
| E4_transformer1d | NA: blind-routed - clean-locked FAR, clean as-recorded (NI margin +0.02) | Transformer-1D | 0.585 ± 0.016 | 0.584 ± 0.012 | +0.001 | (-inf, 0.002] | 5.0e-04 | 0.0030 | yes |
| E4_s4d | NA: blind-routed - clean-locked FAR, clean as-recorded (NI margin +0.02) | S4D | 0.567 ± 0.007 | 0.565 ± 0.008 | +0.002 | (-inf, 0.003] | 5.0e-04 | 0.0030 | yes |
| E4_bimamba2 | NA: blind-routed - clean-locked FAR, clean as-recorded (NI margin +0.02) | BiMamba-2 | 0.556 ± 0.007 | 0.558 ± 0.009 | -0.002 | (-inf, -0.002] | 5.0e-04 | 0.0030 | yes |

E3 realised macro pathology sensitivity (blind-routed vs clean-locked, paired delta, 95% CI):

- BiMamba-2: 0.911 vs 0.956, delta -0.045 [-0.104, -0.020]
- TCN: 0.937 vs 0.973, delta -0.036 [-0.039, -0.034]
- ResNet18-1D: 0.906 vs 0.931, delta -0.026 [-0.055, -0.012]

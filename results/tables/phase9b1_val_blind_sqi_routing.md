# Phase 9B.1 Fold-9 gate: blind-SQI-routed thresholds (noise-aware models, 3 seeds)

5-fold patient-grouped CV inside Fold 9 (seed 42). FAR = macro false-alarm rate over MI/STTC/CD/HYP; cells are mean ± SD over seeds 42/123/456. Sens = macro pathology sensitivity; per-class sensitivity for all five classes is in the CSV. Target sensitivity 0.95.

## Clean

| Architecture | Clean-locked (CV) FAR | Clean-locked (CV) Sens | Blind-routed interp FAR | Blind-routed interp Sens | Blind-routed nearest FAR | Blind-routed nearest Sens | True-SNR routed (upper bound) FAR | True-SNR routed (upper bound) Sens |
|---|---|---|---|---|---|---|---|---|
| ResNet18-1D | 0.406 ± 0.016 | 0.949 ± 0.001 | 0.405 ± 0.016 | 0.949 ± 0.001 | 0.406 ± 0.016 | 0.949 ± 0.001 | 0.406 ± 0.016 | 0.949 ± 0.001 |
| BiLSTM | 0.382 ± 0.018 | 0.949 ± 0.002 | 0.381 ± 0.018 | 0.949 ± 0.003 | 0.382 ± 0.018 | 0.949 ± 0.002 | 0.382 ± 0.018 | 0.949 ± 0.002 |
| TCN | 0.389 ± 0.008 | 0.948 ± 0.002 | 0.388 ± 0.008 | 0.948 ± 0.002 | 0.389 ± 0.008 | 0.948 ± 0.002 | 0.389 ± 0.008 | 0.948 ± 0.002 |
| Transformer-1D | 0.414 ± 0.007 | 0.948 ± 0.001 | 0.413 ± 0.007 | 0.948 ± 0.001 | 0.414 ± 0.007 | 0.948 ± 0.001 | 0.414 ± 0.007 | 0.948 ± 0.001 |
| S4D | 0.409 ± 0.000 | 0.950 ± 0.001 | 0.408 ± 0.001 | 0.950 ± 0.001 | 0.409 ± 0.000 | 0.950 ± 0.001 | 0.409 ± 0.000 | 0.950 ± 0.001 |
| BiMamba-2 | 0.405 ± 0.014 | 0.948 ± 0.001 | 0.404 ± 0.014 | 0.948 ± 0.001 | 0.405 ± 0.014 | 0.948 ± 0.001 | 0.405 ± 0.014 | 0.948 ± 0.001 |

## 0 dB

| Architecture | Clean-locked (CV) FAR | Clean-locked (CV) Sens | Blind-routed interp FAR | Blind-routed interp Sens | Blind-routed nearest FAR | Blind-routed nearest Sens | True-SNR routed (upper bound) FAR | True-SNR routed (upper bound) Sens |
|---|---|---|---|---|---|---|---|---|
| ResNet18-1D | 0.451 ± 0.012 | 0.949 ± 0.005 | 0.453 ± 0.013 | 0.948 ± 0.001 | 0.455 ± 0.014 | 0.948 ± 0.002 | 0.456 ± 0.014 | 0.949 ± 0.002 |
| BiLSTM | 0.462 ± 0.023 | 0.954 ± 0.006 | 0.443 ± 0.008 | 0.949 ± 0.000 | 0.444 ± 0.007 | 0.950 ± 0.001 | 0.444 ± 0.007 | 0.950 ± 0.001 |
| TCN | 0.470 ± 0.012 | 0.962 ± 0.002 | 0.419 ± 0.011 | 0.947 ± 0.002 | 0.421 ± 0.013 | 0.948 ± 0.000 | 0.420 ± 0.014 | 0.949 ± 0.001 |
| Transformer-1D | 0.503 ± 0.016 | 0.949 ± 0.007 | 0.499 ± 0.010 | 0.949 ± 0.003 | 0.501 ± 0.013 | 0.950 ± 0.001 | 0.500 ± 0.017 | 0.950 ± 0.001 |
| S4D | 0.473 ± 0.032 | 0.954 ± 0.009 | 0.453 ± 0.006 | 0.948 ± 0.002 | 0.455 ± 0.008 | 0.948 ± 0.002 | 0.455 ± 0.011 | 0.948 ± 0.002 |
| BiMamba-2 | 0.517 ± 0.062 | 0.964 ± 0.013 | 0.449 ± 0.024 | 0.949 ± 0.002 | 0.451 ± 0.026 | 0.947 ± 0.001 | 0.449 ± 0.028 | 0.948 ± 0.001 |

## -6 dB

| Architecture | Clean-locked (CV) FAR | Clean-locked (CV) Sens | Blind-routed interp FAR | Blind-routed interp Sens | Blind-routed nearest FAR | Blind-routed nearest Sens | True-SNR routed (upper bound) FAR | True-SNR routed (upper bound) Sens |
|---|---|---|---|---|---|---|---|---|
| ResNet18-1D | 0.568 ± 0.029 | 0.958 ± 0.011 | 0.528 ± 0.019 | 0.952 ± 0.002 | 0.523 ± 0.019 | 0.950 ± 0.003 | 0.515 ± 0.020 | 0.949 ± 0.002 |
| BiLSTM | 0.595 ± 0.031 | 0.970 ± 0.007 | 0.521 ± 0.013 | 0.954 ± 0.003 | 0.516 ± 0.016 | 0.953 ± 0.003 | 0.507 ± 0.020 | 0.949 ± 0.002 |
| TCN | 0.615 ± 0.054 | 0.977 ± 0.011 | 0.495 ± 0.012 | 0.955 ± 0.005 | 0.491 ± 0.007 | 0.949 ± 0.001 | 0.481 ± 0.003 | 0.947 ± 0.000 |
| Transformer-1D | 0.624 ± 0.014 | 0.951 ± 0.002 | 0.611 ± 0.005 | 0.950 ± 0.004 | 0.612 ± 0.004 | 0.949 ± 0.001 | 0.610 ± 0.004 | 0.948 ± 0.000 |
| S4D | 0.588 ± 0.062 | 0.962 ± 0.011 | 0.547 ± 0.023 | 0.951 ± 0.003 | 0.547 ± 0.023 | 0.950 ± 0.001 | 0.543 ± 0.023 | 0.949 ± 0.002 |
| BiMamba-2 | 0.662 ± 0.107 | 0.973 ± 0.019 | 0.544 ± 0.023 | 0.953 ± 0.004 | 0.539 ± 0.016 | 0.950 ± 0.001 | 0.532 ± 0.011 | 0.949 ± 0.001 |

## Per-class sensitivity, blind-routed interp (mean over seeds)

| Architecture | Condition | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|
| ResNet18-1D | Clean | 0.950 | 0.948 | 0.948 | 0.950 | 0.949 |
| ResNet18-1D | 0 dB | 0.950 | 0.947 | 0.946 | 0.951 | 0.948 |
| ResNet18-1D | -6 dB | 0.945 | 0.951 | 0.956 | 0.952 | 0.949 |
| BiLSTM | Clean | 0.949 | 0.947 | 0.949 | 0.949 | 0.950 |
| BiLSTM | 0 dB | 0.949 | 0.947 | 0.949 | 0.952 | 0.949 |
| BiLSTM | -6 dB | 0.948 | 0.954 | 0.957 | 0.949 | 0.958 |
| TCN | Clean | 0.948 | 0.948 | 0.951 | 0.948 | 0.945 |
| TCN | 0 dB | 0.949 | 0.946 | 0.947 | 0.949 | 0.944 |
| TCN | -6 dB | 0.950 | 0.954 | 0.960 | 0.950 | 0.954 |
| Transformer-1D | Clean | 0.948 | 0.949 | 0.949 | 0.948 | 0.947 |
| Transformer-1D | 0 dB | 0.950 | 0.946 | 0.952 | 0.949 | 0.949 |
| Transformer-1D | -6 dB | 0.951 | 0.953 | 0.948 | 0.948 | 0.951 |
| S4D | Clean | 0.949 | 0.949 | 0.949 | 0.949 | 0.951 |
| S4D | 0 dB | 0.951 | 0.945 | 0.946 | 0.950 | 0.950 |
| S4D | -6 dB | 0.950 | 0.954 | 0.950 | 0.946 | 0.955 |
| BiMamba-2 | Clean | 0.951 | 0.948 | 0.949 | 0.947 | 0.948 |
| BiMamba-2 | 0 dB | 0.948 | 0.951 | 0.951 | 0.946 | 0.949 |
| BiMamba-2 | -6 dB | 0.949 | 0.954 | 0.955 | 0.954 | 0.948 |

## Gate (criteria fixed before results)

```
{
  "criteria": {
    "G1_clean_far_margin": 0.01,
    "G2_min_macro_sens": 0.93,
    "G3_bimamba2_far_and_sd": true,
    "G4_oracle_gap": 0.02
  },
  "G1_clean_far": {
    "resnet1d18": true,
    "bilstm": true,
    "tcn": true,
    "transformer1d": true,
    "s4d": true,
    "bimamba2": true
  },
  "G2_sensitivity": {
    "resnet1d18": true,
    "bilstm": true,
    "tcn": true,
    "transformer1d": true,
    "s4d": true,
    "bimamba2": true
  },
  "G3_bimamba2": {
    "far_lower": true,
    "seed_sd_not_higher": true
  },
  "G4_oracle_gap_informational": {
    "resnet1d18": true,
    "bilstm": true,
    "tcn": true,
    "transformer1d": true,
    "s4d": true,
    "bimamba2": true
  },
  "GO": true
}
```

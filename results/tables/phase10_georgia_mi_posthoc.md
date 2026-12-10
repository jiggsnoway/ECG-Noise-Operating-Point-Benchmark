# Georgia G12EC: MI uncertainty and MI-excluded sensitivity (POST HOC, EXPLORATORY)

MI-positive records in the primary cohort: 7; one record changes a seed's MI sensitivity by 0.143. Exact Clopper-Pearson 95% CI for k of 7:

- 7/7: [0.590, 1.000]
- 6/7: [0.421, 0.996]
- 5/7: [0.290, 0.963]
- 4/7: [0.184, 0.901]
- 3/7: [0.099, 0.816]
- 2/7: [0.037, 0.710]
- 1/7: [0.004, 0.579]
- 0/7: [0.000, 0.410]

| Arch | Regime | Cond | Policy | MI TP per seed | MI CI range | 4-class macro | 3-class macro (no MI) |
|---|---|---|---|---|---|---|---|
| ResNet18-1D | clean | clean | clean_locked | 6/6/6 | [0.421, 0.996] | 0.891 | 0.902 +/- 0.009 |
| ResNet18-1D | clean | mixed_+0dB | clean_locked | 7/6/7 | [0.421, 1.000] | 0.914 | 0.901 +/- 0.056 |
| ResNet18-1D | clean | mixed_-6dB | clean_locked | 7/6/6 | [0.421, 1.000] | 0.894 | 0.890 +/- 0.113 |
| ResNet18-1D | noise_aware | clean | clean_locked | 6/6/6 | [0.421, 0.996] | 0.894 | 0.907 +/- 0.016 |
| ResNet18-1D | noise_aware | clean | blind_routed | 6/6/6 | [0.421, 0.996] | 0.898 | 0.911 +/- 0.017 |
| ResNet18-1D | noise_aware | mixed_+0dB | clean_locked | 6/6/6 | [0.421, 0.996] | 0.903 | 0.919 +/- 0.011 |
| ResNet18-1D | noise_aware | mixed_+0dB | blind_routed | 6/6/6 | [0.421, 0.996] | 0.902 | 0.917 +/- 0.009 |
| ResNet18-1D | noise_aware | mixed_-6dB | clean_locked | 6/6/7 | [0.421, 1.000] | 0.931 | 0.940 +/- 0.008 |
| ResNet18-1D | noise_aware | mixed_-6dB | blind_routed | 6/6/6 | [0.421, 0.996] | 0.906 | 0.922 +/- 0.006 |
| BiLSTM | clean | clean | clean_locked | 6/6/6 | [0.421, 0.996] | 0.894 | 0.906 +/- 0.011 |
| BiLSTM | clean | mixed_+0dB | clean_locked | 7/6/6 | [0.421, 1.000] | 0.920 | 0.925 +/- 0.032 |
| BiLSTM | clean | mixed_-6dB | clean_locked | 6/7/6 | [0.421, 1.000] | 0.929 | 0.937 +/- 0.050 |
| BiLSTM | noise_aware | clean | clean_locked | 6/7/6 | [0.421, 1.000] | 0.905 | 0.905 +/- 0.005 |
| BiLSTM | noise_aware | clean | blind_routed | 6/7/6 | [0.421, 1.000] | 0.907 | 0.908 +/- 0.006 |
| BiLSTM | noise_aware | mixed_+0dB | clean_locked | 6/7/7 | [0.421, 1.000] | 0.931 | 0.923 +/- 0.003 |
| BiLSTM | noise_aware | mixed_+0dB | blind_routed | 6/7/7 | [0.421, 1.000] | 0.923 | 0.913 +/- 0.004 |
| BiLSTM | noise_aware | mixed_-6dB | clean_locked | 5/7/7 | [0.290, 1.000] | 0.939 | 0.951 +/- 0.004 |
| BiLSTM | noise_aware | mixed_-6dB | blind_routed | 5/5/6 | [0.290, 0.996] | 0.880 | 0.920 +/- 0.007 |
| TCN | clean | clean | clean_locked | 6/6/6 | [0.421, 0.996] | 0.885 | 0.894 +/- 0.006 |
| TCN | clean | mixed_+0dB | clean_locked | 7/7/7 | [0.590, 1.000] | 0.968 | 0.957 +/- 0.023 |
| TCN | clean | mixed_-6dB | clean_locked | 7/7/7 | [0.590, 1.000] | 0.975 | 0.967 +/- 0.028 |
| TCN | noise_aware | clean | clean_locked | 7/6/6 | [0.421, 1.000] | 0.908 | 0.910 +/- 0.005 |
| TCN | noise_aware | clean | blind_routed | 7/6/6 | [0.421, 1.000] | 0.906 | 0.906 +/- 0.003 |
| TCN | noise_aware | mixed_+0dB | clean_locked | 7/6/6 | [0.421, 1.000] | 0.927 | 0.934 +/- 0.006 |
| TCN | noise_aware | mixed_+0dB | blind_routed | 7/6/6 | [0.421, 1.000] | 0.906 | 0.906 +/- 0.001 |
| TCN | noise_aware | mixed_-6dB | clean_locked | 7/7/7 | [0.590, 1.000] | 0.973 | 0.964 +/- 0.008 |
| TCN | noise_aware | mixed_-6dB | blind_routed | 7/7/7 | [0.590, 1.000] | 0.937 | 0.916 +/- 0.005 |
| Transformer-1D | clean | clean | clean_locked | 6/6/6 | [0.421, 0.996] | 0.896 | 0.909 +/- 0.011 |
| Transformer-1D | clean | mixed_+0dB | clean_locked | 7/5/6 | [0.290, 1.000] | 0.933 | 0.959 +/- 0.008 |
| Transformer-1D | clean | mixed_-6dB | clean_locked | 7/7/7 | [0.590, 1.000] | 0.986 | 0.981 +/- 0.009 |
| Transformer-1D | noise_aware | clean | clean_locked | 7/6/6 | [0.421, 1.000] | 0.905 | 0.904 +/- 0.014 |
| Transformer-1D | noise_aware | clean | blind_routed | 7/6/6 | [0.421, 1.000] | 0.904 | 0.904 +/- 0.014 |
| Transformer-1D | noise_aware | mixed_+0dB | clean_locked | 6/6/6 | [0.421, 0.996] | 0.904 | 0.920 +/- 0.009 |
| Transformer-1D | noise_aware | mixed_+0dB | blind_routed | 7/7/5 | [0.290, 1.000] | 0.907 | 0.908 +/- 0.019 |
| Transformer-1D | noise_aware | mixed_-6dB | clean_locked | 5/7/6 | [0.290, 1.000] | 0.919 | 0.939 +/- 0.003 |
| Transformer-1D | noise_aware | mixed_-6dB | blind_routed | 5/7/5 | [0.290, 1.000] | 0.900 | 0.930 +/- 0.011 |
| S4D | clean | clean | clean_locked | 6/6/6 | [0.421, 0.996] | 0.896 | 0.909 +/- 0.006 |
| S4D | clean | mixed_+0dB | clean_locked | 7/7/7 | [0.590, 1.000] | 0.908 | 0.877 +/- 0.049 |
| S4D | clean | mixed_-6dB | clean_locked | 7/7/7 | [0.590, 1.000] | 0.831 | 0.774 +/- 0.109 |
| S4D | noise_aware | clean | clean_locked | 6/6/7 | [0.421, 1.000] | 0.906 | 0.907 +/- 0.007 |
| S4D | noise_aware | clean | blind_routed | 6/6/7 | [0.421, 1.000] | 0.908 | 0.909 +/- 0.005 |
| S4D | noise_aware | mixed_+0dB | clean_locked | 6/6/7 | [0.421, 1.000] | 0.917 | 0.921 +/- 0.015 |
| S4D | noise_aware | mixed_+0dB | blind_routed | 6/6/7 | [0.421, 1.000] | 0.909 | 0.910 +/- 0.011 |
| S4D | noise_aware | mixed_-6dB | clean_locked | 7/7/7 | [0.590, 1.000] | 0.952 | 0.936 +/- 0.019 |
| S4D | noise_aware | mixed_-6dB | blind_routed | 7/7/7 | [0.590, 1.000] | 0.940 | 0.920 +/- 0.018 |
| BiMamba-2 | clean | clean | clean_locked | 6/7/6 | [0.421, 1.000] | 0.910 | 0.911 +/- 0.004 |
| BiMamba-2 | clean | mixed_+0dB | clean_locked | 7/7/7 | [0.590, 1.000] | 0.959 | 0.945 +/- 0.027 |
| BiMamba-2 | clean | mixed_-6dB | clean_locked | 7/7/7 | [0.590, 1.000] | 0.930 | 0.906 +/- 0.064 |
| BiMamba-2 | noise_aware | clean | clean_locked | 6/6/7 | [0.421, 1.000] | 0.904 | 0.904 +/- 0.006 |
| BiMamba-2 | noise_aware | clean | blind_routed | 6/6/6 | [0.421, 0.996] | 0.891 | 0.903 +/- 0.007 |
| BiMamba-2 | noise_aware | mixed_+0dB | clean_locked | 6/6/6 | [0.421, 0.996] | 0.917 | 0.937 +/- 0.018 |
| BiMamba-2 | noise_aware | mixed_+0dB | blind_routed | 6/6/6 | [0.421, 0.996] | 0.903 | 0.918 +/- 0.006 |
| BiMamba-2 | noise_aware | mixed_-6dB | clean_locked | 7/6/7 | [0.421, 1.000] | 0.956 | 0.957 +/- 0.024 |
| BiMamba-2 | noise_aware | mixed_-6dB | blind_routed | 6/6/6 | [0.421, 0.996] | 0.911 | 0.929 +/- 0.004 |

# Phase 7B S4D CPU operator profile (batch 1, L = 1000, fp32; torch.profiler)

10 profiled forward passes after 3 warm-up passes; 8 torch threads; weights final_s4d_noise_aware_bce_s42. Summed self CPU time 423.6 ms per forward (profiler overhead included, so not identical to the Phase 7A latency).

| Operator | Calls / forward | Self CPU ms / forward | Share of self CPU |
|---|---|---|---|
| `aten::exp` | 48 | 370.79 | 87.5% |
| `aten::mul` | 66 | 14.13 | 3.3% |
| `aten::bmm` | 12 | 12.00 | 2.8% |
| `aten::mkldnn_convolution` | 7 | 6.34 | 1.5% |
| `aten::_fft_r2c` | 12 | 2.09 | 0.5% |
| `aten::copy_` | 98 | 2.02 | 0.5% |
| `aten::einsum` | 12 | 1.15 | 0.3% |
| `aten::glu` | 6 | 0.98 | 0.2% |
| `aten::_fft_c2r` | 6 | 0.93 | 0.2% |
| `aten::div` | 12 | 0.88 | 0.2% |
| `aten::gelu` | 8 | 0.87 | 0.2% |
| `aten::_to_copy` | 85 | 0.78 | 0.2% |

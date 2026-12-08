# Phase 7A deployment profile (6 architectures)

Input [B, 12, 1000] (10 s, 100 Hz); GPU NVIDIA GeForce RTX 4050 Laptop GPU (bf16 autocast, CUDA events, 20 warm-up iterations excluded); CPU AMD Ryzen 7 7735HS with Radeon Graphics (fp32, 8 torch threads). Latency per ECG: median [IQR]. Peak VRAM = max allocated during inference (weights included). Training cost from the noise-aware deterministic finals (median epoch, peak training VRAM).

| Model | Params | Checkpoint (MB) | GPU b1 ms/ECG | GPU b1 VRAM (MB) | GPU b64 ms/ECG | GPU b64 VRAM (MB) | CPU b1 ms/ECG | Train s/epoch | Train VRAM (GB) |
|---|---|---|---|---|---|---|---|---|---|
| ResNet18-1D | 2,466,005 | 9.46 | 5.383 [5.054–5.964] | 24.4 | 0.0798 [0.0750–0.0866] | 36.5 | 4.03 [3.89–4.55] | 10.8 | 0.121 |
| TCN | 1,390,853 | 5.32 | 4.447 [4.059–5.249] | 16.2 | 0.2976 [0.2899–0.3196] | 76.3 | 10.41 [9.47–11.23] | 22.5 | 0.356 |
| 1D-Transformer | 2,142,565 | 8.19 | 6.322 [5.901–7.329] | 22.6 | 0.2077 [0.2019–0.2255] | 67.8 | 5.96 [5.61–6.28] | 14.1 | 0.367 |
| Bi-LSTM | 1,512,197 | 5.78 | 10.212 [9.891–10.800] | 38.8 | 0.2624 [0.2537–0.2829] | 250.4 | 9.91 [9.52–10.62] | 27.1 | 0.901 |
| S4D | 1,575,173 | 6.41 | 14.527 [12.774–17.286] | 51.3 | 0.8398 [0.8237–0.8612] | 173.2 | 243.50 [242.15–245.23] | 47.0 | 1.215 |
| BiMamba-2 | 1,621,045 | 6.21 | 31.369 [27.740–35.992] | 22.8 | 2.7387 [2.7058–2.7746] | 303.5 | 28.56 [27.56–29.99] | 153.3 | 3.131 |

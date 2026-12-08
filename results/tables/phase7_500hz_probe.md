# Phase 7A 500 Hz feasibility probe (synthetic, GPU compute only)

GPU NVIDIA GeForce RTX 4050 Laptop GPU, bf16 autocast, forward + backward + AdamW on random [B, 12, L]. Projected epoch = protocol steps/epoch (scaled to the batch) x median step time; excludes CPU-side noise synthesis/filtering at 5x length. Dedicated VRAM 6.00 GB; 'spills' = peak above it (Windows pages to shared RAM). PTB-XL records500/ on disk: False.

| Model | L | Batch | Step (s) | Peak VRAM (GB) | Steps/epoch | Projected epoch, GPU only (min) |
|---|---|---|---|---|---|---|
| resnet1d18 | 1000 | 64 | 0.028 | 0.12 | 266 | 0.1 |
| resnet1d18 | 5000 | 64 | 0.055 | 0.35 | 266 | 0.2 |
| bimamba2 | 1000 | 64 | 0.525 | 3.14 | 266 | 2.3 |
| bimamba2 | 5000 | 64 | OOM | | | |
| bimamba2 | 5000 | 32 | 4.331 | 7.60 | 532 | 38.4 (spills to shared RAM) |
| bimamba2 | 5000 | 16 | 0.712 | 3.83 | 1064 | 12.6 |

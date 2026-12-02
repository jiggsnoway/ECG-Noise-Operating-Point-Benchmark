"""Minimal reproduction of the Windows exit crash (0xC0000409) with cuDNN LSTM.

Usage: python -m experiments.probe_lstm_exit --mode {bf16_train,fp32_train,bf16_eval,fp32_eval,nocudnn_bf16_train}
The process exit code is the result: 0 = clean, -1073740791 (0xC0000409) = crash at shutdown.
"""
from __future__ import annotations

import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cleanup", action="store_true", help="free model + cuDNN state before exit")
    ap.add_argument("--benchmark", action="store_true", help="torch.backends.cudnn.benchmark = True")
    ap.add_argument("--dropout", type=float, default=0.0, help="inter-layer LSTM dropout (cuDNN dropout state)")
    ap.add_argument("--var-batch", action="store_true", help="also run eval batches of 256 and 98")
    a = ap.parse_args()
    if a.mode.startswith("nocudnn"):
        torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = a.benchmark
    lstm = torch.nn.LSTM(128, 192, num_layers=2, batch_first=True, bidirectional=True, dropout=a.dropout).cuda()
    opt = torch.optim.AdamW(lstm.parameters(), 1e-3)
    bf16 = "bf16" in a.mode
    train = "train" in a.mode
    for _ in range(a.steps):
        x = torch.randn(64, 250, 128, device="cuda")
        with torch.set_grad_enabled(train), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            y, _ = lstm(x)
        if train:
            y.float().mean().backward()
            opt.step(); opt.zero_grad()
    if a.var_batch:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            for b in (256, 256, 98):
                y, _ = lstm(torch.randn(b, 250, 128, device="cuda"))
    torch.cuda.synchronize()
    if a.cleanup:
        del lstm, opt, y
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    print(f"{a.mode}: main finished", flush=True)


if __name__ == "__main__":
    main()

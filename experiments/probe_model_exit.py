"""Exit-crash probe with a registry model on random data (no DataLoader).

Usage: python -m experiments.probe_model_exit --model bilstm [--no-eval] [--no-train] [--fp32]
       [--eval-batches 256,256,98] [--benchmark] [--pin]
Exit code 0 = clean shutdown; -1073740791 (0xC0000409) = crash at interpreter shutdown.
"""
from __future__ import annotations

import argparse

import torch

from src.models.registry import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bilstm")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--eval-batches", default="256,256,256,256,256,256,256,256,98")
    ap.add_argument("--fix", action="store_true", help="apply candidate fix before exit")
    ap.add_argument("--kw", default="{}", help="JSON model kwargs, e.g. '{\"dropout\": 0.0}'")
    a = ap.parse_args()
    import json
    torch.backends.cudnn.benchmark = a.benchmark
    m = build_model(a.model, **json.loads(a.kw)).cuda()
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=not a.fp32)
    if not a.no_train:
        m.train()
        for _ in range(a.steps):
            x = torch.randn(64, 12, 1000)
            x = (x.pin_memory() if a.pin else x).cuda(non_blocking=True)
            with torch.amp.autocast(**amp):
                out = m(x)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out.float(), torch.rand(64, 5).cuda())
            opt.zero_grad(); loss.backward(); opt.step()
    if not a.no_eval:
        m.eval()
        with torch.no_grad(), torch.amp.autocast(**amp):
            for b in [int(v) for v in a.eval_batches.split(",")]:
                m(torch.randn(b, 12, 1000, device="cuda"))
    torch.cuda.synchronize()
    print("main finished", flush=True)


if __name__ == "__main__":
    main()

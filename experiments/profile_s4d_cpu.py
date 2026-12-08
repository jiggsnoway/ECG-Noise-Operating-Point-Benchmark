"""Phase 7B.2(C) S4D CPU operator check (D-62): one torch.profiler pass, batch 1, L = 1000, fp32, no data.

Same model as the Phase 7A deployment profile (final_s4d_noise_aware_bce_s42 config + best.pt, read-only),
same torch default intra-op threads. Reports the top operators by self CPU time over N profiled forward passes
(after warm-up). Output: results/tables/phase7_s4d_cpu_profile.{csv,md}
Usage: python -m experiments.profile_s4d_cpu
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.profile_deployment import L, LEADS, load_trained  # noqa: E402

TABLES = ROOT / "results" / "tables"


def main(argv=None, iters: int = 10, warmup: int = 3, top: int = 12) -> int:
    import torch
    from torch.profiler import ProfilerActivity, profile
    net, _ = load_trained("s4d", "cpu")
    x = torch.randn(1, LEADS, L)
    with torch.no_grad():
        for _ in range(warmup):
            net(x)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for _ in range(iters):
                net(x)
    rows = []
    for e in prof.key_averages():
        rows.append({"op": e.key, "calls_per_forward": e.count / iters,
                     "self_cpu_ms_per_forward": e.self_cpu_time_total / 1000 / iters,
                     "cpu_total_ms_per_forward": e.cpu_time_total / 1000 / iters})
    df = pd.DataFrame(rows).sort_values("self_cpu_ms_per_forward", ascending=False).reset_index(drop=True)
    total = df["self_cpu_ms_per_forward"].sum()
    df["self_cpu_share"] = df["self_cpu_ms_per_forward"] / total
    df.head(top).to_csv(TABLES / "phase7_s4d_cpu_profile.csv", index=False)
    lines = ["# Phase 7B S4D CPU operator profile (batch 1, L = 1000, fp32; torch.profiler)", "",
             f"{iters} profiled forward passes after {warmup} warm-up passes; {torch.get_num_threads()} torch threads; "
             f"weights final_s4d_noise_aware_bce_s42. Summed self CPU time {total:.1f} ms per forward (profiler "
             f"overhead included, so not identical to the Phase 7A latency).", "",
             "| Operator | Calls / forward | Self CPU ms / forward | Share of self CPU |", "|---|---|---|---|"]
    for r in df.head(top).itertuples():
        lines.append(f"| `{r.op}` | {r.calls_per_forward:.0f} | {r.self_cpu_ms_per_forward:.2f} | "
                     f"{100 * r.self_cpu_share:.1f}% |")
    (TABLES / "phase7_s4d_cpu_profile.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Print a compact summary of a run directory (thresholds + bootstrap stability + key metrics).

Usage: python -m experiments.inspect_run results/runs/<exp_id> [more run dirs]
"""
from __future__ import annotations

import sys
from pathlib import Path

from src.utils.run_io import check_run_complete, read_json

CONDS = ["clean", "mixed_snr", "mixed_+0dB", "mixed_-6dB", "clean_bp", "mixed_-6dB_bp"]


def main(paths):
    for p in map(Path, paths):
        print(f"RUN {p.name}")
        print("  files:", check_run_complete(p))
        t = read_json(p / "thresholds_fold9.json")
        for pol in ("clean_fold9", "mixed_snr_fold9"):
            b = t[pol]["bootstrap"]
            for c in b:
                x = b[c]
                print(f"  {pol:16s} {c:4s} n_pos={x['n_positive']:4d} thr={x['point']:.4f} "
                      f"boot_median={x['boot_median']:.4f} CI95=[{x['ci_lo']:.4f}, {x['ci_hi']:.4f}] "
                      f"width={x['ci_width']:.4f} sd={x['boot_sd']:.4f}")
        m = read_json(p / "val_metrics.json")
        for cond in CONDS:
            if cond not in m["conditions"]:
                continue
            e, e2 = m["conditions"][cond]["clean_fold9"], m["conditions"][cond]["mixed_snr_fold9"]
            print(f"  {cond:14s} AUROC={e['auroc']['macro']:.4f} AUPRC={e['auprc']['macro']:.4f} "
                  f"FAR95[clean-thr]={e['far95']['macro']:.3f} (sens {e['sens_at_thr']['macro']:.3f}) "
                  f"FAR95[mixed-thr]={e2['far95']['macro']:.3f} (sens {e2['sens_at_thr']['macro']:.3f}) "
                  f"ECE={e['ece']['macro']:.3f} slope={e['cal_slope']['macro']:.2f} CITL={e['cal_intercept']['macro']:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])

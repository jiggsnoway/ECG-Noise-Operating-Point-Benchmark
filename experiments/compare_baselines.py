"""Combined Fold-9 comparison of baselines (any number of architectures), built from the per-model aggregate tables.

Reads results/tables/<tag>_val_<short>.csv (written by experiments.aggregate_val) for each
(model, tag) pair; no metric is recomputed or hand-typed here.

Outputs (for --out NAME):
  results/tables/NAME.csv  long format: model, regime, view, policy, metric, class, mean, std, n, s42, s123, s456
  results/tables/NAME.md   compact headline table + per-class sensitivity table

Bandpass reporting rule (D-46): every bandpass FAR row is accompanied by per-class sensitivity at the same
band-passed views, for both the clean_fold9 and the clean_fold9_bp thresholds.

Usage:
  python -m experiments.compare_baselines --out phase3a_val_cnn_baselines \
      --pair resnet1d18:phase3a1:resnet18 --pair tcn:phase3a2:tcn
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
SENS_VIEWS = ("clean", "mixed_+0dB", "mixed_-6dB")
BP_VIEWS = ("mixed_+0dB_bp", "mixed_-6dB_bp")
# (section title, views, threshold policy) - per-class sensitivity blocks of the .md output
SENS_BLOCKS = [
    ("Per-class sensitivity at locked clean_fold9 thresholds", SENS_VIEWS, "clean_fold9"),
    ("Per-class sensitivity, band-passed inputs, clean_fold9_bp thresholds (D-46)", BP_VIEWS, "clean_fold9_bp"),
    ("Per-class sensitivity, band-passed inputs, clean_fold9 thresholds (D-46)", BP_VIEWS, "clean_fold9"),
]

# (label, view, policy, metric) - macro class
HEADLINE = [
    ("Clean AUROC", "clean", "clean_fold9", "auroc"),
    ("0 dB AUROC", "mixed_+0dB", "clean_fold9", "auroc"),
    ("-6 dB AUROC", "mixed_-6dB", "clean_fold9", "auroc"),
    ("Clean FAR@95", "clean", "clean_fold9", "far95"),
    ("0 dB FAR@95", "mixed_+0dB", "clean_fold9", "far95"),
    ("-6 dB FAR@95", "mixed_-6dB", "clean_fold9", "far95"),
    ("BP 0 dB FAR@95 (clean_fold9 thr)", "mixed_+0dB_bp", "clean_fold9", "far95"),
    ("BP -6 dB FAR@95 (clean_fold9 thr)", "mixed_-6dB_bp", "clean_fold9", "far95"),
    ("BP 0 dB FAR@95 (clean_fold9_bp thr)", "mixed_+0dB_bp", "clean_fold9_bp", "far95"),
    ("BP -6 dB FAR@95 (clean_fold9_bp thr)", "mixed_-6dB_bp", "clean_fold9_bp", "far95"),
    ("Clean cal. slope", "clean", "clean_fold9", "cal_slope"),
    ("Clean ECE", "clean", "clean_fold9", "ece"),
    ("-6 dB ECE", "mixed_-6dB", "clean_fold9", "ece"),
    ("Native-noisy AUROC", "clean@native_noisy", "clean_fold9", "auroc"),
    ("Native-noisy FAR@95", "clean@native_noisy", "clean_fold9", "far95"),
]


def load(model: str, tag: str, short: str, tables: Path = TABLES) -> pd.DataFrame:
    d = pd.read_csv(Path(tables) / f"{tag}_val_{short}.csv")
    d["model"] = model
    return d


def select(d: pd.DataFrame) -> pd.DataFrame:
    keys = {(v, p, m) for _, v, p, m in HEADLINE}
    head = d[d.apply(lambda r: (r.view, r.policy, r.metric) in keys, axis=1) & (d["class"] == "macro")]
    wanted = {(v, p) for _, views, p in SENS_BLOCKS for v in views}
    sens = d[(d.metric == "sens_at_thr") & d["class"].isin(CLASSES)
             & d.apply(lambda r: (r.view, r.policy) in wanted, axis=1)]
    return pd.concat([head, sens], ignore_index=True)


def fmt(d, model, regime, view, policy, metric, cls="macro"):
    r = d[(d.model == model) & (d.regime == regime) & (d.view == view) & (d.policy == policy)
          & (d.metric == metric) & (d["class"] == cls)]
    if r.empty:
        return "n/a"
    return f"{r['mean'].iloc[0]:.4f} ± {r['std'].iloc[0]:.4f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pair", action="append", required=True, help="model:tag:short")
    ap.add_argument("--tables-dir", default=str(TABLES), help="where to read inputs and write outputs")
    a = ap.parse_args(argv)
    tables = Path(a.tables_dir)
    pairs = [p.split(":") for p in a.pair]
    full = pd.concat([load(*p, tables=tables) for p in pairs], ignore_index=True)
    sel = select(full)
    cols = ["model", "regime", "view", "policy", "metric", "class", "mean", "std", "n", "s42", "s123", "s456"]
    sel = sel[cols].sort_values(["metric", "view", "policy", "class", "regime", "model"])
    sel.to_csv(tables / f"{a.out}.csv", index=False, float_format="%.6f")

    models = [p[0] for p in pairs]
    combos = [(m, r) for r in ("clean", "noise_aware") for m in models]
    lines = [f"# {a.out}: Fold-9 comparison (mean ± std over seeds 42/123/456)", "",
             "Source: " + ", ".join(f"`results/tables/{t}_val_{s}.csv`" for _, t, s in pairs)
             + ". Macro FAR over MI/STTC/CD/HYP; thresholds locked at 95 % sensitivity on Fold 9.", "",
             "| Metric | " + " | ".join(f"{m} / {r}" for m, r in combos) + " |",
             "|---|" + "---|" * len(combos)]
    for lab, v, p, met in HEADLINE:
        lines.append(f"| {lab} | " + " | ".join(fmt(full, m, r, v, p, met) for m, r in combos) + " |")
    for title, views, policy in SENS_BLOCKS:
        lines += ["", f"## {title}", "",
                  "| Model / regime | View | " + " | ".join(CLASSES) + " |", "|---|---|" + "---|" * len(CLASSES)]
        for m, r in combos:
            for v in views:
                lines.append(f"| {m} / {r} | {v} | "
                             + " | ".join(fmt(full, m, r, v, policy, "sens_at_thr", c) for c in CLASSES) + " |")
    (tables / f"{a.out}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(tables / f"{a.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

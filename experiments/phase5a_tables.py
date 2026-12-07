"""Phase 5A Fold-9 tables (D-58). Validation observations only; Fold 10 stays sealed. Read-only over results/runs/.

  results/tables/phase5a_val_threshold_policy.{csv,md}
      clean_fold9 vs mixed_snr_fold9 thresholds, the 6 existing noise-aware BCE models (final_*), at clean / 0 dB /
      -6 dB: macro FAR@95 + per-class sensitivity (and per-class FAR in the csv). No retraining.
  results/tables/phase5a_val_fa_loss.{csv,md}
      noise-aware BCE (final_*) vs fa_asymmetric (ablation_*_noise_aware_fa_*), ResNet18-1D and TCN: AUROC, FAR@95,
      per-class sensitivity, calibration slope / ECE, native-noisy AUROC / FAR; mean ± sd and paired per-seed delta.
  results/tables/phase5a_val_bandpass_train.{csv,md}
      clean BCE pipelines (a) unfiltered train / unfiltered eval, (b) unfiltered train / band-pass eval,
      (c) bandpass_train=True / band-pass eval (ablation_*_clean_bp_*); per-class sensitivity on every row; band-passed
      rows under clean_fold9_bp (headline) and clean_fold9 (D-46 diagnostic).

Usage: python -m experiments.phase5a_tables [--runs-root DIR] [--only threshold_policy fa_loss bandpass_train]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.aggregate_val import CLASSES, TABLES, collect

MODELS6 = ("resnet1d18", "tcn", "transformer1d", "bilstm", "s4d", "bimamba2")
ABL_MODELS = ("resnet1d18", "tcn")
LABEL = {"resnet1d18": "ResNet18-1D", "tcn": "TCN", "transformer1d": "1D-Transformer", "bilstm": "Bi-LSTM",
         "s4d": "S4D", "bimamba2": "BiMamba-2"}
VIEWS = (("clean", "clean"), ("mixed_+0dB", "0 dB"), ("mixed_-6dB", "−6 dB"))
SEEDS = (42, 123, 456)


def _long(model, loss, prefix, regime, runs_root):
    long, train = collect(model, loss, runs_root, prefix=prefix)
    if long.empty:
        raise SystemExit(f"no verified {prefix}_{model}_*_{loss} runs")
    long = long[long.regime == regime]
    got = sorted(long.seed.unique())
    if got != list(SEEDS):
        raise SystemExit(f"{prefix}_{model} {regime} {loss}: seeds {got}, expected {list(SEEDS)}")
    return long, train[train.regime == regime]


def _vals(long, view, policy, metric, cls="macro") -> pd.Series:
    """Per-seed values indexed by seed."""
    q = long[(long.view == view) & (long.policy == policy) & (long.metric == metric) & (long["class"] == cls)]
    return q.set_index("seed")["value"].reindex(list(SEEDS)).astype(float)


def _row(base: dict, s: pd.Series) -> dict:
    return {**base, "mean": s.mean(), "std": s.std(ddof=1), "n": int(s.notna().sum()),
            **{f"s{k}": v for k, v in s.items()}}


def _fmt(s: pd.Series, d=3) -> str:
    return "n/a" if s.isna().all() else f"{s.mean():.{d}f} ± {s.std(ddof=1):.{d}f}"


def _fmt_delta(s: pd.Series, d=3) -> str:
    return "n/a" if s.isna().all() else f"{s.mean():+.{d}f} ± {s.std(ddof=1):.{d}f}"


# ============================================================ (1) threshold policy
def threshold_policy(runs_root):
    rows, md = [], ["| Model | Condition | Threshold policy | Macro FAR@95 | NORM | MI | STTC | CD | HYP | macro sens |",
                    "|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS6:
        long, _ = _long(m, "bce", "final", "noise_aware", runs_root)
        for view, vl in VIEWS:
            for pol in ("clean_fold9", "mixed_snr_fold9"):
                for met in ("far95", "sens_at_thr"):
                    for c in CLASSES + ("macro",):
                        rows.append(_row({"model": m, "regime": "noise_aware", "view": view, "policy": pol,
                                          "metric": met, "class": c}, _vals(long, view, pol, met, c)))
                sens = [_fmt(_vals(long, view, pol, "sens_at_thr", c)) for c in CLASSES + ("macro",)]
                md.append(f"| {LABEL[m]} | {vl} | `{pol}` | {_fmt(_vals(long, view, pol, 'far95'))} | "
                          + " | ".join(sens) + " |")
            d = _vals(long, view, "mixed_snr_fold9", "far95") - _vals(long, view, "clean_fold9", "far95")
            rows.append(_row({"model": m, "regime": "noise_aware", "view": view, "policy": "mixed_minus_clean",
                              "metric": "far95_delta", "class": "macro"}, d))
            md.append(f"| {LABEL[m]} | {vl} | Δ (mixed − clean), paired | {_fmt_delta(d)} | | | | | | |")
    return pd.DataFrame(rows), md


# ============================================================ (2) BCE vs fa_asymmetric
FA_METRICS = (
    [(f"{vl} AUROC", view, "clean_fold9", "auroc", "macro") for view, vl in VIEWS]
    + [(f"{vl} FAR@95", view, "clean_fold9", "far95", "macro") for view, vl in VIEWS]
    + [(f"{vl} sens {c}", view, "clean_fold9", "sens_at_thr", c) for view, vl in VIEWS for c in CLASSES]
    + [(f"{vl} macro sens", view, "clean_fold9", "sens_at_thr", "macro") for view, vl in VIEWS[1:]]
    + [("−6 dB FAR@95 (mixed_snr_fold9 thr)", "mixed_-6dB", "mixed_snr_fold9", "far95", "macro")]
    + [("Clean cal. slope", "clean", "clean_fold9", "cal_slope", "macro"), ("Clean ECE", "clean", "clean_fold9", "ece", "macro"),
       ("−6 dB cal. slope", "mixed_-6dB", "clean_fold9", "cal_slope", "macro"),
       ("−6 dB ECE", "mixed_-6dB", "clean_fold9", "ece", "macro"),
       ("Native-noisy AUROC", "clean@native_noisy", "clean_fold9", "auroc", "macro"),
       ("Native-noisy FAR@95", "clean@native_noisy", "clean_fold9", "far95", "macro")])


def fa_loss(runs_root):
    rows, md, train_rows = [], [], []
    hdr = "| Metric (noise-aware, Fold 9, clean_fold9 thr unless noted) | " + " | ".join(
        f"{LABEL[m]} BCE | {LABEL[m]} FA | {LABEL[m]} Δ (paired)" for m in ABL_MODELS) + " |"
    md += [hdr, "|---|" + "---|" * (3 * len(ABL_MODELS))]
    data = {}
    for m in ABL_MODELS:
        bce, tb = _long(m, "bce", "final", "noise_aware", runs_root)
        fa, tf = _long(m, "fa", "ablation", "noise_aware", runs_root)
        data[m] = (bce, fa)
        train_rows += [tb.assign(model=m, loss="bce"), tf.assign(model=m, loss="fa_asymmetric")]
    for label, view, pol, met, c in FA_METRICS:
        cells = []
        for m in ABL_MODELS:
            b, f = (_vals(x, view, pol, met, c) for x in data[m])
            for loss, s in (("bce", b), ("fa_asymmetric", f), ("delta_fa_minus_bce", f - b)):
                rows.append(_row({"model": m, "regime": "noise_aware", "loss": loss, "row": label, "view": view,
                                  "policy": pol, "metric": met, "class": c}, s))
            cells += [_fmt(b), _fmt(f), _fmt_delta(f - b)]
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    return pd.DataFrame(rows), md, pd.concat(train_rows, ignore_index=True)


# ============================================================ (3) bandpass_train pipelines
PIPELINES = (  # key, label, source (prefix, loss), view suffix, policy
    ("a", "(a) unfiltered train / unfiltered eval", ("final", "bce"), "", "clean_fold9"),
    ("b", "(b) unfiltered train / band-pass eval", ("final", "bce"), "_bp", "clean_fold9_bp"),
    ("c", "(c) bandpass_train / band-pass eval", ("ablation", "bp"), "_bp", "clean_fold9_bp"),
    ("b*", "(b) D-46 diagnostic: clean_fold9 thr", ("final", "bce"), "_bp", "clean_fold9"),
    ("c*", "(c) D-46 diagnostic: clean_fold9 thr (locked on unfiltered input)", ("ablation", "bp"), "_bp", "clean_fold9"),
)


def bandpass_train(runs_root):
    rows, train_rows = [], []
    md = ["| Model | Pipeline | Condition | AUROC | Macro FAR@95 | NORM | MI | STTC | CD | HYP | macro sens | cal. slope | ECE |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in ABL_MODELS:
        src = {("final", "bce"): _long(m, "bce", "final", "clean", runs_root),
               ("ablation", "bp"): _long(m, "bp", "ablation", "clean", runs_root)}
        train_rows += [src[("final", "bce")][1].assign(model=m, pipeline="bce"),
                       src[("ablation", "bp")][1].assign(model=m, pipeline="bandpass_train")]
        for key, plabel, s, suf, pol in PIPELINES:
            long = src[s][0]
            for view, vl in VIEWS:
                v = view + suf
                for met in ("auroc", "far95", "sens_at_thr", "cal_slope", "ece"):
                    for c in (CLASSES + ("macro",)) if met in ("far95", "sens_at_thr", "auroc") else ("macro",):
                        rows.append(_row({"model": m, "regime": "clean", "pipeline": key, "pipeline_label": plabel,
                                          "view": v, "policy": pol, "metric": met, "class": c},
                                         _vals(long, v, pol, met, c)))
                sens = [_fmt(_vals(long, v, pol, "sens_at_thr", c)) for c in CLASSES + ("macro",)]
                md.append(f"| {LABEL[m]} | {plabel} | {vl} | {_fmt(_vals(long, v, pol, 'auroc'))} | "
                          f"{_fmt(_vals(long, v, pol, 'far95'))} | " + " | ".join(sens)
                          + f" | {_fmt(_vals(long, v, pol, 'cal_slope'), 2)} | {_fmt(_vals(long, v, pol, 'ece'))} |")
        # paired (c) - (b): matched filter training vs inference-only filtering, headline thresholds
        for view, vl in VIEWS:
            v = view + "_bp"
            for met, c in (("auroc", "macro"), ("far95", "macro")) + tuple(("sens_at_thr", c) for c in CLASSES):
                d = (_vals(src[("ablation", "bp")][0], v, "clean_fold9_bp", met, c)
                     - _vals(src[("final", "bce")][0], v, "clean_fold9_bp", met, c))
                rows.append(_row({"model": m, "regime": "clean", "pipeline": "c_minus_b",
                                  "pipeline_label": "(c) − (b), paired", "view": v, "policy": "clean_fold9_bp",
                                  "metric": met, "class": c}, d))
            dd = {c: (_vals(src[("ablation", "bp")][0], v, "clean_fold9_bp", "sens_at_thr", c)
                      - _vals(src[("final", "bce")][0], v, "clean_fold9_bp", "sens_at_thr", c)) for c in CLASSES}
            da = (_vals(src[("ablation", "bp")][0], v, "clean_fold9_bp", "auroc")
                  - _vals(src[("final", "bce")][0], v, "clean_fold9_bp", "auroc"))
            df = (_vals(src[("ablation", "bp")][0], v, "clean_fold9_bp", "far95")
                  - _vals(src[("final", "bce")][0], v, "clean_fold9_bp", "far95"))
            md.append(f"| {LABEL[m]} | (c) − (b), paired | {vl} | {_fmt_delta(da)} | {_fmt_delta(df)} | "
                      + " | ".join(_fmt_delta(dd[c]) for c in CLASSES) + " | | | |")
    return pd.DataFrame(rows), md, pd.concat(train_rows, ignore_index=True)


def _write(name, df, md, notes):
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.6f")
    (TABLES / f"{name}.md").write_text("\n".join(notes + [""] + md) + "\n", encoding="utf-8")
    print(f"wrote results/tables/{name}.{{csv,md}}")
    print("\n".join(md) + "\n")


NOTE = "Fold-9 validation observations (not test results); mean ± sd over seeds 42/123/456; FAR@95 = macro over MI/STTC/CD/HYP."


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root")
    ap.add_argument("--only", nargs="+", choices=["threshold_policy", "fa_loss", "bandpass_train"],
                    default=["threshold_policy", "fa_loss", "bandpass_train"])
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rr = Path(a.runs_root) if a.runs_root else None
    if "threshold_policy" in a.only:
        df, md = threshold_policy(rr)
        _write("phase5a_val_threshold_policy", df, md, [
            "# Phase 5A (i): clean_fold9 vs mixed_snr_fold9 thresholds, noise-aware BCE models (read-only)", "", NOTE,
            "Sensitivity columns = per-class sensitivity at the locked thresholds of that policy (D-40)."])
    if "fa_loss" in a.only:
        df, md, tr = fa_loss(rr)
        _write("phase5a_val_fa_loss", df, md, [
            "# Phase 5A-1: BCE vs fa_asymmetric (γ₊ 0, γ₋ 2, m 0.05), noise-aware regime", "", NOTE,
            "Δ = FA − BCE, paired by seed (mean ± sd of the 3 per-seed differences)."])
        tr.to_csv(TABLES / "phase5a_train_fa_loss.csv", index=False, float_format="%.6g")
    if "bandpass_train" in a.only:
        df, md, tr = bandpass_train(rr)
        _write("phase5a_val_bandpass_train", df, md, [
            "# Phase 5A-2: matched bandpass_train=True vs inference-only band-pass, clean BCE regime", "", NOTE,
            "Band-pass = 0.5–40 Hz order-4 zero-phase Butterworth. Headline band-passed rows use clean_fold9_bp; the "
            "D-46 diagnostic rows repeat them under clean_fold9. Sensitivity columns are per-class sensitivity at the "
            "row's thresholds."])
        tr.to_csv(TABLES / "phase5a_train_bandpass_train.csv", index=False, float_format="%.6g")
    return 0


if __name__ == "__main__":
    sys.exit(main())

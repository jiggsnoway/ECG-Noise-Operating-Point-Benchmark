"""Phase 7B.3 (D-62): docs/MANUSCRIPT_NUMBERS.md, the script-generated headline-number sheet for drafting.

Every number is read from a committed table (results/tables/*.csv, *_meta.json) or, for cohort sizes, from one
stored test_metrics.json (read-only, D-62 item 3). Each section names its source. Verdict sentences are emitted
only after the script has asserted the condition they describe, so a changed table cannot leave a stale verdict.
tests/test_phase7_artifacts.py regenerates this file and requires it to match the committed copy.
Usage: python -m experiments.make_manuscript_numbers
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TABLES = ROOT / "results" / "tables"
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "docs" / "MANUSCRIPT_NUMBERS.md"
AUDIT = ROOT / "logs" / "test_unlock_audit.log"
MODELS = ("resnet1d18", "tcn", "transformer1d", "bilstm", "s4d", "bimamba2")
NAME = {"resnet1d18": "ResNet18-1D", "tcn": "TCN", "transformer1d": "1D-Transformer", "bilstm": "Bi-LSTM",
        "s4d": "S4D", "bimamba2": "BiMamba-2"}
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")


def T(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)


def one(df, **kw) -> pd.Series:
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    r = df[m]
    if len(r) != 1:
        raise KeyError(f"{kw}: {len(r)} rows")
    return r.iloc[0]


def f3(x, nd=3, sign=False) -> str:
    x = float(x)
    if not np.isfinite(x):
        raise ValueError("non-finite")
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−")


def ms(m, s, nd=3) -> str:
    return f"{f3(m, nd)} ± {f3(s, nd)}"


def pv(p) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def arm_label(a: str) -> str:
    for m in MODELS:
        if f"_{m}_" in a:
            reg = "NA" if "_noise_aware_" in a else "clean"
            tag = " FA" if a.endswith("_fa") else (" BP-train" if a.endswith("_bp") else "")
            return f"{NAME[m]} {reg}{tag}"
    raise ValueError(a)


def section_provenance() -> list[str]:
    sha = hashlib.sha256(AUDIT.read_bytes()).hexdigest()
    lines = AUDIT.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1 and "94a5d69ff510301d556d8a60160527dd5ead502d" in lines[0]
    return ["## 0. Provenance and Fold-10 seal", "",
            f"- Fold 10 was unlocked exactly once (Phase 6B, D-60): `logs/test_unlock_audit.log` holds "
            f"{len(lines)} entry, unlock commit `94a5d69`, SHA-256 `{sha}`.",
            "- Analysis plan internally pre-specified prior to test unlock (local Git history, no external registry): "
            "`src/evaluation/phase6_plan.py` (frozen at `eec3e74`); decision log "
            "D-60 (statistics), D-61 (Phase 7A), D-62 (Phase 7B), D-63 (terminology, pre-specification framing).",
            "- Terminology (D-63): in this sheet `FAR@95` at frozen thresholds is the manuscript's clean-locked FAR "
            "(FAR_tau95; mixed-SNR-locked / SNR-matched where stated); `oracle` rows are the manuscript's oracle "
            "iso-sensitivity FAR@95%.",
            "- Everything labelled *exploratory* below is outside the 17 confirmatory tests.", ""]


def section_cohort() -> list[str]:
    meta = json.loads((TABLES / "phase6_test_meta.json").read_text(encoding="utf-8"))
    c = meta["checks"]
    with open(RUNS / "final_resnet1d18_noise_aware_bce_s42" / "test_metrics.json", "r", encoding="utf-8") as fh:
        tm = json.load(fh)
    assert tm["n_records"] == c["n_fold10_records"] and tm["n_patients"] == c["n_fold10_patients"]
    return ["## 1. Cohort and statistics (source: `results/tables/phase6_test_meta.json`; native-noisy count from "
            "`results/runs/final_resnet1d18_noise_aware_bce_s42/test_metrics.json`)", "",
            f"- Fold 9 (validation, threshold locking): {c['n_fold9_records']} records, {c['n_fold9_patients']} patients.",
            f"- Fold 10 (test): {c['n_fold10_records']} records, {c['n_fold10_patients']} patients; PTB-XL "
            f"native-noisy subset {tm['subset_sizes']['native_noisy']} records.",
            f"- Patient overlap Fold 9/Fold 10/Folds 1–8: {c['fold9_fold10_overlap']} / "
            f"{c['fold10_folds1to8_overlap']} / {c['fold9_folds1to8_overlap']}.",
            f"- Paired patient bootstrap B = {meta['n_boot']} (Fold-9 seed {meta['seed_fold9']}, Fold-10 seed "
            f"{meta['seed_fold10']}); NI margin {meta['ni_margin']}; Holm within family. FAR@95 = macro false-alarm "
            f"rate at 95 % sensitivity over {', '.join(tm['far_macro_classes'])}.", ""]


VERDICTS = {
    "F1": "H1 **not supported**: BiMamba-2 NA has a significantly HIGHER −6 dB FAR than ResNet18-1D NA (F1.1); "
          "−6 dB AUROC, native-noisy FAR and clean FAR do not differ (F1.2–F1.4).",
    "F2": "H2 **supported**: BiMamba-2 NA is non-inferior to the best clean-trained baseline (TCN) on clean AUROC.",
    "F3": "H4 **supported** for all six architectures: noise-aware training lowers −6 dB FAR at clean-locked "
          "thresholds.",
    "F4": "H5 **not supported**: the FA-asymmetric loss never lowers −6 dB FAR (TCN and BiMamba-2 significantly "
          "higher, ResNet18-1D n.s.); clean AUROC is non-inferior for all three.",
}


def check_verdicts(c: pd.DataFrame) -> None:
    r = c.set_index("id")
    assert r.loc["F1.1", "reject_h0"] and r.loc["F1.1", "delta"] > 0
    assert not r.loc[["F1.2", "F1.3", "F1.4"], "reject_h0"].any()
    assert r.loc["F2.1", "reject_h0"]
    f3_ = r.loc[[f"F3.{i}" for i in range(1, 7)]]
    assert f3_["reject_h0"].all() and (f3_["delta"] < 0).all()
    assert not r.loc["F4.1", "reject_h0"] and r.loc[["F4.2", "F4.3"], "reject_h0"].all()
    assert (r.loc[["F4.1", "F4.2", "F4.3"], "delta"] > 0).all()
    assert r.loc[["F4.4", "F4.5", "F4.6"], "reject_h0"].all()


def section_confirmatory() -> list[str]:
    c = T("phase6_test_confirmatory.csv")
    assert len(c) == 17
    check_verdicts(c)
    out = ["## 2. Confirmatory D-60 contrasts, Fold 10 (source: `results/tables/phase6_test_confirmatory.csv`)", "",
           "| ID | Arm A | Arm B | Endpoint | A mean | B mean | Δ (A − B) | 95 % CI | Holm p | Decision |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in c.iterrows():
        ni = r["test"] == "noninferiority"
        ep = {"far95": "FAR@95", "auroc": "AUROC"}[r["metric"]]
        view = {"mixed_-6dB": "−6 dB", "clean": "clean", "clean@native_noisy": "native-noisy"}[r["view"]]
        ci = f"[{f3(r['ci_lo'], 4, True)}, ∞)" if ni else f"[{f3(r['ci_lo'], 4, True)}, {f3(r['ci_hi'], 4, True)}]"
        dec = ("NI shown" if r["reject_h0"] else "NI not shown") if ni else ("reject H0" if r["reject_h0"] else "n.s.")
        out.append(f"| {r['id']} | {arm_label(r['arm_a'])} | {arm_label(r['arm_b'])} | {view} {ep}"
                   f"{' (NI −0.01)' if ni else ''} | {f3(r['a_mean'], 4)} | {f3(r['b_mean'], 4)} | "
                   f"{f3(r['delta'], 4, True)} | {ci} | {pv(r['p_holm'])} | {dec} |")
    out += ["", "Verdicts (asserted against the table by the generating script):", ""]
    out += [f"- **{k}:** {v}" for k, v in VERDICTS.items()]
    out += ["- **H3:** not evaluable (no held-out-noise training arm).", ""]
    return out


def section_six_models() -> list[str]:
    six = T("phase6_test_6models.csv")
    cols = [("clean AUROC", "clean AUROC"), ("−6 dB AUROC", "−6 dB AUROC"), ("clean FAR", "clean FAR"),
            ("0 dB FAR", "0 dB FAR"), ("−6 dB FAR", "−6 dB FAR"), ("SNR-avg FAR", "SNR-avg FAR"),
            ("native-noisy FAR", "native-noisy FAR")]
    out = ["## 3. Six-model Fold-10 results (source: `results/tables/phase6_test_6models.csv`; full SNR grid in "
           "`results/tables/phase6_test_snr_grid.csv`)", "",
           "Mean ± SD over seeds 42/123/456, single models, frozen clean_fold9 thresholds.", "",
           "| Model | Regime | " + " | ".join(c for _, c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for reg in ("noise_aware", "clean"):
        for m in MODELS:
            r = one(six, model=m, regime=reg)
            out.append(f"| {NAME[m]} | {'NA' if reg == 'noise_aware' else 'clean'} | "
                       + " | ".join(ms(r[f'{c} mean'], r[f'{c} sd']) for c, _ in cols) + " |")
    out += ["", "Per-class sensitivity at −6 dB, frozen clean_fold9 thresholds (target 0.95; D-40):", "",
            "| Model | Regime | " + " | ".join(CLASSES) + " |", "|---|---|" + "---|" * 5]
    for reg in ("noise_aware", "clean"):
        for m in MODELS:
            r = one(six, model=m, regime=reg)
            out.append(f"| {NAME[m]} | {'NA' if reg == 'noise_aware' else 'clean'} | "
                       + " | ".join(ms(r[f'−6 dB sens {k} mean'], r[f'−6 dB sens {k} sd']) for k in CLASSES) + " |")
    out += ["", "Single-artifact NSTDB noise at −6 dB, noise-aware models, macro FAR@95 (descriptive):", "",
            "| Model | bw | ma | em |", "|---|---|---|---|"]
    for m in MODELS:
        r = one(six, model=m, regime="noise_aware")
        out.append(f"| {NAME[m]} | " + " | ".join(ms(r[f'{n} −6 dB FAR mean'], r[f'{n} −6 dB FAR sd'])
                                                 for n in ("bw", "ma", "em")) + " |")
    out.append("")
    return out


def section_exploratory() -> list[str]:
    x = T("phase6_test_exploratory.csv")
    keep = x[x["family"].str.startswith(("X3", "X4", "X5", "X6"))]
    out = ["## 4. Selected exploratory contrasts (source: `results/tables/phase6_test_exploratory.csv`)", "",
           "| ID | Arm A | Arm B | View | Metric | A mean | B mean | Δ | 95 % CI | Holm p (within family) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in keep.iterrows():
        view = "SNR-avg (6 levels)" if "|" in r["view"] else r["view"]
        out.append(f"| {r['id']} | {arm_label(r['arm_a'])} | {arm_label(r['arm_b'])} | {view} | {r['metric']} "
                   f"({r['policy']}) | {f3(r['a_mean'], 4)} | {f3(r['b_mean'], 4)} | {f3(r['delta'], 4, True)} | "
                   f"[{f3(r['ci_lo'], 4, True)}, {f3(r['ci_hi'], 4, True)}] | {pv(r['p_holm'])} |")
    out.append("")
    return out


def section_threshold_shift() -> list[str]:
    p = T("phase7_test_posthoc_exploratory.csv")
    out = ["## 5. Threshold shift (EXPLORATORY; sources: `results/tables/phase6_test_diag_oracle.csv`, "
           "`results/tables/phase7_test_posthoc_exploratory.csv` part A)", "",
           "Noise-aware models, Fold 10, macro FAR@95. SNR-matched = per-class 95 %-sensitivity thresholds fitted on "
           "Fold 9 at the same SNR and applied unchanged to Fold 10 (out of sample); oracle = re-locked on the "
           "Fold-10 condition itself (in sample, not deployable). gap = FAR − oracle FAR.", ""]
    for cond, lab in (("mixed_-6dB", "−6 dB"), ("mixed_+0dB", "0 dB")):
        a = p[(p.part == "A") & (p.condition == cond)]
        out += [f"### {lab}", "", "| Model | clean_fold9 | mixed_snr_fold9 | SNR-matched Fold 9 | oracle Fold 10 | "
                "gap clean_fold9 | gap SNR-matched | path.-macro sens, SNR-matched | min class sens, SNR-matched |",
                "|---|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            arm = f"final_{m}_noise_aware_bce"
            f = {q: one(a, arm=arm, policy=q, metric="far95") for q in
                 ("clean_fold9", "mixed_snr_fold9", "snr_matched_fold9", "oracle_fold10")}
            g0 = one(a, arm=arm, policy="clean_fold9", metric="far95_gap_to_oracle")["mean"]
            g1 = one(a, arm=arm, policy="snr_matched_fold9", metric="far95_gap_to_oracle")["mean"]
            s = one(a, arm=arm, policy="snr_matched_fold9", metric="sens_path_macro")
            cls = {k: one(a, arm=arm, policy="snr_matched_fold9", metric="sens", cls=k)["mean"] for k in CLASSES}
            kmin = min(cls, key=cls.get)
            out.append(f"| {NAME[m]} | " + " | ".join(ms(f[q]["mean"], f[q]["sd"]) for q in f)
                       + f" | {f3(g0, 3, True)} | {f3(g1, 3, True)} | {ms(s['mean'], s['sd'])} | "
                         f"{f3(cls[kmin])} ({kmin}) |")
        out.append("")
    a = p[(p.part == "A") & (p.condition == "mixed_-6dB")]
    bm = one(a, arm="final_bimamba2_noise_aware_bce", policy="snr_matched_fold9", metric="far95")["mean"]
    rn = one(a, arm="final_resnet1d18_noise_aware_bce", policy="snr_matched_fold9", metric="far95")["mean"]
    out += [f"- BiMamba-2 NA − ResNet18-1D NA at −6 dB under SNR-matched Fold-9 thresholds: "
            f"{f3(bm - rn, 3, True)} (seed means; no CI, exploratory).",
            "- SNR-matched thresholds land slightly below the 95 % sensitivity target on Fold 10 (table column), "
            "which is why their FAR can fall below the in-sample oracle.", ""]
    return out


def section_calibration() -> list[str]:
    cal = T("phase6_test_diag_calibration.csv")
    p = T("phase7_test_posthoc_exploratory.csv")
    b = p[p.part == "B"]
    inv = p[p.part == "B_invariance"]["mean"].max()
    out = ["## 6. Calibration (sources: `results/tables/phase6_test_diag_calibration.csv`; recalibration from "
           "`results/tables/phase7_test_posthoc_exploratory.csv` part B, EXPLORATORY)", "",
           "Macro over 5 classes, Fold 10. α = calibration intercept (α < 0 with mean P > prevalence = over-prediction), "
           "β = slope.", "", "| Arm | condition | α | β | ECE | mean P | prevalence |", "|---|---|---|---|---|---|---|"]
    arms = [f"final_{m}_noise_aware_bce" for m in MODELS] + \
           [f"ablation_{m}_noise_aware_fa" for m in ("resnet1d18", "tcn", "bimamba2")]
    for a in arms:
        for cond in ("clean", "mixed_-6dB"):
            r = one(cal, arm=a, condition=cond, **{"class": "macro"})
            out.append(f"| {arm_label(a)} | {cond} | {f3(r['cal_intercept_mean'], 3, True)} | "
                       f"{f3(r['cal_slope_mean'])} | {f3(r['ece_mean'], 4)} | {f3(r['mean_prob_mean'])} | "
                       f"{f3(r['prevalence_mean'])} |")
    out += ["", "Post-hoc recalibration fitted per class on Fold-9 clean, evaluated on Fold 10 (FA-loss models):", "",
            "| Arm | Fold-10 condition | method | α | β | ECE | mean P |", "|---|---|---|---|---|---|---|"]
    for m in ("resnet1d18", "tcn", "bimamba2"):
        a = f"ablation_{m}_noise_aware_fa"
        for cond in ("clean", "mixed_-6dB"):
            for meth in ("none", "temperature", "platt"):
                r = {k: one(b, arm=a, condition=cond, policy=meth, fit_source="clean", metric=k)["mean"]
                     for k in ("cal_intercept", "cal_slope", "ece", "mean_prob")}
                out.append(f"| {arm_label(a)} | {cond} | {meth} | {f3(r['cal_intercept'], 3, True)} | "
                           f"{f3(r['cal_slope'])} | {f3(r['ece'], 4)} | {f3(r['mean_prob'])} |")
    assert inv <= 1e-12
    out += ["", f"- Monotone per-class recalibration leaves FAR@95 unchanged: maximum |Δ FAR@95| = {inv:.0f} over all "
                "9 arms × 3 seeds × 2 methods × 2 fit sources × 2 threshold rules × 2 conditions.", ""]
    return out


def section_warmup() -> list[str]:
    w = T("phase7_val_transformer_warmup.csv")
    out = ["## 7. D-43 warmup check, Fold 9 only (source: `results/tables/phase7_val_transformer_warmup.csv`)", "",
           "1D-Transformer, noise-aware, seeds 42/123/456; warmup 3 = frozen finals.", "",
           "| Warmup | clean AUROC | −6 dB AUROC | clean FAR | −6 dB FAR | −6 dB ECE | best epoch |",
           "|---|---|---|---|---|---|---|"]
    for _, r in w.iterrows():
        out.append(f"| {int(r['warmup'])} | " + " | ".join(
            ms(r[f'{c} mean'], r[f'{c} sd']) for c in ("clean AUROC", "−6 dB AUROC", "clean FAR", "−6 dB FAR",
                                                         "−6 dB ECE")) + f" | {ms(r['best epoch mean'], r['best epoch sd'], 1)} |")
    out += ["", "- D-43 closed (D-62): warmup 3 did not disadvantage the 1D-Transformer.", ""]
    return out


def section_500hz() -> list[str]:
    pr = T("phase7_500hz_probe.csv")
    out = ["## 8. 500 Hz feasibility (source: `results/tables/phase7_500hz_probe.csv`) — NO-GO (D-62)", "",
           f"PTB-XL records500 on disk: {bool(pr['records500_on_disk'].iloc[0])}; dedicated VRAM "
           f"{pr['dedicated_vram_gb'].iloc[0]:.2f} GB; synthetic bf16 training step.", "",
           "| Model | L | batch | step (s) | peak VRAM (GB) | projected epoch, GPU only (min) | status |",
           "|---|---|---|---|---|---|---|"]
    for r in pr.itertuples():
        if r.status == "OOM":
            out.append(f"| {NAME[r.model]} | {r.L} | {r.batch} | — | — | — | OOM |")
        else:
            out.append(f"| {NAME[r.model]} | {r.L} | {r.batch} | {r.step_s:.3f} | {r.peak_vram_gb:.2f} | "
                       f"{r.projected_epoch_gpu_min:.1f} | {r.status} |")
    out += ["", "- Limitation for the manuscript: at 100 Hz the Nyquist limit is 50 Hz, so EMG (muscle-artifact) energy "
                "above 50 Hz is absent and the `ma` stress test is milder than at 500 Hz.", ""]
    return out


def section_deployment() -> list[str]:
    d = T("phase7_deployment_profile.csv")
    meta = json.loads((TABLES / "phase7_deployment_profile_meta.json").read_text(encoding="utf-8"))
    s4 = T("phase7_s4d_cpu_profile.csv")
    top = s4.iloc[0]
    out = ["## 9. Deployment profile (sources: `results/tables/phase7_deployment_profile.csv`, "
           "`results/tables/phase7_s4d_cpu_profile.csv`)", "",
           f"GPU {meta['gpu']} ({meta['gpu_precision']}); CPU {meta['cpu']} ({meta['cpu_precision']}, "
           f"{meta['cpu_threads']} threads); input {meta['input']}; latency per ECG, median.", "",
           "| Model | params | ckpt (MB) | GPU b1 (ms) | GPU b64 (ms/ECG) | GPU b64 VRAM (MB) | CPU b1 (ms) | "
           "train (s/epoch) | train VRAM (GB) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in d.itertuples():
        out.append(f"| {r.name} | {r.params:,} | {r.ckpt_mb:.2f} | {r.gpu_b1_median_ms:.2f} | "
                   f"{r.gpu_b64_median_ms:.3f} | {r.gpu_b64_peak_vram_mb:.1f} | {r.cpu_b1_median_ms:.2f} | "
                   f"{r.train_median_epoch_s:.1f} | {r.train_peak_vram_gb:.3f} |")
    out += ["", f"- S4D CPU latency: `{top['op']}` takes {100 * top['self_cpu_share']:.1f} % of self CPU time "
                f"({top['calls_per_forward']:.0f} calls per forward = 4 per `S4DKernel.forward` x 12 kernels): the SSM "
                f"convolution kernel is regenerated on every forward pass, dominated by the complex exponential over "
                f"the (H, N/2, L) Vandermonde grid (`src/models/s4d.py`). The kernel depends only on the weights, so "
                f"it could be cached for inference (not done here; all models were profiled as trained).",
            "- BiMamba-2 uses the pure-PyTorch SSD scan (official fused `mamba-ssm` kernels are Linux-only).", ""]
    return out


def build() -> str:
    lines = ["# MANUSCRIPT NUMBERS — script-generated, do not edit by hand", "",
             "Generated by `python -m experiments.make_manuscript_numbers` from committed tables; regenerated and "
             "compared by `tests/test_phase7_artifacts.py`. Quote numbers from here (or the cited CSV), never from "
             "memory. Exploratory results are labelled as such.", ""]
    for f in (section_provenance, section_cohort, section_confirmatory, section_six_models, section_exploratory,
              section_threshold_shift, section_calibration, section_warmup, section_500hz, section_deployment):
        lines += f()
    return "\n".join(lines)


def main(argv=None) -> int:
    OUT.write_text(build(), encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

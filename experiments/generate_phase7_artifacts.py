"""Phase 7A.4 / 7B publication figures and LaTeX tables (D-61, D-62). No Fold-10 inference; no run file is read or
written here (the full SNR grid is aggregated read-only from test_metrics.json by experiments/phase7_snr_grid.py).

Every number comes from committed tables (read-only):
  results/tables/phase6_test_{confirmatory,exploratory,6models,diag_oracle,diag_calibration,diag_sensitivity,
                              snr_grid}.csv
  results/tables/phase7_deployment_profile.csv, results/tables/phase7_test_posthoc_exploratory.csv
Figures (results/figures/, .pdf + 300 DPI .png; Okabe-Ito palette + per-model markers):
  fig1_snr_degradation                  macro-AUROC and clean-locked FAR vs SNR, clean-trained vs noise-aware (Fold 10)
  fig2_threshold_shift_and_sensitivity  (a) −6 dB clean-locked vs oracle FAR@95%; (b) per-class sensitivity at −6 dB
  fig3_single_noise_and_calibration     (a) bw/ma/em −6 dB FAR; (b) ECE and (c) slope vs SNR; (d) FA mean-P shift
  fig4_pareto_efficiency                −6 dB FAR / AUROC vs GPU batch-1 latency (log), marker area ∝ params
  fig5_confirmatory_forest              the 17 D-60 confirmatory contrasts (zero line, −0.01 NI margin)
LaTeX (results/tables/latex/, booktabs): tab1_confirmatory_d60, tab2_fold10_6models, tab3_ablations_and_oracle,
  tab4_deployment_profile, tab5_posthoc_exploratory (EXPLORATORY post-hoc check, D-62; never confirmatory).
Phase 9B.2 (D-65), a SEPARATE cohort (Georgia G12EC, prospective zero-shot external validation): fig6_external_georgia
  ((a) -6 dB clean-locked vs blind SQI-routed vs Georgia oracle FAR@95%, (b) E1-E4 forest) and tab6_external_georgia,
  from results/tables/phase9b2_external_{confirmatory,6models,cohort}.csv. fig1-fig5 and tab1-tab5 never read them.
Terminology (D-63, labels only; every number unchanged): clean-locked FAR = FAR_tau95, the macro false-alarm rate at
per-class thresholds frozen at 95% sensitivity on clean Fold 9 (also mixed-SNR-locked and Fold-9 SNR-matched FAR);
"Oracle FAR@95%" (iso-sensitivity) is reserved for the in-sample Fold-10 oracle that re-locks thresholds on the test
condition. The confirmatory analysis is "internally pre-specified prior to test unlock" (not externally registered).
Usage: python -m experiments.generate_phase7_artifacts
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
LATEX = TABLES / "latex"

MODELS = ("resnet1d18", "tcn", "transformer1d", "bilstm", "s4d", "bimamba2")
NAME = {"resnet1d18": "ResNet18-1D", "tcn": "TCN", "transformer1d": "1D-Transformer", "bilstm": "Bi-LSTM",
        "s4d": "S4D", "bimamba2": "BiMamba-2"}
# Okabe-Ito (yellow omitted: too light on white); markers are the secondary encoding
COLOR = {"resnet1d18": "#0072B2", "tcn": "#E69F00", "transformer1d": "#009E73", "bilstm": "#CC79A7",
         "s4d": "#56B4E9", "bimamba2": "#D55E00"}
MARKER = {"resnet1d18": "o", "tcn": "s", "transformer1d": "^", "bilstm": "D", "s4d": "v", "bimamba2": "P"}
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
SNR_COND = ("clean", "mixed_+24dB", "mixed_+18dB", "mixed_+12dB", "mixed_+6dB", "mixed_+0dB", "mixed_-6dB")
SNR_LABEL = ("Clean", "24", "18", "12", "6", "0", "−6")
REGIME = {"clean": "clean-trained", "noise_aware": "noise-aware"}
FIGURES = ("fig1_snr_degradation", "fig2_threshold_shift_and_sensitivity", "fig3_single_noise_and_calibration",
           "fig4_pareto_efficiency", "fig5_confirmatory_forest")
TEX = ("tab1_confirmatory_d60", "tab2_fold10_6models", "tab3_ablations_and_oracle", "tab4_deployment_profile",
       "tab5_posthoc_exploratory")
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
# D-63 display labels (matplotlib mathtext / LaTeX)
FT = r"$\mathrm{FAR}_{\tau_{95}}$"                 # clean-locked FAR (figures)
FT_TEX = r"$\mathrm{FAR}_{\tau_{95}}$"             # same symbol in the LaTeX tables
TAU_NOTE = (r"$\mathrm{FAR}_{\tau_{95}}$ = clean-locked FAR: macro false-alarm rate over MI/STTC/CD/HYP at "
            r"per-class thresholds $\tau_{95}$ frozen at 95\% sensitivity on clean Fold 9, read together with the "
            r"realised Fold-10 sensitivity.")


def arm(model: str, regime: str = "noise_aware", tag: str = "bce") -> str:
    return f"{'final' if tag == 'bce' else 'ablation'}_{model}_{regime}_{tag}"


def parse_arm(a: str) -> tuple[str, str, str]:
    kind, rest = a.split("_", 1)
    for m in MODELS:
        if rest.startswith(m + "_"):
            rest = rest[len(m) + 1:]
            reg = "noise_aware" if rest.startswith("noise_aware") else "clean"
            return m, reg, rest[len(reg) + 1:]
    raise ValueError(a)


def arm_label(a: str) -> str:
    m, reg, tag = parse_arm(a)
    t = {"bce": "", "fa": " FA", "bp": " BP-train"}[tag]
    return f"{NAME[m]} {'NA' if reg == 'noise_aware' else 'clean'}{t}"


def load() -> dict[str, pd.DataFrame]:
    names = ("confirmatory", "exploratory", "6models", "diag_oracle", "diag_calibration", "diag_sensitivity",
             "snr_grid")
    d = {n: pd.read_csv(TABLES / f"phase6_test_{n}.csv") for n in names}
    d["profile"] = pd.read_csv(TABLES / "phase7_deployment_profile.csv")
    d["posthoc"] = pd.read_csv(TABLES / "phase7_test_posthoc_exploratory.csv")
    return d


def one(df: pd.DataFrame, **kw) -> pd.Series:
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    sel = df[m]
    if len(sel) != 1:
        raise KeyError(f"{kw}: {len(sel)} rows")
    return sel.iloc[0]


def finite(*xs) -> None:
    for x in xs:
        if not np.all(np.isfinite(np.asarray(x, float))):
            raise ValueError(f"non-finite value in figure data: {x}")


# ----------------------------------------------------------------------------------------------- figures
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.5, "lines.markersize": 4.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
    return plt


def _save(fig, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(FIGS / f"{name}.png", dpi=300, metadata={"Software": None})


def _model_legend(fig, plt, ncol=6, y=1.0):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLOR[m], marker=MARKER[m], label=NAME[m]) for m in MODELS]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False)


def fig1(d, plt) -> None:
    grid = d["snr_grid"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex=True, sharey="row")
    x = np.arange(len(SNR_COND))
    for j, reg in enumerate(("clean", "noise_aware")):
        for m in MODELS:
            a = arm(m, reg)
            for i, metric in enumerate(("auroc", "far95")):
                mu = np.array([one(grid, arm=a, condition=c)[f"{metric}_mean"] for c in SNR_COND])
                sd = np.array([one(grid, arm=a, condition=c)[f"{metric}_sd"] for c in SNR_COND])
                finite(mu, sd)
                ax = axes[i, j]
                ax.fill_between(x, mu - sd, mu + sd, color=COLOR[m], alpha=0.15, lw=0)
                ax.plot(x, mu, color=COLOR[m], marker=MARKER[m])
        axes[0, j].set_title(f"({'ab'[j]}) {REGIME[reg]}: macro-AUROC")
        axes[1, j].set_title(f"({'cd'[j]}) {REGIME[reg]}: clean-locked FAR (" + FT + ")")
        axes[1, j].set_xticks(x, SNR_LABEL)
        axes[1, j].set_xlabel("SNR (dB), mixed NSTDB noise")
    axes[0, 0].set_ylabel("macro-AUROC")
    axes[1, 0].set_ylabel("Clean-locked FAR (" + FT + "), MI/STTC/CD/HYP\nthresholds frozen on clean Fold 9")
    _model_legend(fig, plt)
    fig.tight_layout()
    _save(fig, FIGURES[0])
    plt.close(fig)


def fig2(d, plt) -> None:
    orc, sens = d["diag_oracle"], d["diag_sensitivity"]
    fig = plt.figure(figsize=(7.0, 3.6))
    gs = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.15), wspace=0.55)
    ax = fig.add_subplot(gs[0])
    rows = [(m, reg) for reg in ("noise_aware", "clean") for m in MODELS]
    for i, (m, reg) in enumerate(rows):
        a = arm(m, reg)
        fz = one(orc, arm=a, condition="mixed_-6dB", policy="clean_fold9")["far95_macro_mean"]
        oc = one(orc, arm=a, condition="mixed_-6dB", policy="oracle_same_condition")["far95_macro_mean"]
        finite(fz, oc)
        y = len(rows) - 1 - i
        ax.plot([oc, fz], [y, y], color=GRID, lw=2, zorder=1)
        ax.scatter([oc], [y], s=26, facecolor="white", edgecolor=COLOR[m], marker=MARKER[m], lw=1.2, zorder=3)
        ax.scatter([fz], [y], s=26, color=COLOR[m], marker=MARKER[m], zorder=3, edgecolor="white", lw=0.5)
    ax.set_yticks(range(len(rows)), [f"{NAME[m]} {'NA' if r == 'noise_aware' else 'clean'}" for m, r in rows][::-1])
    ax.axhline(5.5, color=MUTED, lw=0.6)
    ax.set_xlabel("−6 dB macro false-alarm rate")
    ax.set_title("(a) Clean-locked FAR (" + FT + ", filled) vs\nOracle FAR@95% (iso-sensitivity, open)")
    ax.grid(axis="y", visible=False)
    ax2 = fig.add_subplot(gs[1])
    mat = np.array([[one(sens, arm=arm(m, r), view="mixed_-6dB", policy="clean_fold9")[f"sens_{c}_mean"]
                     for c in CLASSES] for m, r in rows])
    finite(mat)
    im = ax2.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax2.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                     color="white" if mat[i, j] > 0.6 else INK)
    ax2.set_xticks(range(len(CLASSES)), CLASSES)
    ax2.set_yticks(range(len(rows)), [f"{NAME[m]} {'NA' if r == 'noise_aware' else 'clean'}" for m, r in rows])
    ax2.axhline(5.5, color="white", lw=2)
    ax2.grid(False)
    ax2.set_title("(b) per-class sensitivity at −6 dB\n(frozen clean-Fold-9 thresholds, target 0.95)")
    fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.03, label="sensitivity")
    _save(fig, FIGURES[1])
    plt.close(fig)


def fig3(d, plt) -> None:
    six, cal = d["6models"], d["diag_calibration"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))
    ax = axes[0, 0]
    noises = (("bw", "baseline wander"), ("ma", "muscle artifact"), ("em", "electrode motion"))
    w = 0.13
    for k, m in enumerate(MODELS):
        r = one(six, model=m, regime="noise_aware")
        mu = [r[f"{n} −6 dB FAR mean"] for n, _ in noises]
        sd = [r[f"{n} −6 dB FAR sd"] for n, _ in noises]
        finite(mu, sd)
        ax.bar(np.arange(3) + (k - 2.5) * w, mu, w * 0.9, yerr=sd, color=COLOR[m], label=NAME[m],
               error_kw={"lw": 0.7, "ecolor": MUTED, "capsize": 1.5})
    ax.set_xticks(range(3), [lab for _, lab in noises])
    ax.set_ylabel("−6 dB clean-locked FAR (" + FT + ")")
    ax.set_title("(a) single-artifact NSTDB noise at −6 dB (noise-aware)")
    ax.grid(axis="x", visible=False)
    x = np.arange(len(SNR_COND))
    for ax, col, lab, ref in ((axes[0, 1], "ece_mean", "ECE (macro)", None),
                              (axes[1, 0], "cal_slope_mean", "calibration slope β (macro)", 1.0)):
        for m in MODELS:
            v = np.array([one(cal, arm=arm(m), condition=c, **{"class": "macro"})[col] for c in SNR_COND])
            finite(v)
            ax.plot(x, v, color=COLOR[m], marker=MARKER[m])
        if ref is not None:
            ax.axhline(ref, color=MUTED, lw=0.8, ls="--")
        ax.set_xticks(x, SNR_LABEL)
        ax.set_xlabel("SNR (dB), mixed NSTDB noise")
        ax.set_ylabel(lab)
    axes[0, 1].set_title("(b) ECE vs SNR (noise-aware)")
    axes[1, 0].set_title("(c) calibration slope vs SNR (noise-aware; 1 = ideal)")
    ax = axes[1, 1]
    fa_models = ("resnet1d18", "tcn", "bimamba2")
    prev = None
    for i, m in enumerate(fa_models):
        b = one(cal, arm=arm(m), condition="clean", **{"class": "macro"})
        f = one(cal, arm=arm(m, tag="fa"), condition="clean", **{"class": "macro"})
        finite(b["mean_prob_mean"], f["mean_prob_mean"], f["cal_intercept_mean"])
        prev = b["prevalence_mean"]
        ax.plot([i, i], [b["mean_prob_mean"], f["mean_prob_mean"]], color=GRID, lw=2, zorder=1)
        ax.scatter([i], [b["mean_prob_mean"]], s=30, color=COLOR[m], marker=MARKER[m], zorder=3)
        ax.scatter([i], [f["mean_prob_mean"]], s=30, facecolor="white", edgecolor=COLOR[m], marker=MARKER[m],
                   lw=1.2, zorder=3)
        ax.annotate(f"α = {f['cal_intercept_mean']:+.2f}".replace("-", "−"), (i, f["mean_prob_mean"]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=6.5, color=INK)
    finite(prev)
    ax.axhline(prev, color=MUTED, lw=0.8, ls="--")
    ax.text(len(fa_models) - 0.5, prev, f"prevalence {prev:.3f}", va="bottom", ha="right", fontsize=6.5, color=MUTED)
    ax.set_xticks(range(len(fa_models)), [NAME[m] for m in fa_models])
    ax.set_xlim(-0.5, len(fa_models) - 0.3)
    ax.set_ylabel("mean predicted probability (clean, macro)")
    ax.set_title("(d) FA loss shifts probabilities upward\n(filled BCE, open FA; α = calibration intercept, FA)")
    ax.grid(axis="x", visible=False)
    _model_legend(fig, plt)
    fig.tight_layout()
    _save(fig, FIGURES[2])
    plt.close(fig)


def _pareto(xs, ys) -> list[int]:
    """Indices of points not dominated (lower latency and lower FAR both better)."""
    idx = sorted(range(len(xs)), key=lambda i: (xs[i], ys[i]))
    front, best = [], math.inf
    for i in idx:
        if ys[i] < best:
            front.append(i)
            best = ys[i]
    return front


def matplotlib_null():
    from matplotlib.ticker import NullFormatter
    return NullFormatter()


def fig4(d, plt) -> None:
    six, prof = d["6models"], d["profile"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    lat = np.array([one(prof, model=m)["gpu_b1_median_ms"] for m in MODELS])
    par = np.array([one(prof, model=m)["params"] for m in MODELS], float)
    size = 25 + 120 * par / par.max()
    for ax, col, lab, better in ((axes[0], "−6 dB FAR", "−6 dB clean-locked FAR (" + FT + ")\n(lower is better)", "low"),
                                 (axes[1], "−6 dB AUROC", "−6 dB macro-AUROC\n(higher is better)", "high")):
        mu = np.array([one(six, model=m, regime="noise_aware")[f"{col} mean"] for m in MODELS])
        sd = np.array([one(six, model=m, regime="noise_aware")[f"{col} sd"] for m in MODELS])
        finite(lat, mu, sd)
        for k, m in enumerate(MODELS):
            ax.errorbar(lat[k], mu[k], yerr=sd[k], color=MUTED, lw=0.7, capsize=1.5, zorder=1)
            ax.scatter(lat[k], mu[k], s=size[k], color=COLOR[m], marker=MARKER[m], edgecolor="white", lw=0.6,
                       zorder=3)
            ax.annotate(NAME[m], (lat[k], mu[k]), xytext=(5, 4), textcoords="offset points", fontsize=6.5)
        f = _pareto(list(lat), list(mu if better == "low" else -mu))
        f = sorted(f, key=lambda i: lat[i])
        if len(f) > 1:
            ax.plot(lat[f], mu[f], color=MUTED, lw=0.8, ls="--", zorder=2, label="Pareto front")
            ax.legend(loc="upper left", frameon=False)
        ax.set_xscale("log")
        ticks = [t for t in (3, 4, 6, 10, 20, 30, 50) if lat.min() / 1.3 <= t <= lat.max() * 1.3]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib_null())
        ax.set_xlabel("GPU latency, batch 1 (ms/ECG, bf16, log scale)")
        ax.set_ylabel(lab)
    axes[0].set_title("(a) false alarms vs latency (noise-aware, Fold 10)")
    axes[1].set_title("(b) discrimination vs latency (marker area ∝ params)")
    fig.tight_layout()
    _save(fig, FIGURES[3])
    plt.close(fig)


def _contrast_label(r) -> str:
    ep = {"far95": FT, "auroc": "AUROC"}[r["metric"]]
    view = {"mixed_-6dB": "−6 dB", "clean": "clean", "clean@native_noisy": "native-noisy"}.get(r["view"], r["view"])
    return f"{r['id']}  {arm_label(r['arm_a'])} − {arm_label(r['arm_b'])}  [{view} {ep}]"


def fig5(d, plt) -> None:
    c = d["confirmatory"]
    if len(c) != 17:
        raise ValueError(f"expected 17 confirmatory contrasts, got {len(c)}")
    groups = (("far95", "(a) clean-locked FAR (" + FT + ") contrasts (two-sided; Δ < 0 favours arm A)"),
              ("auroc", "(b) macro-AUROC contrasts (NI margin −0.01, one-sided)"))
    n = [int((c["metric"] == g).sum()) for g, _ in groups]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.6), gridspec_kw={"height_ratios": n})
    for ax, (g, title) in zip(axes, groups):
        sub = c[c["metric"] == g].reset_index(drop=True)
        for i, r in sub.iterrows():
            y = len(sub) - 1 - i
            lo, hi = r["ci_lo"], r["ci_hi"]
            finite(r["delta"], lo)
            col = INK if r["reject_h0"] else MUTED
            if np.isfinite(hi):
                ax.plot([lo, hi], [y, y], color=col, lw=1.2)
            else:   # one-sided NI interval [lo, +inf)
                ax.annotate("", xy=(0.012, y), xytext=(lo, y),
                            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.2})
            ax.scatter([r["delta"]], [y], s=22, zorder=3, color=col if r["reject_h0"] else "white",
                       edgecolor=col, lw=1.0)
        ax.axvline(0, color=MUTED, lw=0.8)
        if g == "auroc":
            ax.axvline(-0.01, color="#D55E00", lw=0.9, ls="--")
            ax.text(-0.01, len(sub) - 0.4, " NI margin −0.01", color="#D55E00", fontsize=6.5, va="bottom")
            ax.set_xlim(-0.016, 0.014)
            ax.set_ylim(-0.6, len(sub) - 0.1)
        ax.set_yticks(range(len(sub)), [_contrast_label(r) for _, r in sub.iterrows()][::-1], fontsize=6.3)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Δ (arm A − arm B), patient-bootstrap 95% CI (B = 2000)")
        ax.grid(axis="y", visible=False)
    fig.text(0.01, 0.0, "Filled = H0 rejected after Holm correction within family; open = not rejected.",
             fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    _save(fig, FIGURES[4])
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- LaTeX
def num(x, nd=3, sign=False) -> str:
    x = float(x)
    if not np.isfinite(x):
        raise ValueError("non-finite table value")
    s = f"{abs(x):.{nd}f}"
    if x < 0 and float(s) != 0:
        return f"$-${s}"
    return f"+{s}" if sign else s


def pm(m, s, nd=3) -> str:
    return f"{num(m, nd)}\\,$\\pm$\\,{num(s, nd)}"


def pval(p) -> str:
    p = float(p)
    if not np.isfinite(p):
        raise ValueError("non-finite p")
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def tex_esc(s: str) -> str:
    return s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("−", "$-$")


def _wrap(body: list[str], caption: str, label: str, colspec: str, star=True, size="\\scriptsize") -> str:
    env = "table*" if star else "table"
    return "\n".join([f"% generated by experiments/generate_phase7_artifacts.py; do not edit by hand",
                      f"\\begin{{{env}}}[t]", "\\centering", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}",
                      f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", *body, "\\bottomrule", "\\end{tabular}",
                      f"\\end{{{env}}}", ""])


def tab1(d) -> str:
    c = d["confirmatory"]
    body = ["ID & Arm A & Arm B & Endpoint & Test & $\\Delta$ & 95\\% CI & $p_\\mathrm{Holm}$ & Decision \\\\",
            "\\midrule"]
    fam_prev = None
    for _, r in c.iterrows():
        if fam_prev is not None and r["family"] != fam_prev:
            body.append("\\midrule")
        fam_prev = r["family"]
        ep = {"far95": FT_TEX, "auroc": "AUROC"}[r["metric"]]
        view = {"mixed_-6dB": "$-$6 dB", "clean": "clean", "clean@native_noisy": "native-noisy"}[r["view"]]
        ni = r["test"] == "noninferiority"
        ci = f"[{num(r['ci_lo'], 4, True)}, $\\infty$)" if ni else \
            f"[{num(r['ci_lo'], 4, True)}, {num(r['ci_hi'], 4, True)}]"
        dec = ("NI shown" if r["reject_h0"] else "NI not shown") if ni else ("reject $H_0$" if r["reject_h0"]
                                                                              else "n.s.")
        body.append(f"{r['id']} & {tex_esc(arm_label(r['arm_a']))} & {tex_esc(arm_label(r['arm_b']))} & "
                    f"{view} {ep} & {'NI ($-$0.01)' if ni else 'two-sided'} & {num(r['delta'], 4, True)} & {ci} & "
                    f"{pval(r['p_holm'])} & {dec} \\\\")
    cap = ("D-60 confirmatory contrasts on Fold 10 (held-out test), internally pre-specified prior to test unlock. "
           "$\\Delta$ = arm A $-$ arm B, "
           "seed-averaged (seeds 42/123/456); patient-level bootstrap 95\\% CI ($B=2000$); Holm correction within "
           "family (F1: $H_1$ architecture, F2: $H_2$ clean non-inferiority, F3: $H_4$ threshold transfer, "
           "F4: $H_5$ loss). " + TAU_NOTE + " NA = noise-aware training; FA = false-alarm-asymmetric loss.")
    return _wrap(body, cap, "tab:confirmatory", "lllllrlrl")


def tab2(d) -> str:
    six = d["6models"]
    cols = [("clean AUROC", "AUROC clean"), ("−6 dB AUROC", "AUROC $-$6"), ("clean FAR", "FAR clean"),
            ("0 dB FAR", "FAR 0"), ("−6 dB FAR", "FAR $-$6"), ("SNR-avg FAR", "FAR avg")]
    cols += [(f"−6 dB sens {k}", k) for k in CLASSES]
    body = [" & & \\multicolumn{2}{c}{macro-AUROC} & \\multicolumn{4}{c}{clean-locked FAR (" + FT_TEX + ")} & "
            "\\multicolumn{5}{c}{sensitivity at $-$6 dB} \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}\\cmidrule(lr){9-13}",
            "Model & Regime & clean & $-$6 dB & clean & 0 dB & $-$6 dB & SNR-avg & "
            + " & ".join(CLASSES) + " \\\\", "\\midrule"]
    for reg in ("clean", "noise_aware"):
        for m in MODELS:
            r = one(six, model=m, regime=reg)
            cells = [pm(r[f"{c} mean"], r[f"{c} sd"]) for c, _ in cols]
            body.append(f"{NAME[m]} & {'NA' if reg == 'noise_aware' else 'clean'} & " + " & ".join(cells) + " \\\\")
        if reg == "clean":
            body.append("\\midrule")
    cap = ("Fold-10 test results for the six architectures (single models, mean $\\pm$ SD over seeds 42/123/456). "
           + TAU_NOTE + " Realised per-class sensitivity at $\\tau_{95}$ under $-$6 dB mixed NSTDB noise "
           "(target 0.95). "
           "SNR-avg = mean over the $-$6\\ldots24 dB grid (descriptive). NA = noise-aware training.")
    return _wrap(body, cap, "tab:fold10", "ll" + "c" * len(cols), size="\\tiny")


def tab3(d) -> str:
    c, x, orc = d["confirmatory"], d["exploratory"], d["diag_oracle"]
    body = ["\\multicolumn{7}{l}{\\textit{(A) False-alarm-asymmetric loss vs BCE (noise-aware; confirmatory F4)}} \\\\",
            "Model & Endpoint & BCE & FA & $\\Delta$ (FA$-$BCE) & 95\\% CI & $p_\\mathrm{Holm}$ \\\\", "\\midrule"]
    f4 = c[c["family"].str.startswith("F4")]
    for _, r in f4.iterrows():
        m, _, _ = parse_arm(r["arm_a"])
        ep = "$-$6 dB " + FT_TEX if r["metric"] == "far95" else "clean AUROC"
        ni = r["test"] == "noninferiority"
        ci = f"[{num(r['ci_lo'], 4, True)}, $\\infty$)" if ni else \
            f"[{num(r['ci_lo'], 4, True)}, {num(r['ci_hi'], 4, True)}]"
        body.append(f"{NAME[m]} & {ep} & {pm(r['b_mean'], r['b_sd'])} & {pm(r['a_mean'], r['a_sd'])} & "
                    f"{num(r['delta'], 4, True)} & {ci} & {pval(r['p_holm'])} \\\\")
    body += ["\\midrule",
             "\\multicolumn{7}{l}{\\textit{(B) Band-pass training vs inference-only band-pass (clean-trained; "
             "exploratory X5)}} \\\\",
             "Model & Endpoint & inference BP & BP-trained & $\\Delta$ & 95\\% CI & $p_\\mathrm{Holm}$ \\\\",
             "\\midrule"]
    for _, r in x[x["family"].str.startswith("X5")].iterrows():
        m, _, _ = parse_arm(r["arm_a"])
        body.append(f"{NAME[m]} & $-$6 dB BP AUROC & {pm(r['b_mean'], r['b_sd'])} & {pm(r['a_mean'], r['a_sd'])} & "
                    f"{num(r['delta'], 4, True)} & [{num(r['ci_lo'], 4, True)}, {num(r['ci_hi'], 4, True)}] & "
                    f"{pval(r['p_holm'])} \\\\")
    body += ["\\midrule",
             "\\multicolumn{7}{l}{\\textit{(C) Threshold transfer at $-$6 dB (noise-aware): frozen vs oracle "
             "thresholds}} \\\\",
             "Model & & clean-locked " + FT_TEX + " & mixed-SNR-locked & Oracle FAR@95\\% & shift error & \\\\",
             "\\midrule"]
    for m in MODELS:
        a = arm(m)
        fz = one(orc, arm=a, condition="mixed_-6dB", policy="clean_fold9")
        mx = one(orc, arm=a, condition="mixed_-6dB", policy="mixed_snr_fold9")
        oc = one(orc, arm=a, condition="mixed_-6dB", policy="oracle_same_condition")
        body.append(f"{NAME[m]} & macro FAR & {pm(fz['far95_macro_mean'], fz['far95_macro_sd'])} & "
                    f"{pm(mx['far95_macro_mean'], mx['far95_macro_sd'])} & "
                    f"{pm(oc['far95_macro_mean'], oc['far95_macro_sd'])} & "
                    f"{num(fz['threshold_shift_error'], 3, True)} & \\\\")
    cap = ("Fold-10 ablations and threshold-transfer diagnostics (mean $\\pm$ SD over seeds). (A) FA loss: "
           "$\\Delta$ with patient-bootstrap 95\\% CI and Holm-adjusted $p$ (F4 family; AUROC rows are one-sided "
           "non-inferiority, margin $-$0.01). (B) exploratory band-pass comparison (X5, Holm within family). "
           "(C) macro FAR at thresholds frozen on clean Fold 9 (clean-locked, " + FT_TEX + ") or on mixed-SNR "
           "Fold 9 (mixed-SNR-locked), and the in-sample Oracle FAR@95\\% (iso-sensitivity: thresholds re-locked "
           "to 95\\% sensitivity on the Fold-10 condition itself; not deployable); shift error = clean-locked FAR "
           "$-$ oracle FAR (seed-averaged). " + TAU_NOTE)
    return _wrap(body, cap, "tab:ablations", "llccrlr")


def tab4(d) -> str:
    p = d["profile"]
    body = ["Model & Params & Ckpt (MB) & GPU b1 (ms/ECG) & GPU b64 (ms/ECG) & GPU b64 VRAM (MB) & "
            "CPU b1 (ms/ECG) & Train (s/epoch) & Train VRAM (GB) \\\\", "\\midrule"]
    for m in MODELS:
        r = one(p, model=m)
        body.append(f"{NAME[m]} & {int(r['params']):,} & {num(r['ckpt_mb'], 2)} & "
                    f"{num(r['gpu_b1_median_ms'], 2)} [{num(r['gpu_b1_q25_ms'], 2)}, {num(r['gpu_b1_q75_ms'], 2)}] & "
                    f"{num(r['gpu_b64_median_ms'], 3)} & {num(r['gpu_b64_peak_vram_mb'], 1)} & "
                    f"{num(r['cpu_b1_median_ms'], 2)} [{num(r['cpu_b1_q25_ms'], 2)}, {num(r['cpu_b1_q75_ms'], 2)}] & "
                    f"{num(r['train_median_epoch_s'], 1)} & {num(r['train_peak_vram_gb'], 3)} \\\\")
    meta_path = TABLES / "phase7_deployment_profile_meta.json"
    import json
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cap = (f"Deployment profile (input 12 leads $\\times$ 1000 samples, 10 s at 100 Hz). GPU: "
           f"{tex_esc(meta['gpu'])}, bf16 autocast, inference latency per ECG, median [IQR]; peak VRAM = maximum "
           f"allocated memory during batch-64 inference (weights included). CPU: {tex_esc(meta['cpu'])}, fp32, "
           f"{meta['cpu_threads']} threads, batch 1. Training cost from the deterministic noise-aware finals "
           f"(median epoch time, peak training VRAM). BiMamba-2 runs the pure-PyTorch SSD scan.")
    return _wrap(body, cap, "tab:deployment", "lrrrrrrrr")


def tab5(d) -> str:
    ph = d["posthoc"]
    a = ph[(ph["part"] == "A") & (ph["condition"] == "mixed_-6dB")]
    b = ph[(ph["part"] == "B") & (ph["fit_source"] == "clean")]
    inv = ph[ph["part"] == "B_invariance"]["mean"]
    if len(inv) == 0 or not np.isfinite(inv.max()):
        raise ValueError("missing FAR-invariance rows")
    pols = ("clean_fold9", "mixed_snr_fold9", "snr_matched_fold9", "oracle_fold10")
    body = [r"\multicolumn{7}{l}{\textit{(A) Threshold policies at $-$6 dB on Fold 10 (noise-aware models); "
            r"macro false-alarm rate}} \\",
            r"Model & clean-locked " + FT_TEX + r" & mixed-SNR-locked & Fold-9 SNR-matched & Oracle FAR@95\% & "
            r"sens.\ (SNR-matched) & gap (SNR-matched) \\", r"\midrule"]
    for m in MODELS:
        am = arm(m)
        f = [one(a, arm=am, policy=p, metric="far95") for p in pols]
        sm = one(a, arm=am, policy="snr_matched_fold9", metric="sens_path_macro")
        gap = one(a, arm=am, policy="snr_matched_fold9", metric="far95_gap_to_oracle")["mean"]
        body.append(f"{NAME[m]} & " + " & ".join(pm(r["mean"], r["sd"]) for r in f)
                    + f" & {pm(sm['mean'], sm['sd'])} & {num(gap, 3, True)} " + r"\\")
    body += [r"\midrule",
             r"\multicolumn{7}{l}{\textit{(B) Post-hoc recalibration of the FA-loss models (fitted per class on "
             r"Fold-9 clean)}} \\",
             r"Model & Fold-10 condition & Method & $\alpha$ & $\beta$ & ECE & mean $P$ \\", r"\midrule"]
    meth_name = {"none": "uncalibrated", "temperature": "temperature", "platt": "Platt"}
    for m in ("resnet1d18", "tcn", "bimamba2"):
        am = arm(m, tag="fa")
        for cond in ("clean", "mixed_-6dB"):
            for meth in ("none", "temperature", "platt"):
                r = {k: one(b, arm=am, condition=cond, policy=meth, metric=k)["mean"]
                     for k in ("cal_intercept", "cal_slope", "ece", "mean_prob")}
                body.append(f"{NAME[m]} FA & {'clean' if cond == 'clean' else '$-$6 dB'} & {meth_name[meth]} & "
                            f"{num(r['cal_intercept'], 3, True)} & {num(r['cal_slope'])} & {num(r['ece'])} & "
                            f"{num(r['mean_prob'])} " + r"\\")
    prev = one(b, arm=arm("resnet1d18", tag="fa"), condition="clean", policy="none", metric="prevalence")["mean"]
    cap = (r"EXPLORATORY post-hoc mechanism check (not pre-specified; does not alter Table~\ref{tab:confirmatory}). "
           r"Read-only over stored Fold-9 and Fold-10 predictions; mean $\pm$ SD over seeds. (A) Fold-9 SNR-matched "
           r"FAR: per-class 95\%-sensitivity thresholds fitted on Fold 9 at $-$6 dB and applied unchanged to Fold 10 "
           r"at $-$6 dB (new patients, disjoint NSTDB noise), against the clean-locked (" + FT_TEX + r") and "
           r"mixed-SNR-locked policies and the in-sample Fold-10 Oracle FAR@95\% (iso-sensitivity, not deployable); "
           r"sens.\ = pathology-macro sensitivity (MI/STTC/CD/HYP); gap = FAR $-$ oracle FAR. "
           f"(B) Temperature and Platt scaling per class; prevalence {num(prev)}. Monotone recalibration leaves "
           f"the clean-locked and mixed-SNR-locked FAR unchanged (thresholds re-locked on the recalibrated Fold-9 "
           f"scores; maximum absolute change {inv.max():.0f} over all arms, seeds and settings).")
    return _wrap(body, cap, "tab:posthoc", "lcccccc")

# ----------------------------------------------------------------------------------------------- Phase 9B.2 (D-65)
# Georgia G12EC external validation: kept apart from the PTB-XL Fold-10 artifacts (fig1-fig5, tab1-tab5), which this
# block never reads or writes. Inputs (committed, script-generated): phase9b2_external_{confirmatory,6models}.csv.
FIGURES_9B = ("fig6_external_georgia",)
FO_TEX = r"$\mathrm{FAR}@95\%$"                  # oracle (iso-sensitivity) label, D-63
NI_9B = 0.02                                       # E4 non-inferiority margin (D-64)
TEX_9B = ("tab6_external_georgia",)
E_DISPLAY = {"ResNet18-1D": "ResNet18-1D", "BiLSTM": "Bi-LSTM", "TCN": "TCN", "Transformer-1D": "1D-Transformer",
             "S4D": "S4D", "BiMamba-2": "BiMamba-2", "bimamba2 vs resnet1d18": "BiMamba-2 vs ResNet18-1D"}


def load_9b() -> dict[str, pd.DataFrame] | None:
    f = {n: TABLES / f"phase9b2_external_{n}.csv" for n in ("confirmatory", "6models", "cohort")}
    if not all(p.exists() for p in f.values()):
        return None
    return {n: pd.read_csv(p) for n, p in f.items()}


def _e_label(r) -> str:
    if r["family"] == "E2":
        return "E2  BiMamba-2 − ResNet18-1D (NA): " + (FT if r["test_id"].endswith("far") else "AUROC")
    arch = E_DISPLAY[r["architecture"]]
    what = {"E1": "NA − clean-trained, " + FT, "E3": "routed − locked, −6 dB", "E4": "routed − locked, as-rec."}
    return f"{r['family']}  {arch}: {what[r['family']]}"


def fig6(e, plt) -> None:
    six, conf = e["6models"], e["confirmatory"]
    if len(conf) != 17:
        raise ValueError(f"expected 17 E1-E4 contrasts, got {len(conf)}")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.16, 3.6), gridspec_kw={"width_ratios": [0.95, 1.3]})
    # (a) -6 dB: clean-locked vs blind-routed vs Georgia oracle (NA), clean-trained clean-locked as reference
    pols = (("clean_locked", "NA clean-locked " + FT, "#0072B2", "o"),
            ("blind_routed", "NA blind SQI-routed", "#D55E00", "s"),
            ("oracle_georgia", "NA Georgia oracle FAR@95%", "#009E73", "^"))
    x = np.arange(len(MODELS))
    for k, (pol, lab, col, mk) in enumerate(pols):
        mu = np.array([one(six, model=m, regime="noise_aware", condition="mixed_-6dB")[f"{pol}_far_mean"]
                       for m in MODELS])
        sd = np.array([one(six, model=m, regime="noise_aware", condition="mixed_-6dB")[f"{pol}_far_sd"]
                       for m in MODELS])
        finite(mu, sd)
        ax.errorbar(x + (k - 1.5) * 0.17, mu, yerr=sd, fmt=mk, color=col, ms=4.5, lw=1.0, capsize=1.5, label=lab)
    mu = np.array([one(six, model=m, regime="clean", condition="mixed_-6dB")["clean_locked_far_mean"] for m in MODELS])
    sd = np.array([one(six, model=m, regime="clean", condition="mixed_-6dB")["clean_locked_far_sd"] for m in MODELS])
    finite(mu, sd)
    ax.errorbar(x + 1.5 * 0.17, mu, yerr=sd, fmt="D", color=MUTED, mfc="white", ms=4, lw=1.0, capsize=1.5,
                label="clean-trained, clean-locked " + FT)
    ax.set_xticks(x, [NAME[m] for m in MODELS], rotation=35, ha="right")
    ax.set_ylabel("Macro FAR (MI/STTC/CD/HYP), −6 dB")
    ax.set_ylim(0.30, 1.0)
    ax.set_title("(a) Georgia G12EC, −6 dB mixed NSTDB noise", loc="left")
    ax.legend(loc="lower left", ncol=1, fontsize=5.6, frameon=True, framealpha=0.95, edgecolor=GRID,
              handletextpad=0.3, borderpad=0.4)
    ax.grid(axis="x", visible=False)
    # (b) E1-E4 forest, record-bootstrap 95% CI, Holm p
    sub = conf.reset_index(drop=True)
    n = len(sub)
    for i, r in sub.iterrows():
        yv = n - 1 - i
        lo, hi = r["ci_lo"], r["ci_hi"]
        col = INK if r["reject_h0"] else MUTED
        finite(r["delta"], hi)
        if np.isfinite(lo):
            bx.plot([lo, hi], [yv, yv], color=col, lw=1.2)
        else:   # one-sided interval (-inf, hi]
            bx.annotate("", xy=(-0.42, yv), xytext=(hi, yv), arrowprops={"arrowstyle": "->", "color": col, "lw": 1.1})
        bx.scatter([r["delta"]], [yv], s=20, zorder=3, color=col if r["reject_h0"] else "white", edgecolor=col, lw=1)
        p = r["p_holm"]
        bx.text(1.01, yv, ("p<0.001" if p < 0.001 else f"p={p:.3f}"), transform=bx.get_yaxis_transform(),
                fontsize=5.8, va="center", color=col)
    fam_start = sub.groupby("family", sort=False).head(1).index
    for i in fam_start[1:]:
        bx.axhline(n - i - 0.5, color=GRID, lw=0.8)
    bx.axvline(0, color=MUTED, lw=0.8)
    e4 = [n - 1 - i for i in sub.index[sub.family == "E4"]]
    bx.plot([NI_9B, NI_9B], [min(e4) - 0.4, max(e4) + 0.4], color="#D55E00", lw=0.9, ls="--")
    bx.text(NI_9B + 0.008, min(e4) - 0.35, "E4 NI\nmargin\n+0.02", color="#D55E00", fontsize=5.6, va="bottom")
    bx.set_yticks(range(n), [_e_label(r) for _, r in sub.iterrows()][::-1], fontsize=5.6)
    bx.set_xlim(-0.42, 0.22)
    bx.set_ylim(-0.6, n - 0.4)
    bx.set_xlabel("Δ (arm A − arm B), record-bootstrap 95% CI (B = 2000)")
    bx.set_title("(b) E1–E4 confirmatory contrasts (FAR unless noted)", loc="left")
    bx.grid(axis="y", visible=False)
    fig.text(0.01, 0.0, "Error bars: SD over seeds 42/123/456. (b) Holm-adjusted p within family; filled = H0 "
             "rejected, open = not rejected; arrows = one-sided intervals.", fontsize=6, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, FIGURES_9B[0])
    plt.close(fig)


def tab6(e) -> str:
    six = e["6models"]
    body = [" & & \\multicolumn{2}{c}{macro-AUROC} & \\multicolumn{2}{c}{clean-locked " + FT_TEX + "} & "
            "\\multicolumn{2}{c}{blind SQI-routed FAR} & \\multicolumn{2}{c}{oracle " + FO_TEX + "} & "
            "\\multicolumn{3}{c}{pathology sensitivity} \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-13}",
            "Model & Regime & as-rec. & $-$6 dB & as-rec. & $-$6 dB & as-rec. & $-$6 dB & as-rec. & $-$6 dB & "
            "as-rec. & $-$6 dB & routed \\\\", "\\midrule"]
    for reg in ("clean", "noise_aware"):
        for m in MODELS:
            c0 = one(six, model=m, regime=reg, condition="clean")
            c6 = one(six, model=m, regime=reg, condition="mixed_-6dB")
            cells = [pm(c0["auroc_macro_mean"], c0["auroc_macro_sd"]), pm(c6["auroc_macro_mean"], c6["auroc_macro_sd"]),
                     pm(c0["clean_locked_far_mean"], c0["clean_locked_far_sd"]),
                     pm(c6["clean_locked_far_mean"], c6["clean_locked_far_sd"])]
            if reg == "noise_aware":
                cells += [pm(c0["blind_routed_far_mean"], c0["blind_routed_far_sd"]),
                          pm(c6["blind_routed_far_mean"], c6["blind_routed_far_sd"])]
            else:
                cells += ["--", "--"]
            cells += [pm(c0["oracle_georgia_far_mean"], c0["oracle_georgia_far_sd"]),
                      pm(c6["oracle_georgia_far_mean"], c6["oracle_georgia_far_sd"]),
                      num(c0["clean_locked_sens_macro_mean"]), num(c6["clean_locked_sens_macro_mean"]),
                      num(c6["blind_routed_sens_macro_mean"]) if reg == "noise_aware" else "--"]
            body.append(f"{NAME[m]} & {'NA' if reg == 'noise_aware' else 'clean'} & " + " & ".join(cells) + " \\\\")
        if reg == "clean":
            body.append("\\midrule")
    coh = dict(zip(e["cohort"]["key"], e["cohort"]["value"]))
    cap = ("Prospective zero-shot external validation on Georgia G12EC (protocol locked and published before "
           f"download; $n = {int(float(coh['n_included']))}$ records; separate from the PTB-XL Fold-10 results in "
           "Tables~\\ref{tab:confirmatory}--\\ref{tab:posthoc}). Single models, mean $\\pm$ SD over seeds "
           "42/123/456. As-rec.\\ = as recorded (no added noise); $-$6 dB = mixed NSTDB test-partition noise. "
           "Clean-locked " + FT_TEX + ": stored Fold-9 clean thresholds. Blind SQI-routed: Fold-9 SNR-level "
           "thresholds selected by the reference-free SNR estimate (noise-aware runs only). Oracle " + FO_TEX +
           ": thresholds re-locked on Georgia itself (in-sample reference, not deployable). Pathology "
           "sensitivity = realised macro sensitivity over MI/STTC/CD/HYP (target 0.95) at the clean-locked "
           "thresholds, and at the blind-routed thresholds at $-$6 dB (routed). MI has only "
           f"{int(float(coh['n_pos_MI']))} positive records here, so MI sensitivity is very imprecise. "
           "NA = noise-aware training.")
    return _wrap(body, cap, "tab:georgia", "ll" + "c" * 11, size="\\tiny")


def main(argv=None) -> int:
    import argparse
    global FIGS, LATEX
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="write figures/ and latex/ under this directory instead (dry run)")
    a = ap.parse_args(argv)
    if a.out:
        FIGS, LATEX = Path(a.out) / "figures", Path(a.out) / "latex"
    d = load()
    plt = _style()
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(d, plt)
    LATEX.mkdir(parents=True, exist_ok=True)
    for name, f in zip(TEX, (tab1, tab2, tab3, tab4, tab5)):
        text = f(d)
        if re.search(r"\bnan\b|\binf\]", text, re.I):
            raise ValueError(f"{name}: non-finite token")
        (LATEX / f"{name}.tex").write_text(text, encoding="utf-8", newline="\n")
    for n in FIGURES:
        print(f"wrote results/figures/{n}.pdf/.png")
    for n in TEX:
        print(f"wrote results/tables/latex/{n}.tex")
    e = load_9b()        # Phase 9B.2 Georgia artifacts (separate cohort; skipped until its CSVs exist)
    if e is not None:
        fig6(e, plt)
        text = tab6(e)
        if re.search(r"\bnan\b|\binf\]", text, re.I):
            raise ValueError("tab6: non-finite token")
        (LATEX / f"{TEX_9B[0]}.tex").write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote results/figures/{FIGURES_9B[0]}.pdf/.png and results/tables/latex/{TEX_9B[0]}.tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())

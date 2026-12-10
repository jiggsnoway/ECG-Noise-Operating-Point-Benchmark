"""Phase 10.4: BSPC graphical abstract (3 panels, left to right), every number read from results/tables/.

Sources (read-only):
  results/tables/phase6_test_confirmatory.csv     Fold 10: F1.1 (-6 dB FAR), F1.2 (-6 dB AUROC), F3.* (NA - clean)
  results/tables/phase9b2_external_confirmatory.csv  Georgia: E2 (FAR, AUROC), E3 (routed - locked, -6 dB), E4
Writes submission_bspc/BSPC_Graphical_Abstract.{png,tiff,pdf}: 2656 x 1062 px at 300 DPI (5:2), no title banner.

    python scripts/generate_bspc_graphical_abstract.py [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT_DIR = ROOT / "submission_bspc"
W_PX, H_PX, DPI = 2656, 1062, 300
BLUE, ORANGE, GREY, DARK = "#1f6fb2", "#d9661f", "#8a8f98", "#222222"


def load_numbers() -> dict:
    f10 = pd.read_csv(TABLES / "phase6_test_confirmatory.csv").set_index("id")
    geo = pd.read_csv(TABLES / "phase9b2_external_confirmatory.csv").set_index("test_id")
    f3 = f10[f10.index.str.startswith("F3.")]
    e4 = geo[geo.family == "E4"]
    return {
        "f10_far": (f10.loc["F1.1", "a_mean"], f10.loc["F1.1", "b_mean"], f10.loc["F1.1", "delta"]),  # BiMamba, ResNet
        "f10_auc": (f10.loc["F1.2", "a_mean"], f10.loc["F1.2", "b_mean"]),
        "na_wins": int((f3.delta < 0).sum()), "na_total": len(f3),
        "geo_far": (geo.loc["E2_far", "a_mean"], geo.loc["E2_far", "b_mean"], geo.loc["E2_far", "delta"]),
        "geo_auc": (geo.loc["E2_auroc", "a_mean"], geo.loc["E2_auroc", "b_mean"]),
        "route": {"BiMamba-2": (geo.loc["E3_bimamba2", "b_mean"], geo.loc["E3_bimamba2", "a_mean"]),  # locked, routed
                  "TCN": (geo.loc["E3_tcn", "b_mean"], geo.loc["E3_tcn", "a_mean"])},
        "e4_ni": int(e4.reject_h0.astype(str).str.lower().eq("true").sum()), "e4_total": len(e4),
        "route_sens": (geo[geo.family == "E3"].sens_a_mean.min(), geo[geo.family == "E3"].sens_a_mean.max()),
        "n_georgia": 8064,
    }


def _check_cohort(n: int) -> None:
    coh = pd.read_csv(TABLES / "phase9b2_external_cohort.csv").set_index("key")["value"]
    assert int(float(coh["n_included"])) == n, "Georgia cohort size changed"


def f3(x: float) -> str:
    return f"{x:.3f}"


def draw(nums: dict) -> plt.Figure:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
    fig.patch.set_facecolor("white")

    # ---- panel 1: setup (schematic) ----------------------------------------------------------------------------
    ax1 = fig.add_axes([0.01, 0.04, 0.27, 0.92])
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    boxes = [(0.80, "Noisy 12-lead ECG\nPTB-XL + NSTDB, -6 to 24 dB", "#e8f1fa"),
             (0.50, "6 matched models\nResNet18-1D  TCN  Bi-LSTM\n1D-Trans.  S4D  BiMamba-2", "#f3f3f3"),
             (0.18, "Fixed clinical thresholds\n95% sensitivity, FAR$_{\\tau_{95}}$", "#fdf0e6")]
    for y, text, col in boxes:
        ax1.add_patch(FancyBboxPatch((0.04, y - 0.12), 0.92, 0.24, boxstyle="round,pad=0.01,rounding_size=0.04",
                                     fc=col, ec=GREY, lw=1.0))
        ax1.text(0.5, y, text, ha="center", va="center", fontsize=10.5, color=DARK, linespacing=1.25)
    for y0, y1 in ((0.68, 0.62), (0.38, 0.30)):
        ax1.add_patch(FancyArrowPatch((0.5, y0), (0.5, y1), arrowstyle="-|>", mutation_scale=12, color=GREY, lw=1.2))

    # ---- panel 2: PTB-XL Fold 10 mechanism ----------------------------------------------------------------------
    ax2 = fig.add_axes([0.37, 0.24, 0.25, 0.60])
    a_b, a_r = nums["f10_auc"]
    f_b, f_r, d = nums["f10_far"]
    x = [0, 1]
    ax2.bar([v - 0.18 for v in x], [a_r, f_r], width=0.34, color=BLUE, label="ResNet18-1D")
    ax2.bar([v + 0.18 for v in x], [a_b, f_b], width=0.34, color=ORANGE, label="BiMamba-2")
    for xv, (r, b) in zip(x, ((a_r, a_b), (f_r, f_b))):
        ax2.text(xv - 0.18, r + 0.015, f3(r), ha="center", va="bottom", fontsize=9)
        ax2.text(xv + 0.18, b + 0.015, f3(b), ha="center", va="bottom", fontsize=9)
    ax2.text(1.0, max(f_b, f_r) + 0.16, f"+{d:.3f} FAR", ha="center", fontsize=11, fontweight="bold", color=ORANGE)
    ax2.set_xticks(x, ["AUROC", "FAR$_{\\tau_{95}}$"], fontsize=10.5)
    ax2.set_ylim(0.0, 1.22)
    ax2.set_yticks([])
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)
    ax2.legend(loc="upper center", fontsize=9, frameon=False, ncol=2, bbox_to_anchor=(0.5, 1.04),
               handlelength=1.2, columnspacing=1.0)
    fig.text(0.495, 0.93, "PTB-XL Fold 10, -6 dB", ha="center", fontsize=12, fontweight="bold", color=DARK)
    fig.text(0.495, 0.08, f"Similar AUROC, more false positives.\nNoise-aware training lowered FAR in "
             f"{nums['na_wins']}/{nums['na_total']} models", ha="center", fontsize=9.5, color=DARK)

    # ---- panel 3: Georgia G12EC and blind SQI routing ------------------------------------------------------------
    ax3 = fig.add_axes([0.765, 0.24, 0.215, 0.56])
    labels = list(nums["route"])
    for i, name in enumerate(labels):
        locked, routed = nums["route"][name]
        y = len(labels) - 1 - i
        ax3.plot([routed, locked], [y, y], color=GREY, lw=2, zorder=1)
        ax3.scatter([locked], [y], s=60, color=ORANGE, zorder=2, label="clean-locked" if i == 0 else None)
        ax3.scatter([routed], [y], s=60, color=BLUE, zorder=2, label="SQI-routed" if i == 0 else None)
        ax3.text(locked + 0.012, y + 0.18, f3(locked), fontsize=9, ha="center")
        ax3.text(routed - 0.012, y + 0.18, f3(routed), fontsize=9, ha="center")
    ax3.set_yticks(range(len(labels)), labels[::-1], fontsize=10.5)
    ax3.set_ylim(-0.5, len(labels) - 0.4)
    ax3.set_xlim(0.60, 0.81)
    ax3.set_xticks([0.65, 0.70, 0.75, 0.80])
    ax3.tick_params(axis="x", labelsize=8.5)
    for s in ("top", "right"):
        ax3.spines[s].set_visible(False)
    ax3.legend(loc="upper center", fontsize=9, frameon=False, ncol=2, bbox_to_anchor=(0.45, 1.13),
               handletextpad=0.2, columnspacing=0.8, title="-6 dB FAR", title_fontsize=9)
    g_b, g_r, gd = nums["geo_far"]
    ga_b, ga_r = nums["geo_auc"]
    fig.text(0.845, 0.93, f"Georgia G12EC, n = {nums['n_georgia']:,}", ha="center", fontsize=12, fontweight="bold",
             color=DARK)
    s_lo, s_hi = nums["route_sens"]
    fig.text(0.845, 0.08, f"AUROC {f3(ga_b)} vs {f3(ga_r)}, FAR +{gd:.3f}.\nRouted sensitivity: "
             f"{f3(s_lo)}-{f3(s_hi)}", ha="center", fontsize=9.5, color=DARK)

    for x0, x1 in ((0.285, 0.335), (0.645, 0.695)):
        fig.add_artist(FancyArrowPatch((x0, 0.52), (x1, 0.52), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=18, color=GREY, lw=1.8))
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    nums = load_numbers()
    _check_cohort(nums["n_georgia"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig = draw(nums)
    png, tif, pdf = (args.out_dir / f"BSPC_Graphical_Abstract.{e}" for e in ("png", "tiff", "pdf"))
    fig.savefig(png, dpi=DPI, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    from PIL import Image
    with Image.open(png) as im:
        im = im.convert("RGB")
        assert im.size == (W_PX, H_PX), im.size
        im.save(png, dpi=(DPI, DPI))
        im.save(tif, dpi=(DPI, DPI), compression="tiff_lzw")
    for p in (png, tif, pdf):
        print(f"wrote {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

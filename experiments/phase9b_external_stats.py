"""Phase 9B.2 statistics (D-64, approved 2026-12-09): E1-E4 confirmatory contrasts and secondary tables on Georgia.

Reads ONLY the saved outputs of experiments/eval_external_georgia.py (never builds a dataset, never runs a model):
  <in>/external_metrics.json   dataset tag, cohort report, protocol-lock digests
  <in>/cohort.npz              y (primary labels), y_broad (R5), in_primary mask, blind SNR per condition
  <in>/preds/<run>.npz         probs__<cond>, thr_clean (stored Fold-9 clean-locked thresholds),
                               thr_routed__<cond> (per-ECG blind-routed thresholds, noise-aware runs only)

Confirmatory families (17 tests; alpha 0.05; Holm-Bonferroni within each family):
  E1 (6)  NA - clean-trained clean-locked FAR at -6 dB, each architecture; one-sided, H1: delta < 0.
  E2 (2)  BiMamba-2 NA - ResNet18-1D NA at -6 dB: clean-locked FAR and macro AUROC (5 classes); two-sided.
  E3 (3)  blind-routed - clean-locked FAR at -6 dB, same runs, for BiMamba-2 / TCN / ResNet18-1D NA; two-sided;
          reported with the realised macro pathology sensitivity of both policies and its paired delta.
  E4 (6)  blind-routed - clean-locked FAR on clean (as-recorded) Georgia, each NA architecture; non-inferiority
          margin +0.02: H0 delta >= 0.02, H1 delta < 0.02 (one-sided 95% upper bound < 0.02).
Bootstrap: B = 2000 record-level resamples with a fixed seed (G12EC headers carry no patient identifier, so
  within-patient correlation is ignored: caveat). Seed-averaged paired contrasts: within a replicate the per-seed
  metric is computed on the same resampled records for every run and averaged over seeds 42/123/456 (single-model
  deployment, no ensembling). FAR = macro over MI/STTC/CD/HYP at fixed thresholds.
p-values (as in src/evaluation/phase6.py): one-sided p = (#{rep >= m} + 1) / (B + 1) with m = 0 (E1) or the margin
  (E4); two-sided p = min(1, 2 * min(left, right)).
Secondary / descriptive (point estimates, mean ± SD over seeds): clean-locked vs blind-routed vs Georgia oracle
  FAR@95% (iso-sensitivity, re-locked on Georgia itself) at clean / 0 / -6 dB for the 6 NA models with per-class
  sensitivity; prevalences; calibration intercept alpha, slope beta, ECE and mean P; R5 broad-STTC summary.
Outputs: results/tables/phase9b2_external_{confirmatory,summary,sensitivity}.{csv,md}, written there ONLY for real
  Georgia outputs (dataset georgia_g12ec, official tables re-verified); anything else must use --out elsewhere.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ptbxl import SUPERCLASSES  # noqa: E402
from src.evaluation.phase6 import holm, patient_weights, w_auroc  # noqa: E402

IN_DIR = ROOT / "results" / "external" / "georgia"
TABLES = ROOT / "results" / "tables"
MODELS = ("resnet1d18", "bilstm", "tcn", "transformer1d", "s4d", "bimamba2")
DISPLAY = {"resnet1d18": "ResNet18-1D", "bilstm": "BiLSTM", "tcn": "TCN", "transformer1d": "Transformer-1D",
           "s4d": "S4D", "bimamba2": "BiMamba-2"}
SEEDS = (42, 123, 456)
CONDS = ("clean", "mixed_+0dB", "mixed_-6dB")
COND_LABEL = {"clean": "Clean", "mixed_+0dB": "0 dB", "mixed_-6dB": "-6 dB"}
PATH_IDX = [j for j, c in enumerate(SUPERCLASSES) if c != "NORM"]
N_BOOT_9B = 2000
BOOT_SEED_9B = 20261209
ALPHA = 0.05
NI_MARGIN = 0.02
E3_MODELS = ("bimamba2", "tcn", "resnet1d18")
FAMILY_SIZES = {"E1": 6, "E2": 2, "E3": 3, "E4": 6}


# ------------------------------------------------------------------------------------------- inputs
def run_name(model: str, regime: str, seed: int) -> str:
    return f"final_{model}_{regime}_bce_s{seed}"


def load_inputs(in_dir: Path) -> tuple[dict, dict, dict]:
    info = json.loads((in_dir / "external_metrics.json").read_text(encoding="utf-8"))
    c = np.load(in_dir / "cohort.npz", allow_pickle=False)
    cohort = {k: c[k] for k in c.files}
    runs = {}
    for m in MODELS:
        for r in ("clean", "noise_aware"):
            for s in SEEDS:
                f = in_dir / "preds" / f"{run_name(m, r, s)}.npz"
                if not f.exists():
                    raise FileNotFoundError(f"missing predictions {f}")
                z = np.load(f, allow_pickle=False)
                runs[(m, r, s)] = {k: z[k] for k in z.files}
    return info, cohort, runs


# ------------------------------------------------------------------------------------------- metrics
def far_sens_reps(y: np.ndarray, p: np.ndarray, thr: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Macro pathology FAR and sensitivity for every weight row of W (R, n). thr: (5,) or per-ECG (n, 5)."""
    yb = np.asarray(y).astype(bool)
    pred = np.asarray(p, dtype=np.float64) >= np.broadcast_to(np.asarray(thr, dtype=np.float64), p.shape)
    Wf = np.asarray(W, dtype=np.float64)
    fp, neg = Wf @ (pred & ~yb), Wf @ (~yb)
    tp, pos = Wf @ (pred & yb), Wf @ yb
    with np.errstate(invalid="ignore", divide="ignore"):
        far = (fp / neg)[:, PATH_IDX].mean(axis=1)
        sens = (tp / pos)[:, PATH_IDX].mean(axis=1)
    return far, sens


def auroc_reps(y: np.ndarray, p: np.ndarray, W: np.ndarray) -> np.ndarray:
    return np.array([np.nanmean([w_auroc(y[:, j], p[:, j], w) for j in range(y.shape[1])]) for w in W])


def endpoint_reps(run: dict, y: np.ndarray, mask: np.ndarray, metric: str, cond: str, policy: str,
                  W: np.ndarray) -> np.ndarray:
    """(1 + B,) values; row 0 is the point estimate (all-ones weights)."""
    Wall = np.vstack([np.ones((1, W.shape[1])), W])
    p = run[f"probs__{cond}"][mask].astype(np.float64)
    if metric == "auroc":
        return auroc_reps(y, p, Wall)
    thr = run["thr_clean"] if policy == "clean_locked" else run[f"thr_routed__{cond}"][mask]
    far, sens = far_sens_reps(y, p, thr, Wall)
    return far if metric == "far" else sens


# ------------------------------------------------------------------------------------------- contrasts
def seed_avg(runs: dict, model: str, regime: str, y, mask, metric, cond, policy, W) -> tuple[np.ndarray, np.ndarray]:
    per_seed = np.stack([endpoint_reps(runs[(model, regime, s)], y, mask, metric, cond, policy, W) for s in SEEDS])
    return per_seed[:, 0], per_seed.mean(axis=0)[1:]


def contrast(a_pts, a_reps, b_pts, b_reps, test: str, margin: float = 0.0) -> dict:
    reps = a_reps - b_reps
    ok = reps[np.isfinite(reps)]
    nb = len(ok)
    delta = float(np.mean(a_pts) - np.mean(b_pts))
    if test == "one_sided_less":                  # H1: delta < margin (E1: margin 0; E4: NI margin)
        p = (np.sum(ok >= margin) + 1) / (nb + 1)
        lo, hi = float("-inf"), float(np.percentile(ok, 100 * (1 - ALPHA)))
    elif test == "two_sided":
        p = min(1.0, 2 * min((np.sum(ok <= 0) + 1) / (nb + 1), (np.sum(ok >= 0) + 1) / (nb + 1)))
        lo, hi = float(np.percentile(ok, 100 * ALPHA / 2)), float(np.percentile(ok, 100 * (1 - ALPHA / 2)))
    else:
        raise ValueError(test)
    return {"a_mean": float(np.mean(a_pts)), "a_sd": float(np.std(a_pts, ddof=1)), "b_mean": float(np.mean(b_pts)),
            "b_sd": float(np.std(b_pts, ddof=1)), "delta": delta, "ci_lo": lo, "ci_hi": hi, "p_raw": float(p),
            "n_boot_valid": int(nb), "test": test, "margin": margin}


def confirmatory(cohort: dict, runs: dict, n_boot: int = N_BOOT_9B, seed: int = BOOT_SEED_9B) -> pd.DataFrame:
    mask = cohort["in_primary"].astype(bool)
    y = cohort["y"][mask].astype(int)
    W = patient_weights(np.arange(int(mask.sum())), n_boot, seed)          # record-level resampling
    rows = []

    def add(fam, tid, desc, model, a, b, test, margin=0.0, extra=None):
        rows.append({"family": fam, "test_id": tid, "description": desc, "architecture": DISPLAY.get(model, model),
                     **contrast(*a, *b, test, margin), **(extra or {})})
    for m in MODELS:
        add("E1", f"E1_{m}", "NA - clean-trained, clean-locked FAR, -6 dB", m,
            seed_avg(runs, m, "noise_aware", y, mask, "far", "mixed_-6dB", "clean_locked", W),
            seed_avg(runs, m, "clean", y, mask, "far", "mixed_-6dB", "clean_locked", W), "one_sided_less")
    for metric in ("far", "auroc"):
        add("E2", f"E2_{metric}", f"BiMamba-2 NA - ResNet18-1D NA, {'clean-locked FAR' if metric == 'far' else 'macro AUROC'}, -6 dB",
            "bimamba2 vs resnet1d18",
            seed_avg(runs, "bimamba2", "noise_aware", y, mask, metric, "mixed_-6dB", "clean_locked", W),
            seed_avg(runs, "resnet1d18", "noise_aware", y, mask, metric, "mixed_-6dB", "clean_locked", W), "two_sided")
    for m in E3_MODELS:
        sa = seed_avg(runs, m, "noise_aware", y, mask, "sens", "mixed_-6dB", "blind_routed", W)
        sb = seed_avg(runs, m, "noise_aware", y, mask, "sens", "mixed_-6dB", "clean_locked", W)
        ds = sa[1] - sb[1]
        add("E3", f"E3_{m}", "NA: blind-routed - clean-locked FAR, -6 dB", m,
            seed_avg(runs, m, "noise_aware", y, mask, "far", "mixed_-6dB", "blind_routed", W),
            seed_avg(runs, m, "noise_aware", y, mask, "far", "mixed_-6dB", "clean_locked", W), "two_sided",
            extra={"sens_a_mean": float(sa[0].mean()), "sens_b_mean": float(sb[0].mean()),
                   "delta_sens": float(sa[0].mean() - sb[0].mean()),
                   "delta_sens_ci_lo": float(np.nanpercentile(ds, 2.5)),
                   "delta_sens_ci_hi": float(np.nanpercentile(ds, 97.5))})
    for m in MODELS:
        add("E4", f"E4_{m}", f"NA: blind-routed - clean-locked FAR, clean as-recorded (NI margin +{NI_MARGIN})", m,
            seed_avg(runs, m, "noise_aware", y, mask, "far", "clean", "blind_routed", W),
            seed_avg(runs, m, "noise_aware", y, mask, "far", "clean", "clean_locked", W), "one_sided_less",
            margin=NI_MARGIN)
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    for fam, n in FAMILY_SIZES.items():
        idx = df.index[df.family == fam]
        assert len(idx) == n, (fam, len(idx))
        df.loc[idx, "p_holm"] = holm(df.loc[idx, "p_raw"].values)
    df["reject_h0"] = df["p_holm"] < ALPHA
    df["n_boot"], df["boot_seed"], df["bootstrap_unit"] = n_boot, seed, "record (no patient id in G12EC)"
    return df


# ------------------------------------------------------------------------------------------- secondary
def summary_table(cohort: dict, runs: dict, labels: str = "y", mask_key: str | None = "in_primary") -> pd.DataFrame:
    from src.evaluation.metrics import calibration_intercept, calibration_slope, ece
    from src.evaluation.thresholding import lock_thresholds
    from src.sqi.routing import rates
    mask = cohort[mask_key].astype(bool) if mask_key else np.ones(len(cohort[labels]), bool)
    y = cohort[labels][mask].astype(int)
    prev = {f"prev_{c}": float(y[:, j].mean()) for j, c in enumerate(SUPERCLASSES)}
    rows = []
    for m in MODELS:
        for cond in CONDS:
            for s in SEEDS:
                r = runs[(m, "noise_aware", s)]
                p = r[f"probs__{cond}"][mask].astype(np.float64)
                orc = lock_thresholds(y, p)
                pols = {"clean_locked": r["thr_clean"], "blind_routed": r[f"thr_routed__{cond}"][mask],
                        "oracle_georgia": np.array([orc[c] for c in SUPERCLASSES])}
                row = {"model": m, "architecture": DISPLAY[m], "condition": cond, "seed": s, "n": int(len(y)), **prev}
                for pol, thr in pols.items():
                    rr = rates(y, p, thr)
                    row[f"{pol}_far"] = rr["far"]
                    row[f"{pol}_sens_macro"] = rr["sens_path_macro"]
                    row.update({f"{pol}_sens_{c}": rr[f"sens_{c}"] for c in SUPERCLASSES})
                row["auroc_macro"] = float(np.nanmean([w_auroc(y[:, j], p[:, j], np.ones(len(y)))
                                                       for j in range(5)]))
                row["cal_alpha_macro"] = float(np.nanmean([calibration_intercept(y[:, j], p[:, j]) for j in range(5)]))
                row["cal_beta_macro"] = float(np.nanmean([calibration_slope(y[:, j], p[:, j]) for j in range(5)]))
                row["ece_macro"] = float(np.nanmean([ece(y[:, j], p[:, j]) for j in range(5)]))
                row.update({f"mean_p_{c}": float(p[:, j].mean()) for j, c in enumerate(SUPERCLASSES)})
                rows.append(row)
    per_seed = pd.DataFrame(rows)
    num = [c for c in per_seed.columns if c not in ("model", "architecture", "condition", "seed")]
    g = per_seed.groupby(["model", "architecture", "condition"], sort=False)[num]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).reset_index()
    return out


# ------------------------------------------------------------------------------------------- writing
def _fmt(v, nd=3):
    return "nan" if not np.isfinite(v) else (f"{v:.{nd}f}" if abs(v) >= 1e-3 or v == 0 else f"{v:.1e}")


def write_tables(conf: pd.DataFrame, summ: pd.DataFrame, sens: pd.DataFrame, info: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    conf.to_csv(out / "phase9b2_external_confirmatory.csv", index=False, float_format="%.6f")
    summ.to_csv(out / "phase9b2_external_summary.csv", index=False, float_format="%.6f")
    sens.to_csv(out / "phase9b2_external_sensitivity.csv", index=False, float_format="%.6f")
    md = [f"# Phase 9B.2 confirmatory contrasts on {info['dataset']} (D-64)", "",
          f"B = {int(conf.n_boot.iloc[0])} record-level bootstrap resamples (seed {int(conf.boot_seed.iloc[0])}), "
          "seed-averaged paired contrasts, Holm within family, alpha 0.05. G12EC has no patient identifier: CIs "
          "ignore within-patient correlation. Cohort: " + json.dumps(info.get("cohort", {})), "",
          "| Test | Contrast | Arch | A mean ± SD | B mean ± SD | Delta | CI | p raw | p Holm | Reject H0 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in conf.iterrows():
        ci = (f"(-inf, {_fmt(r.ci_hi)}]" if r.test == "one_sided_less" else f"[{_fmt(r.ci_lo)}, {_fmt(r.ci_hi)}]")
        md.append(f"| {r.test_id} | {r.description} | {r.architecture} | {_fmt(r.a_mean)} ± {_fmt(r.a_sd)} | "
                  f"{_fmt(r.b_mean)} ± {_fmt(r.b_sd)} | {r.delta:+.3f} | {ci} | {_fmt(r.p_raw, 4)} | "
                  f"{_fmt(r.p_holm, 4)} | {'yes' if r.reject_h0 else 'no'} |")
    e3 = conf[conf.family == "E3"]
    md += ["", "E3 realised macro pathology sensitivity (blind-routed vs clean-locked, paired delta, 95% CI):", ""]
    for _, r in e3.iterrows():
        md.append(f"- {r.architecture}: {r.sens_a_mean:.3f} vs {r.sens_b_mean:.3f}, delta {r.delta_sens:+.3f} "
                  f"[{r.delta_sens_ci_lo:+.3f}, {r.delta_sens_ci_hi:+.3f}]")
    (out / "phase9b2_external_confirmatory.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for df, name, title in ((summ, "summary", "primary map"), (sens, "sensitivity", "R5 broad-STTC map")):
        lines = [f"# Phase 9B.2 secondary summary on {info['dataset']} ({title}; noise-aware models, mean ± SD over "
                 "3 seeds)", "",
                 "| Arch | Cond | Clean-locked FAR | Sens | Blind-routed FAR | Sens | Oracle FAR@95% | AUROC | alpha | "
                 "beta | ECE |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in df.iterrows():
            lines.append(
                f"| {r.architecture} | {COND_LABEL[r.condition]} | {_fmt(r.clean_locked_far_mean)} ± "
                f"{_fmt(r.clean_locked_far_sd)} | {_fmt(r.clean_locked_sens_macro_mean)} | "
                f"{_fmt(r.blind_routed_far_mean)} ± {_fmt(r.blind_routed_far_sd)} | "
                f"{_fmt(r.blind_routed_sens_macro_mean)} | {_fmt(r.oracle_georgia_far_mean)} | "
                f"{_fmt(r.auroc_macro_mean)} | {_fmt(r.cal_alpha_macro_mean)} | {_fmt(r.cal_beta_macro_mean)} | "
                f"{_fmt(r.ece_macro_mean)} |")
        r0 = df.iloc[0]
        lines += ["", "Prevalence: " + ", ".join(f"{c} {r0[f'prev_{c}_mean']:.3f}" for c in SUPERCLASSES)
                  + f" (n = {int(r0.n_mean)}). Per-class sensitivity and mean P are in the CSV."]
        (out / f"phase9b2_external_{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in-dir", type=Path, default=IN_DIR)
    ap.add_argument("--out", type=Path, default=TABLES)
    ap.add_argument("--n-boot", type=int, default=N_BOOT_9B)
    a = ap.parse_args(argv)
    info, cohort, runs = load_inputs(a.in_dir)
    real = info.get("dataset") == "georgia_g12ec"
    if a.out.resolve() == TABLES.resolve() or TABLES.resolve() in a.out.resolve().parents:
        if not real:
            raise SystemExit("non-Georgia (synthetic) outputs must not be written to results/tables")
        if a.n_boot != N_BOOT_9B:
            raise SystemExit(f"confirmatory tables require B = {N_BOOT_9B}")
    if real:
        from experiments.eval_external_georgia import load_map, verify_official_tables
        locked = verify_official_tables(load_map())
        if info.get("locks", {}).get("official_tables") != locked:
            raise SystemExit("official-table digests in external_metrics.json differ from the locked tables")
    conf = confirmatory(cohort, runs, a.n_boot)
    summ = summary_table(cohort, runs)
    sens = summary_table(cohort, runs, labels="y_broad", mask_key=None)
    write_tables(conf, summ, sens, info, a.out)
    print(conf[["test_id", "delta", "p_raw", "p_holm", "reject_h0"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

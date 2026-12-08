"""Phase 7B.2 EXPLORATORY post-hoc mechanism check (D-62). Fit on Fold 9, evaluate on Fold 10. Read-only.

Inputs: the EXISTING results/runs/<arm>_s{42,123,456}/{val_preds.npz, test_preds.npz, thresholds_fold9.json}
(Fold-10 predictions written once by the Phase 6B unlock). No training, no inference, no Fold-10 dataset, no write
under results/runs/. Nothing here changes a Phase 6 confirmatory table or verdict: every row is labelled EXPLORATORY.

(A) Out-of-sample SNR-matched thresholding, 6 core noise-aware arms (final_<model>_noise_aware_bce):
    per-class 95 %-sensitivity thresholds fitted on Fold 9 at ONE SNR level (mixed -6 dB, mixed 0 dB; same rule as
    the locked policies, src.evaluation.thresholding.lock_thresholds), frozen, then applied to Fold 10 at the
    matching SNR (new patients AND the disjoint NSTDB test-partition noise). Policies compared on Fold 10:
      clean_fold9          frozen Phase 2 policy (stored thresholds_fold9.json)
      mixed_snr_fold9      frozen Phase 2 policy (stored)
      snr_matched_fold9    Fold-9 thresholds fitted at the evaluated SNR (out of sample)
      oracle_fold10        thresholds re-locked on the evaluated Fold-10 condition itself (in sample, not deployable)
    Metrics: macro FAR@95 (MI/STTC/CD/HYP), per-class sensitivity (5 classes) and pathology-macro sensitivity
    (MI/STTC/CD/HYP, the same definition as phase6_test_diag_oracle's sens_macro). gap = policy FAR - oracle FAR.
(B) Post-hoc Fold-9 recalibration, 6 core noise-aware + 3 fa_asymmetric arms:
    per class, on z = logit(clip(p, 1e-6)) (src.evaluation.metrics.safe_logit):
      temperature   p' = sigmoid(z / T), 1 parameter
      platt         p' = sigmoid(a z + b), 2 parameters
    fitted by maximum likelihood on Fold 9 (fit source clean, or mixed_snr), evaluated on Fold 10 clean and mixed
    -6 dB: calibration intercept alpha, slope beta, ECE (15 bins), mean P and prevalence (macro = mean of the 5
    classes, as in phase6_test_diag_calibration). 'none' = uncalibrated (reproduces the diagnostics table).
    FAR invariance: thresholds re-locked on the recalibrated Fold-9 probabilities (clean_fold9 and mixed_snr_fold9
    rules) give a Fold-10 macro FAR that is compared with the uncalibrated frozen-policy FAR; a strictly monotone
    per-class map cannot change it (part B_invariance reports the max absolute difference).
Output: results/tables/phase7_test_posthoc_exploratory.{csv,md} (long format: part, arm, condition, policy,
fit_source, metric, cls, mean, sd, n_seeds). LaTeX supplement tab5 is produced from the CSV by
experiments/generate_phase7_artifacts.py.
Usage: python -m experiments.phase7_posthoc_check
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ptbxl import SUPERCLASSES  # noqa: E402
from src.evaluation.metrics import calibration_intercept, calibration_slope, ece, fpr_sens_at, safe_logit  # noqa: E402
from src.evaluation.phase6_plan import MODELS, SEEDS  # noqa: E402
from src.evaluation.thresholding import lock_thresholds  # noqa: E402

RUNS = ROOT / "results" / "runs"
TABLES = ROOT / "results" / "tables"
PATH = [c for c in SUPERCLASSES if c != "NORM"]
A_CONDS = ("mixed_-6dB", "mixed_+0dB")
B_CONDS = ("clean", "mixed_-6dB")
B_FIT = ("clean", "mixed_snr")
FA_MODELS = ("resnet1d18", "tcn", "bimamba2")
A_POLICIES = ("clean_fold9", "mixed_snr_fold9", "snr_matched_fold9", "oracle_fold10")
METHODS = ("none", "temperature", "platt")


def core_arm(m: str) -> str:
    return f"final_{m}_noise_aware_bce"


def fa_arm(m: str) -> str:
    return f"ablation_{m}_noise_aware_fa"


def load_run(arm: str, seed: int, runs_root: Path = RUNS):
    from src.utils.run_io import load_val_preds
    d = runs_root / f"{arm}_s{seed}"
    val, test = load_val_preds(d, "val_preds.npz"), load_val_preds(d, "test_preds.npz")
    with open(d / "thresholds_fold9.json", "r", encoding="utf-8") as fh:
        thr = json.load(fh)
    return val, test, thr


def far_sens(y: np.ndarray, p: np.ndarray, t: dict) -> dict:
    out = {}
    for j, c in enumerate(SUPERCLASSES):
        out[c] = fpr_sens_at(y[:, j].astype(int), p[:, j], t[c])
    return {"far95": float(np.mean([out[c][0] for c in PATH])),
            "sens_path_macro": float(np.mean([out[c][1] for c in PATH])),
            **{f"sens_{c}": out[c][1] for c in SUPERCLASSES}}


# ------------------------------------------------------------------------------------------------ (A)
def part_a(runs_root: Path = RUNS) -> list[dict]:
    acc = {}
    for m in MODELS:
        arm = core_arm(m)
        for s in SEEDS:
            val, test, thr = load_run(arm, s, runs_root)
            y9, y10 = val["targets"], test["targets"]
            # sanity: the stored clean_fold9 thresholds are exactly the same rule on Fold-9 clean
            re = lock_thresholds(y9, val["preds"]["clean"]["probs"])
            assert all(abs(re[c] - thr["clean_fold9"]["thresholds"][c]) < 1e-9 for c in SUPERCLASSES), (arm, s)
            for cond in A_CONDS:
                p10 = test["preds"][cond]["probs"]
                pols = {"clean_fold9": thr["clean_fold9"]["thresholds"],
                        "mixed_snr_fold9": thr["mixed_snr_fold9"]["thresholds"],
                        "snr_matched_fold9": lock_thresholds(y9, val["preds"][cond]["probs"]),
                        "oracle_fold10": lock_thresholds(y10, p10)}
                for pol, t in pols.items():
                    for k, v in far_sens(y10, p10, t).items():
                        acc.setdefault((arm, cond, pol, k), []).append(v)
    rows = []
    for (arm, cond, pol, k), v in acc.items():
        v = np.asarray(v, dtype=np.float64)
        rows.append({"part": "A", "arm": arm, "condition": cond, "policy": pol, "fit_source": "",
                     "metric": k if k.startswith("far") or k == "sens_path_macro" else "sens",
                     "cls": k[5:] if k.startswith("sens_") and k != "sens_path_macro" else "macro",
                     "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "n_seeds": len(v)})
    # gap to the oracle (seed-mean FAR difference)
    df = pd.DataFrame(rows)
    far = df[df.metric == "far95"].set_index(["arm", "condition", "policy"])["mean"]
    for (arm, cond, pol), v in far.items():
        if pol != "oracle_fold10":
            rows.append({"part": "A", "arm": arm, "condition": cond, "policy": pol, "fit_source": "",
                         "metric": "far95_gap_to_oracle", "cls": "macro",
                         "mean": float(v - far[(arm, cond, "oracle_fold10")]), "sd": float("nan"), "n_seeds": 3})
    return rows


# ------------------------------------------------------------------------------------------------ (B)
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _nll(y, logits):
    # numerically stable binary cross-entropy on logits
    return float(np.mean(np.logaddexp(0.0, logits) - y * logits))


def fit_temperature(y: np.ndarray, z: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda lt: _nll(y, z / np.exp(lt)), bounds=(-5.0, 5.0), method="bounded",
                        options={"xatol": 1e-10})
    return float(np.exp(r.x))


def fit_platt(y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    from scipy.optimize import minimize

    def f(w):
        lg = w[0] * z + w[1]
        p = _sigmoid(lg)
        g = p - y
        return _nll(y, lg), np.array([np.mean(g * z), np.mean(g)])

    r = minimize(f, x0=np.array([1.0, 0.0]), jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 500})
    return float(r.x[0]), float(r.x[1])


def calibrators(y9: np.ndarray, p9: np.ndarray) -> dict:
    """Per-class maps fitted on Fold 9: {method: callable(p) -> p'} acting column-wise."""
    z9 = safe_logit(p9)
    T = [fit_temperature(y9[:, j].astype(float), z9[:, j]) for j in range(len(SUPERCLASSES))]
    P = [fit_platt(y9[:, j].astype(float), z9[:, j]) for j in range(len(SUPERCLASSES))]

    def temp(p):
        z = safe_logit(p)
        return np.column_stack([_sigmoid(z[:, j] / T[j]) for j in range(len(T))])

    def platt(p):
        z = safe_logit(p)
        return np.column_stack([_sigmoid(P[j][0] * z[:, j] + P[j][1]) for j in range(len(P))])

    return {"none": lambda p: np.asarray(p, dtype=np.float64), "temperature": temp, "platt": platt,
            "_params": {"T": T, "platt": P}}


def part_b(runs_root: Path = RUNS) -> list[dict]:
    arms = [core_arm(m) for m in MODELS] + [fa_arm(m) for m in FA_MODELS]
    acc, inv, par = {}, {}, {}
    for arm in arms:
        for s in SEEDS:
            val, test, thr = load_run(arm, s, runs_root)
            y9, y10 = val["targets"], test["targets"]
            for src in B_FIT:
                cal = calibrators(y9, val["preds"][src]["probs"])
                par.setdefault((arm, src), []).append(cal["_params"])
                for meth in METHODS:
                    f = cal[meth]
                    for cond in B_CONDS:
                        q = f(test["preds"][cond]["probs"])
                        per = []
                        for j, c in enumerate(SUPERCLASSES):
                            yj = y10[:, j].astype(int)
                            per.append((calibration_intercept(yj, q[:, j]), calibration_slope(yj, q[:, j]),
                                        ece(yj, q[:, j]), float(q[:, j].mean()), float(yj.mean())))
                        per = np.array(per)
                        for k, name in enumerate(("cal_intercept", "cal_slope", "ece", "mean_prob", "prevalence")):
                            acc.setdefault((arm, cond, meth, src, name), []).append(float(per[:, k].mean()))
                    if meth == "none":
                        continue
                    # FAR invariance under the two frozen threshold rules, re-locked on recalibrated Fold 9
                    for rule, src9 in (("clean_fold9", "clean"), ("mixed_snr_fold9", "mixed_snr")):
                        t_new = lock_thresholds(y9, f(val["preds"][src9]["probs"]))
                        for cond in B_CONDS:
                            p10 = test["preds"][cond]["probs"]
                            base = far_sens(y10, p10, thr[rule]["thresholds"])["far95"]
                            new = far_sens(y10, f(p10), t_new)["far95"]
                            key = (arm, cond, meth, src)
                            inv[key] = max(inv.get(key, 0.0), abs(new - base))
    rows = []
    for (arm, cond, meth, src, name), v in acc.items():
        v = np.asarray(v, dtype=np.float64)
        rows.append({"part": "B", "arm": arm, "condition": cond, "policy": meth, "fit_source": src, "metric": name,
                     "cls": "macro", "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "n_seeds": len(v)})
    for (arm, cond, meth, src), v in inv.items():
        rows.append({"part": "B_invariance", "arm": arm, "condition": cond, "policy": meth, "fit_source": src,
                     "metric": "far95_abs_change_max", "cls": "macro", "mean": float(v), "sd": float("nan"),
                     "n_seeds": 3})
    for (arm, src), ps in par.items():
        T = np.array([p["T"] for p in ps])                     # seeds x classes
        a = np.array([[q[0] for q in p["platt"]] for p in ps])
        b = np.array([[q[1] for q in p["platt"]] for p in ps])
        for name, arr in (("temperature_T", T), ("platt_a", a), ("platt_b", b)):
            rows.append({"part": "B_params", "arm": arm, "condition": "fold9_" + src, "policy": name.split("_")[0],
                         "fit_source": src, "metric": name, "cls": "macro", "mean": float(arr.mean()),
                         "sd": float(arr.mean(axis=1).std(ddof=1)), "n_seeds": len(arr)})
            for j, c in enumerate(SUPERCLASSES):
                rows.append({"part": "B_params", "arm": arm, "condition": "fold9_" + src,
                             "policy": name.split("_")[0], "fit_source": src, "metric": name, "cls": c,
                             "mean": float(arr[:, j].mean()), "sd": float(arr[:, j].std(ddof=1)),
                             "n_seeds": len(arr)})
    return rows


# ------------------------------------------------------------------------------------------------ output
NAME = {"resnet1d18": "ResNet18-1D", "tcn": "TCN", "transformer1d": "1D-Transformer", "bilstm": "Bi-LSTM",
        "s4d": "S4D", "bimamba2": "BiMamba-2"}


def label(arm: str) -> str:
    for m in MODELS:
        if f"_{m}_" in arm:
            return NAME[m] + (" FA" if arm.endswith("_fa") else "")
    return arm


def get(df, **kw) -> pd.Series:
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    r = df[m]
    assert len(r) == 1, (kw, len(r))
    return r.iloc[0]


def to_md(df: pd.DataFrame) -> str:
    out = ["# Phase 7B EXPLORATORY post-hoc mechanism check (Fold 9 fit → Fold 10 evaluate; D-62)", "",
           "**Exploratory, post hoc, not preregistered.** Read-only over stored val_preds.npz / test_preds.npz (no "
           "inference). Does not alter any D-60 confirmatory result. Mean ± SD over seeds 42/123/456.", ""]
    for cond in A_CONDS:
        out += [f"## (A) Threshold policies on Fold 10 at {cond} (noise-aware models)", "",
                "| Model | FAR clean_fold9 | FAR mixed_snr_fold9 | FAR SNR-matched Fold 9 | FAR oracle Fold 10 | "
                "gap clean→oracle | gap SNR-matched→oracle | sens (path. macro), SNR-matched | "
                "sens NORM / MI / STTC / CD / HYP, SNR-matched |", "|---|---|---|---|---|---|---|---|---|"]
        a = df[(df.part == "A") & (df.condition == cond)]
        for m in MODELS:
            arm = core_arm(m)
            f = {p: get(a, arm=arm, policy=p, metric="far95") for p in A_POLICIES}
            g = {p: get(a, arm=arm, policy=p, metric="far95_gap_to_oracle")["mean"]
                 for p in ("clean_fold9", "snr_matched_fold9")}
            sm = get(a, arm=arm, policy="snr_matched_fold9", metric="sens_path_macro")
            cls = " / ".join(f"{get(a, arm=arm, policy='snr_matched_fold9', metric='sens', cls=c)['mean']:.3f}"
                             for c in SUPERCLASSES)
            out.append(f"| {NAME[m]} | " + " | ".join(f"{f[p]['mean']:.3f} ± {f[p]['sd']:.3f}" for p in A_POLICIES)
                       + f" | {g['clean_fold9']:+.3f} | {g['snr_matched_fold9']:+.3f} | {sm['mean']:.3f} ± "
                         f"{sm['sd']:.3f} | {cls} |")
        out.append("")
    b = df[df.part == "B"]
    inv = df[df.part == "B_invariance"]
    for src in B_FIT:
        out += [f"## (B) Recalibration fitted on Fold 9 {src}, evaluated on Fold 10 (macro over 5 classes)", "",
                "| Arm | Fold-10 condition | method | α | β | ECE | mean P | prevalence |",
                "|---|---|---|---|---|---|---|---|"]
        for arm in [core_arm(m) for m in MODELS] + [fa_arm(m) for m in FA_MODELS]:
            for cond in B_CONDS:
                for meth in METHODS:
                    r = {k: get(b, arm=arm, condition=cond, policy=meth, fit_source=src, metric=k)
                         for k in ("cal_intercept", "cal_slope", "ece", "mean_prob", "prevalence")}
                    out.append(f"| {label(arm)} | {cond} | {meth} | {r['cal_intercept']['mean']:+.3f} | "
                               f"{r['cal_slope']['mean']:.3f} | {r['ece']['mean']:.4f} | "
                               f"{r['mean_prob']['mean']:.3f} | {r['prevalence']['mean']:.3f} |")
        out.append("")
    out += ["## FAR invariance under recalibration", "",
            f"Max |Δ FAR@95| over all arms, seeds, methods, fit sources, both threshold rules and both Fold-10 "
            f"conditions: {inv['mean'].max():.3g} (monotone per-class maps preserve every per-class ranking, so "
            f"re-locked 95 %-sensitivity thresholds select the same Fold-10 alarms).", ""]
    out += ["## Summary (computed from the rows above)", ""]
    a = df[(df.part == "A") & (df.condition == "mixed_-6dB")]
    for m in MODELS:
        arm = core_arm(m)
        g0 = get(a, arm=arm, policy="clean_fold9", metric="far95_gap_to_oracle")["mean"]
        g1 = get(a, arm=arm, policy="snr_matched_fold9", metric="far95_gap_to_oracle")["mean"]
        s1 = get(a, arm=arm, policy="snr_matched_fold9", metric="sens_path_macro")["mean"]
        out.append(f"- (A) {NAME[m]}, −6 dB: FAR − oracle FAR {g0:+.3f} (frozen clean_fold9) → {g1:+.3f} "
                   f"(Fold-9 SNR-matched); Fold-10 pathology-macro sensitivity {s1:.3f} (target 0.95).")
    for m in FA_MODELS:
        arm = fa_arm(m)
        r0 = {k: get(b, arm=arm, condition="clean", policy="none", fit_source="clean", metric=k)["mean"]
              for k in ("cal_intercept", "ece", "mean_prob", "prevalence")}
        r1 = {k: get(b, arm=arm, condition="clean", policy="platt", fit_source="clean", metric=k)["mean"]
              for k in ("cal_intercept", "ece", "mean_prob", "prevalence")}
        out.append(f"- (B) {label(arm)}, Fold-10 clean, Platt fitted on Fold-9 clean: α {r0['cal_intercept']:+.3f} → "
                   f"{r1['cal_intercept']:+.3f}, ECE {r0['ece']:.4f} → {r1['ece']:.4f}, mean P {r0['mean_prob']:.3f} → "
                   f"{r1['mean_prob']:.3f} (prevalence {r1['prevalence']:.3f}); FAR@95 unchanged (max |Δ| "
                   f"{inv[inv.arm == arm]['mean'].max():.3g}).")
    out.append("")
    return "\n".join(out) + "\n"


def build(runs_root: Path = RUNS) -> pd.DataFrame:
    return pd.DataFrame(part_a(runs_root) + part_b(runs_root))


def main(argv=None) -> int:
    df = build()
    df.to_csv(TABLES / "phase7_test_posthoc_exploratory.csv", index=False)
    (TABLES / "phase7_test_posthoc_exploratory.md").write_text(to_md(df), encoding="utf-8")
    print(f"wrote results/tables/phase7_test_posthoc_exploratory.csv ({len(df)} rows, + .md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

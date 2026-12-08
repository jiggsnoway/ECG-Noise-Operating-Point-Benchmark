"""Phase 6 preregistered statistics (D-60): paired patient-level bootstrap, joint Fold-9/Fold-10 threshold
bootstrap, Holm-Bonferroni within each family.

Reads only stored predictions: val_preds.npz + thresholds_fold9.json (Fold 9) and test_preds.npz (Fold 10,
written by experiments/eval_test_fold10.py after the one-time unlock). It never builds a dataset, so it never
touches the seal. Checks before any statistic:
  - Fold-9 and Fold-10 patient ids are disjoint, and both are disjoint from the Folds 1-8 patients;
  - every run of a split has identical record order (paired resampling);
  - per-run point estimates equal the stored test_metrics.json values (frozen thresholds).
Bootstrap: B = 2000, Fold-9 weights seed 20260601, Fold-10 weights seed 20260602, shared by every contrast.

Outputs: results/tables/phase6_test_{confirmatory,exploratory}.{csv,md}
Pre-unlock dry run: --synthetic builds pseudo-Fold-10 predictions from the Fold-9 files (ids offset, logits
perturbed) and writes to --out (never to results/tables).

Usage:
  python -m experiments.phase6_stats                     (Phase 6B, after eval_test_fold10)
  python -m experiments.phase6_stats --synthetic --n-boot 200 --out <scratch dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ptbxl import SUPERCLASSES  # noqa: E402
from src.evaluation import phase6 as P6  # noqa: E402
from src.evaluation.phase6_plan import ALPHA, SEEDS, arms_needed, confirmatory_families, \
    exploratory_families  # noqa: E402

TABLES = ROOT / "results" / "tables"
RUNS = ROOT / "results" / "runs"
SYN_OFFSET = 10_000_000


# ============================================================================ loading
def frozen_thresholds(run: Path) -> dict:
    thr = json.loads((run / "thresholds_fold9.json").read_text(encoding="utf-8"))
    return {k: np.array([thr[k]["thresholds"][c] for c in SUPERCLASSES]) for k in P6.POLICY_SOURCE if k in thr}


def synthetic_test(vp: dict, rid: str) -> dict:
    """Pseudo-Fold-10 from Fold-9 predictions: ids offset (disjoint), logits + deterministic N(0, 0.25) noise."""
    rng = np.random.default_rng(zlib.crc32(rid.encode()))
    preds = {}
    for c, d in vp["preds"].items():
        lg = d["logits"].astype(np.float64) + rng.normal(0, 0.25, d["logits"].shape)
        preds[c] = {"logits": lg, "probs": 1 / (1 + np.exp(-lg))}
    return {"record_ids": vp["record_ids"] + SYN_OFFSET, "patient_ids": vp["patient_ids"] + SYN_OFFSET,
            "targets": vp["targets"], "preds": preds, "subsets": dict(vp["subsets"])}


def load_run(run: Path, synthetic: bool) -> P6.RunData:
    from src.utils.run_io import load_val_preds
    vp = load_val_preds(run)
    tp = synthetic_test(vp, run.name) if synthetic else load_val_preds(run, "test_preds.npz")
    return P6.RunData(run.name, vp, tp, frozen_thresholds(run))


def load_arms(arms, runs_root: Path, synthetic: bool) -> dict[str, list[P6.RunData]]:
    return {a: [load_run(runs_root / f"{a}_s{s}", synthetic) for s in SEEDS] for a in sorted(arms)}


# ============================================================================ integrity checks
def check_disjoint_and_paired(data: dict[str, list[P6.RunData]], synthetic: bool) -> dict:
    runs = [r for rs in data.values() for r in rs]
    v0, t0 = runs[0].val, runs[0].test
    for r in runs[1:]:
        assert np.array_equal(r.val["record_ids"], v0["record_ids"]), f"Fold-9 record order differs: {r.rid}"
        assert np.array_equal(r.test["record_ids"], t0["record_ids"]), f"Fold-10 record order differs: {r.rid}"
        assert np.array_equal(r.val["targets"], v0["targets"]) and np.array_equal(r.test["targets"], t0["targets"])
    p9, p10 = set(np.unique(v0["patient_ids"]).tolist()), set(np.unique(t0["patient_ids"]).tolist())
    from src.data.ptbxl import load_metadata
    meta = load_metadata()
    p18 = set(meta.loc[meta["strat_fold"].between(1, 8), "patient_id"].unique().tolist())
    out = {"n_fold9_records": int(len(v0["record_ids"])), "n_fold9_patients": len(p9),
           "n_fold10_records": int(len(t0["record_ids"])), "n_fold10_patients": len(p10),
           "fold9_fold10_overlap": len(p9 & p10), "fold10_folds1to8_overlap": len(p10 & p18),
           "fold9_folds1to8_overlap": len(p9 & p18), "synthetic": synthetic}
    assert out["fold9_fold10_overlap"] == 0 and out["fold10_folds1to8_overlap"] == 0 \
        and out["fold9_folds1to8_overlap"] == 0, out
    return out


def check_points_against_metrics(data: dict[str, list[P6.RunData]], runs_root: Path, fams: dict) -> int:
    """Per-run frozen-threshold point estimates must equal test_metrics.json (single-view endpoints)."""
    n = 0
    for fam in fams.values():
        for c in fam:
            e = c["endpoint"]
            if "|" in e["view"]:
                continue
            for arm in (c["a"], c["b"]):
                for r in data[arm]:
                    tm = json.loads((runs_root / r.rid / "test_metrics.json").read_text(encoding="utf-8"))
                    entry = tm["conditions"].get(e["view"], {})
                    pol = e["policy"] if e["metric"] in P6.THRESH_METRICS else "clean_fold9"
                    if pol not in entry or e["metric"] not in entry[pol]:
                        continue
                    stored = entry[pol][e["metric"]]["macro"]
                    got = P6.point_metric(r, e)
                    assert abs(stored - got) < 1e-9, (r.rid, e, stored, got)
                    n += 1
    return n


# ============================================================================ families
def endpoint_label(e: dict) -> str:
    v = "SNR-avg(-6..24 dB)" if "|" in e["view"] else e["view"]
    pol = f" [{e['policy']}]" if e["metric"] in P6.THRESH_METRICS else ""
    return f"{v} {e['metric']}{pol}"


def views_available(c: dict, data) -> bool:
    for arm in (c["a"], c["b"]):
        for v in c["endpoint"]["view"].split("|"):
            cond, sub = P6.split_view(v)
            t = data[arm][0].test
            if cond not in t["preds"] or (sub and sub.removeprefix("not_") not in t["subsets"]):
                return False
    return True


def run_families(fams: dict, data, W9, W10, kind: str) -> pd.DataFrame:
    rows = []
    for fname, cs in fams.items():
        if fname.startswith("_"):
            continue
        res = []
        for c in cs:
            if not views_available(c, data):
                res.append({**c, "skipped": "condition not available"})
                continue
            t0 = time.perf_counter()
            r = P6.contrast(data[c["a"]], data[c["b"]], c["endpoint"], W9, W10, c["test"], c["margin"], ALPHA)
            res.append({**c, **r, "seconds": round(time.perf_counter() - t0, 1)})
            print(f"  {c['id']:6s} {c['a']} - {c['b']} | {endpoint_label(c['endpoint'])}: "
                  f"delta {r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] p {r['p_raw']:.4f}", flush=True)
        tested = [x for x in res if "p_raw" in x]
        adj = P6.holm([x["p_raw"] for x in tested]) if tested else []
        for x, pa in zip(tested, adj):
            x["p_holm"] = float(pa)
            x["reject_h0"] = bool(pa < ALPHA)
        for x in res:
            rows.append({"kind": kind, "family": fname, "family_size": len(tested), "id": x["id"],
                         "hypothesis": x["hypothesis"], "arm_a": x["a"], "arm_b": x["b"],
                         "endpoint": endpoint_label(x["endpoint"]), "view": x["endpoint"]["view"],
                         "metric": x["endpoint"]["metric"], "policy": x["endpoint"]["policy"],
                         "test": x["test"], "margin": x["margin"],
                         **{k: x.get(k) for k in ("a_mean", "a_sd", "b_mean", "b_sd", "delta", "ci_lo", "ci_hi",
                                                  "p_raw", "p_holm", "reject_h0", "n_boot_valid", "boot_sd",
                                                  "skipped")},
                         "a_seeds": json.dumps(x.get("a_seeds")), "b_seeds": json.dumps(x.get("b_seeds"))})
    return pd.DataFrame(rows)


def short(arm: str) -> str:
    return arm.replace("final_", "").replace("ablation_", "abl:").replace("_noise_aware", " NA") \
        .replace("_clean", " clean").replace("_bce", "")


def to_markdown(df: pd.DataFrame, title: str, meta: dict) -> str:
    lines = [f"# {title}", "",
             f"{'SYNTHETIC DRY RUN (pseudo-Fold-10 built from Fold 9) - not results. ' if meta['synthetic'] else ''}"
             f"Fold-10 test estimates at FROZEN Fold-9 thresholds; mean ± SD over seeds 42/123/456 (single models, "
             f"no ensembling). Δ = A − B. CI: paired patient bootstrap B = {meta['n_boot']} (threshold metrics: "
             f"joint Fold-9 re-lock + Fold-10 resampling). Holm within family; α = {ALPHA}. "
             f"Non-inferiority (margin {meta['ni_margin']}): one-sided 95 % lower bound, H0 Δ ≤ −margin.", ""]
    for fam, g in df.groupby("family", sort=False):
        lines += [f"## {fam} (Holm m = {int(g['family_size'].iloc[0])})", "",
                  "| id | A | B | endpoint | A | B | Δ | 95 % CI | p raw | p Holm | reject H0 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            if isinstance(r.get("skipped"), str):
                lines.append(f"| {r['id']} | {short(r['arm_a'])} | {short(r['arm_b'])} | {r['endpoint']} | "
                             f"skipped: {r['skipped']} | | | | | | |")
                continue
            hi = "∞" if not np.isfinite(r["ci_hi"]) else f"{r['ci_hi']:+.4f}"
            lines.append(
                f"| {r['id']} | {short(r['arm_a'])} | {short(r['arm_b'])} | {r['endpoint']}"
                f"{' (NI)' if r['test'] == 'noninferiority' else ''} | {r['a_mean']:.4f} ± {r['a_sd']:.4f} | "
                f"{r['b_mean']:.4f} ± {r['b_sd']:.4f} | {r['delta']:+.4f} | [{r['ci_lo']:+.4f}, {hi}] | "
                f"{r['p_raw']:.4f} | {r['p_holm']:.4f} | {'yes' if r['reject_h0'] else 'no'} |")
        lines.append("")
    lines.append(f"Integrity: {json.dumps(meta['checks'])}")
    return "\n".join(lines) + "\n"


# ============================================================================ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="pre-unlock dry run on pseudo-Fold-10 data")
    ap.add_argument("--n-boot", type=int, default=P6.N_BOOT_PHASE6)
    ap.add_argument("--seed", type=int, default=P6.BOOT_SEED_PHASE6)
    ap.add_argument("--only", choices=["confirmatory", "exploratory", "all"], default="all")
    ap.add_argument("--runs-root", default=str(RUNS))
    ap.add_argument("--out", help="output directory (default results/tables; required with --synthetic)")
    a = ap.parse_args(argv)
    if a.synthetic and not a.out:
        ap.error("--synthetic needs --out (dry-run output never goes to results/tables)")
    out = Path(a.out) if a.out else TABLES
    out.mkdir(parents=True, exist_ok=True)
    runs_root = Path(a.runs_root)
    conf, expl = confirmatory_families(), exploratory_families()
    sel = {"confirmatory": [("confirmatory", conf)], "exploratory": [("exploratory", expl)],
           "all": [("confirmatory", conf), ("exploratory", expl)]}[a.only]
    arms = set().union(*(arms_needed(f) for _, f in sel))
    t0 = time.perf_counter()
    data = load_arms(arms, runs_root, a.synthetic)
    checks = check_disjoint_and_paired(data, a.synthetic)
    if not a.synthetic:
        checks["point_vs_test_metrics_checked"] = sum(check_points_against_metrics(data, runs_root, f) for _, f in sel)
    any_run = next(iter(data.values()))[0]
    W9 = P6.patient_weights(any_run.val["patient_ids"], a.n_boot, a.seed)
    W10 = P6.patient_weights(any_run.test["patient_ids"], a.n_boot, a.seed + 1)
    from src.evaluation.phase6_plan import NI_MARGIN
    meta = {"synthetic": a.synthetic, "n_boot": a.n_boot, "seed_fold9": a.seed, "seed_fold10": a.seed + 1,
            "ni_margin": NI_MARGIN, "checks": checks}
    print(f"checks: {checks}", flush=True)
    prefix = "phase6_synthetic" if a.synthetic else "phase6_test"
    for kind, fams in sel:
        print(f"[{kind}]", flush=True)
        df = run_families(fams, data, W9, W10, kind)
        df.to_csv(out / f"{prefix}_{kind}.csv", index=False)
        title = f"Phase 6 {kind} contrasts (D-60)"
        (out / f"{prefix}_{kind}.md").write_text(to_markdown(df, title, meta), encoding="utf-8")
        print(f"wrote {out / f'{prefix}_{kind}.csv'} (+ .md)", flush=True)
    meta["seconds"] = round(time.perf_counter() - t0, 1)
    (out / f"{prefix}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"total {meta['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

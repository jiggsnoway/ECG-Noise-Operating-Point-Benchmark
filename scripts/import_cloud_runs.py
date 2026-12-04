"""Validate and import a Phase 4B cloud export into the local repository (Phase 4A, D-51).

  python scripts/import_cloud_runs.py phase4_bimamba2_finals_export.tar.gz --dry-run   # validate only
  python scripts/import_cloud_runs.py phase4_bimamba2_finals_export.tar.gz             # validate + import

Nothing is copied unless EVERY check passes:
  1. safe archive (no absolute paths, no '..', no links) with EXPORT_MANIFEST.json; every file's sha256 matches;
  2. Fold 10 untouched: no test_unlock_audit.log in the archive, manifest audit_log_present == false, and no run
     config with eval_split=test or allow_sealed_test;
  3. each run in results/runs/<exp_id>/ has all 7 files (6 run-store files + best.pt);
  4. provenance: env_meta commit == the export's bundle commit, that commit exists in local git history,
     dirty == false;
  5. metrics: thresholds_fold9.json and val_metrics.json recomputed from val_preds.npz match to <= 1e-6
     (same round trip as tests/test_phase2_engine.py);
  6. tuned configs / HPO CSVs in the archive never overwrite a different existing local file (frozen artifacts).
Existing local runs with the same exp_id are never overwritten (move them to results/runs/_superseded_* first).
Optuna DBs go to results/hpo/ (git-ignored); logs to logs/cloud/<export name>/.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import run_io  # noqa: E402

REQUIRED = tuple(run_io.RUN_FILES) + ("best.pt",)
TOL = 1e-6


class ImportErrorReport(RuntimeError):
    pass


def _leaves(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, f"{prefix}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, o


def json_close(a, b, tol=TOL) -> list[str]:
    la, lb = dict(_leaves(a)), dict(_leaves(b))
    bad = sorted(set(la) ^ set(lb))
    for k in set(la) & set(lb):
        va, vb = la[k], lb[k]
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
            if abs(va - vb) > tol:
                bad.append(k)
        elif va != vb:
            bad.append(k)
    return bad


def safe_extract(archive: Path, dest: Path) -> list[str]:
    names = []
    with tarfile.open(archive, "r:*") as tf:
        for m in tf.getmembers():
            p = Path(m.name)
            if m.name.startswith(("/", "\\")) or p.is_absolute() or ".." in p.parts:
                raise ImportErrorReport(f"unsafe path in archive: {m.name}")
            if m.issym() or m.islnk() or m.isdev():
                raise ImportErrorReport(f"link/device member refused: {m.name}")
            if m.isdir():
                continue
            out = dest / m.name
            out.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            names.append(Path(m.name).as_posix())
    return names


def commit_known(commit: str) -> bool:
    try:
        from cloud.build_bundle import git_exe
        r = subprocess.run([git_exe(), "cat-file", "-e", f"{commit}^{{commit}}"], cwd=ROOT, capture_output=True,
                           timeout=30)
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def round_trip(run: Path) -> list[str]:
    from src.evaluation.report import recompute_from_run
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    ev = cfg["eval"]
    thr, vm = recompute_from_run(run, n_boot=ev["n_boot"], seed=ev["bootstrap_seed"],
                                 ci_conditions=tuple(ev["ci_conditions"]),
                                 subset_conditions=tuple(ev.get("subset_conditions", ["clean"])))
    j = lambda o: json.loads(json.dumps(run_io._jsonable(o)))  # noqa: E731
    bad = [f"val_metrics{k}" for k in json_close(run_io.read_json(run / "val_metrics.json"), j(vm))]
    bad += [f"thresholds{k}" for k in json_close(run_io.read_json(run / "thresholds_fold9.json"), j(thr))]
    return bad


def validate(src: Path, names: list[str], check_commit=commit_known, do_round_trip: bool = True) -> dict:
    errors: list[str] = []
    if "EXPORT_MANIFEST.json" not in names:
        raise ImportErrorReport("EXPORT_MANIFEST.json missing")
    man = json.loads((src / "EXPORT_MANIFEST.json").read_text(encoding="utf-8"))
    listed = set(man["files"])
    present = set(names) - {"EXPORT_MANIFEST.json"}
    if listed != present:
        errors.append(f"manifest/file list differ: missing {sorted(listed - present)[:5]}, "
                      f"unlisted {sorted(present - listed)[:5]}")
    for rel, sha in man["files"].items():
        p = src / rel
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            errors.append(f"sha256 mismatch: {rel}")
    if man.get("audit_log_present") or any("test_unlock_audit" in n for n in names):
        errors.append("Fold-10 audit log present in export: seal broken")
    commit = man.get("bundle_commit")
    if not commit or not check_commit(commit):
        errors.append(f"bundle commit {commit} not found in local git history")

    runs = sorted({Path(n).parts[2] for n in names if n.startswith("results/runs/") and len(Path(n).parts) > 3})
    per_run = {}
    for rid in runs:
        d = src / "results" / "runs" / rid
        r_err = [f"missing {f}" for f in REQUIRED if not (d / f).is_file() or (d / f).stat().st_size == 0]
        if (d / "config.yaml").exists():
            cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
            if cfg.get("eval_split", "val") != "val" or cfg.get("allow_sealed_test"):
                r_err.append("config requests the sealed test split")
        if (d / "env_meta.json").exists():
            em = run_io.read_json(d / "env_meta.json")
            if em.get("commit") != commit:
                r_err.append(f"env_meta commit {em.get('commit')} != bundle commit {commit}")
            if em.get("dirty") is not False:
                r_err.append(f"env_meta dirty={em.get('dirty')}")
        if not r_err and do_round_trip:
            bad = round_trip(d)
            if bad:
                r_err.append(f"round trip > {TOL}: {bad[:5]}")
        per_run[rid] = r_err or "ok"
        errors += [f"{rid}: {e}" for e in r_err]
    return {"ok": not errors, "errors": errors, "runs": per_run, "manifest": {k: v for k, v in man.items() if k != "files"}}


def plan_copies(src: Path, names: list[str], export_name: str) -> list[tuple[Path, Path]]:
    pairs = []
    for n in names:
        if n == "EXPORT_MANIFEST.json":
            continue
        if n.startswith("logs/"):
            dest = ROOT / "logs" / "cloud" / export_name / Path(n).relative_to("logs")
        else:
            dest = ROOT / n
        pairs.append((src / n, dest))
    return pairs


def check_overwrites(pairs) -> list[str]:
    errs = []
    for s, d in pairs:
        if d.exists() and "logs" not in d.relative_to(ROOT).parts[:1]:
            if s.read_bytes() != d.read_bytes():
                errs.append(f"refusing to overwrite different existing file {d.relative_to(ROOT)}")
    runs = {d.parent for s, d in pairs if "results/runs/" in d.as_posix()}
    for r in runs:
        if r.exists() and any(r.iterdir()) and not all(
                (r / s.name).exists() and (r / s.name).read_bytes() == s.read_bytes()
                for s, d in pairs if d.parent == r):
            errs.append(f"run dir {r.relative_to(ROOT)} already exists locally; move it to _superseded_* first")
    return sorted(set(errs))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    archive = Path(a.archive)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        try:
            names = safe_extract(archive, src)
            rep = validate(src, names)
        except ImportErrorReport as e:
            print(f"REJECTED: {e}")
            return 2
        pairs = plan_copies(src, names, archive.name.split(".")[0])
        rep["overwrite_conflicts"] = check_overwrites(pairs)
        print(json.dumps({k: rep[k] for k in ("ok", "errors", "runs", "overwrite_conflicts")}, indent=2))
        if not rep["ok"] or rep["overwrite_conflicts"]:
            print("REJECTED: nothing imported")
            return 1
        if a.dry_run:
            print(f"VALID: {len(pairs)} files would be imported (dry run)")
            return 0
        for s, d in pairs:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
        print(f"IMPORTED {len(pairs)} files; now run aggregate_val / compare_baselines and commit the tuned "
              "configs, HPO CSV/trials and tables (never results/runs, *.pt, *.npz, *.db).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

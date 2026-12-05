"""Phase 4B cloud runner for the SSM arm (S4D, BiMamba-2) on Kaggle / Colab Linux GPUs (built in Phase 4A).

Run from the extracted bundle root (the directory holding BUNDLE_MANIFEST.json):

  python cloud/run_cloud_phase4.py --model bimamba2 --stage preflight --install
  python cloud/run_cloud_phase4.py --model bimamba2 --stage hpo
  python cloud/run_cloud_phase4.py --model bimamba2 --stage finals      # needs a NEW bundle with tuned configs

Stages (each resume-safe; each ends by writing phase4_<model>_<stage>_export.tar.gz):
  preflight  environment report, precision plan, data download + PhysioNet checksums, signal cache,
             bit-exact data/split parity against cloud/split_checksums.json, mamba-ssm equivalence
             (bimamba2), 3-batch smoke step. Trains nothing.
  hpo        preflight checks, then experiments.hpo: 10 noise-aware + 4 clean trials (--project-final).
  finals     preflight checks, then experiments.run_final (6 deterministic runs). Refused unless
             configs/tuned/<short>_{clean,noise_aware}.yaml are part of the bundle (committed, D-41/D-51).
  all        hpo then finals in one session; the tuned configs are then NOT committed before the finals,
             so this needs --allow-uncommitted-tuned-configs and is recorded as a provenance deviation.

Integrity guards (D-27, D-41, D-49..D-52):
  * Fold 10 sealed: the runner refuses any argument or environment containing --allow-sealed-test, never
    passes it, and aborts if logs/test_unlock_audit.log exists before or after a stage.
  * Provenance: every run records the bundle commit; any bundled file modified on the cloud -> dirty=true.
  * Precision: resolved from GPU compute capability (src/utils/precision.py); anything other than the bf16
    protocol precision (e.g. a T4) is refused unless --accept-precision-deviation is given, and the plan is
    written to every config.yaml / env_meta.json.
  * Backend (bimamba2): `auto` uses mamba_ssm only if scripts/verify_mamba2_equivalence.py passes on this GPU.
  * One GPU, one model, batch 64: no DataParallel even on Kaggle 2xT4 (CUDA_VISIBLE_DEVICES pinned to 0).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SHORT = {"s4d": "s4d", "bimamba2": "bimamba2"}
AUDIT = ROOT / "logs" / "test_unlock_audit.log"
TORCH_PIN = "torch==2.11.0"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
MIN_TORCH = (2, 4)            # a preinstalled CUDA torch at least this new is kept as-is (Colab/Kaggle, D-56)
# Never installed or re-pinned from the (Windows) lock file: torch and the packages its CUDA build is coupled to,
# plus Windows-only colorama. Their platform versions are frozen with a pip constraints file during --install.
NEVER_TOUCH = {"torch", "triton", "filelock", "fsspec", "jinja2", "markupsafe", "networkx", "sympy", "mpmath",
               "typing-extensions", "setuptools", "colorama"}
MAMBA_PKGS = ("causal-conv1d", "mamba-ssm")
MAMBA_INSTALL_TIMEOUT = 900   # seconds per package; on timeout/failure the backend falls back to pytorch
TIMEOUT_RC = 124
CLOUD_LOGS = ROOT / "logs" / "cloud"


class Abort(SystemExit):
    pass


def log(msg: str) -> None:
    line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    CLOUD_LOGS.mkdir(parents=True, exist_ok=True)
    with open(CLOUD_LOGS / "runner.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _kill_tree(p: subprocess.Popen) -> None:
    """Kill a child and everything it spawned (e.g. pip -> nvcc); POSIX children run in their own session."""
    try:
        if os.name == "posix":
            import signal
            os.killpg(p.pid, signal.SIGKILL)
        else:
            p.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass
    p.wait()


def sh(cmd: list[str], env: dict | None = None, check: bool = True, log_file: Path | None = None,
       timeout: float | None = None) -> int:
    """Run a command from ROOT. On timeout the whole process tree is killed and TIMEOUT_RC is returned."""
    log("$ " + " ".join(cmd) + (f"   [timeout {timeout:.0f} s]" if timeout else ""))
    f = None
    try:
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            f = open(log_file, "a", encoding="utf-8")
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT if f else None,
                             start_new_session=(os.name == "posix"))
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(p)
            rc = TIMEOUT_RC
            log(f"TIMED OUT after {timeout:.0f} s (process tree killed): {' '.join(cmd)}")
        except BaseException:
            _kill_tree(p)
            raise
    finally:
        if f:
            f.close()
    if check and rc != 0:
        raise Abort(f"command failed ({rc}): {' '.join(cmd)}")
    return rc


# ----------------------------------------------------------------------------- guards
def guard_seal(argv: list[str]) -> None:
    joined = " ".join(argv) + " " + " ".join(f"{k}={v}" for k, v in os.environ.items())
    if "allow-sealed-test" in joined or "allow_sealed_test" in joined:
        raise Abort("REFUSED: --allow-sealed-test is forbidden before Phase 6 (Fold 10 sealed).")
    if AUDIT.exists():
        raise Abort(f"REFUSED: {AUDIT} exists - Fold 10 seal broken; stop and report.")


def bundle_manifest() -> dict:
    p = ROOT / "BUNDLE_MANIFEST.json"
    if not p.exists():
        raise Abort("BUNDLE_MANIFEST.json not found: run from an extracted cloud/build_bundle.py bundle.")
    m = json.loads(p.read_text(encoding="utf-8"))
    if m.get("dirty"):
        raise Abort("bundle was built from a dirty tree (test bundle); refusing to train from it.")
    from cloud.build_bundle import verify_tree_against_manifest
    diff = verify_tree_against_manifest(ROOT, m)
    if diff["modified"] or diff["missing"]:
        raise Abort(f"bundled files changed on this machine (would record dirty=true): {diff}")
    return m


# ----------------------------------------------------------------------------- environment
def env_report(args) -> dict:
    import torch
    from src.utils.precision import PrecisionError, resolve_precision
    rep = {"time": dt.datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
           "platform": platform.platform(), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "cpu_count": os.cpu_count(),
           "cuda_available": torch.cuda.is_available(), "n_gpus_visible": torch.cuda.device_count()}
    try:
        rep["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                            "--format=csv,noheader"], capture_output=True, text=True,
                                           timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        rep["nvidia_smi"] = f"unavailable: {e}"
    if torch.cuda.is_available():
        rep["gpu"] = torch.cuda.get_device_name(0)
        rep["capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    try:
        plan = resolve_precision(args.precision)
        rep["precision_plan"] = plan.as_dict()
    except PrecisionError as e:
        rep["precision_plan"] = {"error": str(e)}
    return rep


def check_precision(rep: dict, args) -> str:
    plan = rep["precision_plan"]
    if "error" in plan:
        raise Abort(f"precision: {plan['error']}")
    log(f"precision plan: {plan['name']} (requested {plan['requested']}; {plan['reason']}; "
        f"GradScaler={plan['use_scaler']}; SM {plan['capability']})")
    if not plan["matches_protocol"] and args.stage != "preflight" and not args.accept_precision_deviation:
        raise Abort(f"precision {plan['name']} deviates from the bf16 protocol (all Phase 3 baselines). Use an "
                    "SM >= 8.0 GPU (L4/A100) or pass --accept-precision-deviation after PI approval.")
    return plan["name"]


def _norm(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def installed_versions() -> dict:
    import importlib.metadata as md
    return {_norm(d.metadata["Name"]): d.version for d in md.distributions() if d.metadata["Name"]}


def torch_action(version: str | None, cuda: str | None) -> str:
    """'keep' a preinstalled CUDA torch >= MIN_TORCH (never overwrite the platform's CUDA-matched build);
    'install' the locked cu128 wheel only when torch is absent, CPU-only or too old."""
    if version is None or cuda is None:
        return "install"
    try:
        major, minor = (int(x) for x in version.split("+")[0].split(".")[:2])
    except ValueError:
        return "keep"
    return "keep" if (major, minor) >= MIN_TORCH else "install"


def plan_install(pins: list[str], installed: dict, pin_all: bool = False) -> tuple[list[str], dict]:
    """Default: install only lock-file packages that are MISSING (pinned version); keep every preinstalled one.
    pin_all: also re-pin preinstalled packages whose version differs (escape hatch if data parity fails with the
    platform's numpy/scipy/pandas). NEVER_TOUCH packages are never installed in either mode."""
    to_install, report = [], {}
    for pin in pins:
        name, _, ver = pin.partition("==")
        key, have = _norm(name), installed.get(_norm(name))
        if key in NEVER_TOUCH:
            action = "never_touch"
        elif have is None:
            action = "install"
        elif have == ver:
            action = "ok"
        else:
            action = "repin" if pin_all else "keep_platform"
        if action in ("install", "repin"):
            to_install.append(f"{name}=={ver}")
        report[key] = {"pinned": ver, "found": have, "action": action}
    return to_install, report


def install(args) -> dict:
    CLOUD_LOGS.mkdir(parents=True, exist_ok=True)
    pip_log = CLOUD_LOGS / "pip.log"
    lock = [p for p in (ROOT / "requirements.lock.txt").read_text(encoding="utf-8-sig").split() if "==" in p]
    try:
        import torch
        t_ver, t_cuda = torch.__version__, torch.version.cuda
    except ImportError:
        t_ver, t_cuda = None, None
    t_act = torch_action(t_ver, t_cuda)
    log(f"torch found {t_ver} (CUDA {t_cuda}) -> {t_act}"
        + ("" if t_act == "keep" else f" {TORCH_PIN} from {TORCH_INDEX}"))
    if t_act == "install":
        sh([sys.executable, "-m", "pip", "install", "-q", TORCH_PIN, "--index-url", TORCH_INDEX], log_file=pip_log)
    before = installed_versions()
    # freeze torch + its coupled packages at the platform versions for every pip call below
    cons = CLOUD_LOGS / "pip_constraints.txt"
    cons.write_text("".join(f"{k}=={before[k]}\n" for k in sorted(NEVER_TOUCH) if k in before), encoding="utf-8")
    todo, report = plan_install(lock, before, pin_all=args.pin_all)
    log(f"lock-file packages: {len(todo)} to install ({'pin-all' if args.pin_all else 'missing only'}), "
        f"{sum(r['action'] == 'keep_platform' for r in report.values())} preinstalled kept at platform version")
    if todo:
        req = CLOUD_LOGS / "requirements_cloud.txt"
        req.write_text("\n".join(todo) + "\n", encoding="utf-8")
        sh([sys.executable, "-m", "pip", "install", "-q", "-r", str(req), "-c", str(cons)], log_file=pip_log)
    mamba = {}
    if args.model == "bimamba2" and args.backend != "pytorch":
        # Triton-only installs: the model calls only mamba_ssm's Triton SSD kernel (mamba_chunk_scan_combined), so no
        # CUDA extension is compiled. Each attempt is time-limited and non-fatal: on failure or timeout the backend
        # resolves to the pure-PyTorch SSD (resolve_backend) and the reason is in logs/cloud/pip_mamba.log.
        menv = {**os.environ, "MAMBA_SKIP_CUDA_BUILD": "TRUE", "CAUSAL_CONV1D_SKIP_CUDA_BUILD": "TRUE"}
        for pkg in MAMBA_PKGS:
            rc = sh([sys.executable, "-m", "pip", "install", "-q", pkg, "--no-build-isolation", "-c", str(cons)],
                    check=False, log_file=CLOUD_LOGS / "pip_mamba.log", env=menv, timeout=args.mamba_install_timeout)
            mamba[pkg] = "timeout" if rc == TIMEOUT_RC else rc
            log(f"{pkg} install exit code {mamba[pkg]} (non-fatal; details: logs/cloud/pip_mamba.log)")
    after = installed_versions()
    for k, r in report.items():
        r["after"] = after.get(k)
    changed = {k: (before.get(k), after.get(k)) for k in NEVER_TOUCH if before.get(k) != after.get(k)}
    out = {"policy": "pin_all" if args.pin_all else "missing_only", "torch": {"found": t_ver, "cuda": t_cuda,
           "action": t_act, "after": after.get("torch")}, "never_touch_changed": changed, "mamba_install": mamba,
           "n_keep_platform": sum(r["action"] == "keep_platform" for r in report.values()), "packages": report}
    (CLOUD_LOGS / "package_versions.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if changed:
        log(f"WARNING: torch-coupled packages changed during install: {changed}")
    return out


def data(args) -> dict:
    from src.data.ptbxl import PROCESSED, build_signal_cache, load_metadata
    raw = ROOT / "data" / "raw"
    if not (raw / "ptb-xl" / "ptbxl_database.csv").exists() or not (raw / "nstdb" / "bw.dat").exists():
        sh([sys.executable, "-m", "src.data.download_data"], log_file=CLOUD_LOGS / "download.log")
    cache = PROCESSED / "ptbxl_100hz.npy"
    if not cache.exists():
        log("building 100 Hz signal cache")
        build_signal_cache(load_metadata())
    rep_path = CLOUD_LOGS / "split_parity_report.json"
    cmd = [sys.executable, "-m", "src.data.split_checksums", "--verify", "cloud/split_checksums.json",
           "--report", str(rep_path)]
    if args.allow_near_parity:
        cmd.append("--allow-near-parity")
    rc = sh(cmd, check=False)
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    if rc != 0:
        raise Abort("data/split parity FAILED - not training on data that differs from the local Phase 1-3 data. "
                    f"See {rep_path}.")
    log("data/split parity: " + ("EXACT" if rep["exact"] else "NEAR (accepted via --allow-near-parity)"))
    return rep


def resolve_backend(args) -> str:
    if args.model != "bimamba2":
        return "n/a"
    out = ROOT / "results" / "tables" / "mamba2_kernel_equivalence.json"
    if args.backend == "pytorch":
        log("ssm backend: pytorch (explicit)")
        return "pytorch"
    rc = sh([sys.executable, "scripts/verify_mamba2_equivalence.py", "--out", str(out)], check=False)
    rep = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"status": "missing"}
    ok = rc == 0 and rep.get("status") == "pass"
    if args.backend == "mamba_ssm" and not ok:
        raise Abort(f"--backend mamba_ssm requested but equivalence did not pass (status {rep.get('status')}).")
    backend = "mamba_ssm" if ok else "pytorch"
    log(f"ssm backend: {backend} (equivalence status {rep.get('status')}; requested {args.backend})")
    return backend


def stage_env(precision: str, backend: str) -> dict:
    env = {**os.environ, "ECG_PRECISION": precision, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
           "PYTHONUNBUFFERED": "1"}
    if backend not in ("n/a", None):
        env["ECG_SSM_BACKEND"] = backend
    return env


def smoke(args, env) -> None:
    sh([sys.executable, "-m", "experiments.train", "--config", "configs/base_noise_aware.yaml", "--model", args.model,
        "--epochs", "1", "--max-train-batches", "3", "--n-boot", "10", "--smoke-test"], env=env,
       log_file=CLOUD_LOGS / f"smoke_{args.model}.log")


def run_hpo(args, env) -> None:
    lf = CLOUD_LOGS / f"hpo_{args.model}.log"
    sh([sys.executable, "-u", "-m", "experiments.hpo", "--model", args.model, "--stage", "noise_aware",
        "--n-trials", "10"], env=env, log_file=lf)
    sh([sys.executable, "-u", "-m", "experiments.hpo", "--model", args.model, "--stage", "clean", "--n-trials", "4",
        "--project-final"], env=env, log_file=lf)


def run_finals(args, env, manifest: dict) -> None:
    short = SHORT[args.model]
    need = [f"configs/tuned/{short}_{r}.yaml" for r in ("clean", "noise_aware")]
    missing = [p for p in need if not (ROOT / p).exists()]
    if missing:
        raise Abort(f"tuned configs missing: {missing} (run --stage hpo first)")
    uncommitted = [p for p in need if p not in manifest["files"]]
    if uncommitted and not args.allow_uncommitted_tuned_configs:
        raise Abort(f"tuned configs {uncommitted} are not in the bundle (not committed). Import the HPO export "
                    "locally, commit the tuned configs, rebuild the bundle and run --stage finals from it (D-41/D-51).")
    if uncommitted:
        log(f"PROVENANCE DEVIATION: finals use uncommitted tuned configs {uncommitted} (sha256 recorded in export)")
    sh([sys.executable, "-u", "-m", "experiments.run_final", "--model", args.model], env=env,
       log_file=CLOUD_LOGS / f"final_{args.model}_driver.log")


# ----------------------------------------------------------------------------- export
def artifact_files(model: str) -> list[Path]:
    short = SHORT[model]
    pats = [f"configs/tuned/{short}_*.yaml", f"results/hpo/{model}_hpo.csv", f"results/hpo/{model}_*.db",
            f"results/hpo/trials/{short}_*/*", f"results/runs/final_{model}_*/*",
            "results/tables/mamba2_kernel_equivalence.json", "logs/cloud/*", f"logs/final_*{model}*.log"]
    return sorted({p for pat in pats for p in ROOT.glob(pat)
                   if p.is_file() and p.name not in ("EXPORT_MANIFEST.json", "SNAPSHOT_INFO.json")})


def export(args, manifest: dict, extra: dict) -> Path:
    log(f"exporting {args.model}/{args.stage}")   # last log line before hashing (runner.log is exported)
    files = artifact_files(args.model)
    out = ROOT / f"phase4_{args.model}_{args.stage}_export.tar.gz"
    blobs = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in files}   # hash exactly what is archived
    meta = {"schema": 1, "model": args.model, "stage": args.stage, "bundle_commit": manifest["commit"],
            "created": dt.datetime.now().isoformat(timespec="seconds"), "audit_log_present": AUDIT.exists(),
            "files": {rel: hashlib.sha256(b).hexdigest() for rel, b in blobs.items()}, **extra}
    with tarfile.open(out, "w:gz") as tf:
        for rel, b in [*blobs.items(), ("EXPORT_MANIFEST.json", json.dumps(meta, indent=2).encode())]:
            info = tarfile.TarInfo(rel)
            info.size, info.mtime, info.mode = len(b), int(dt.datetime.now().timestamp()), 0o644
            tf.addfile(info, io.BytesIO(b))
    log(f"export: {out} ({out.stat().st_size / 1e6:.1f} MB, {len(files)} files)")
    return out


def _sqlite_bytes(p: Path) -> bytes:
    """Consistent copy of a live SQLite DB (Optuna may be writing): sqlite3 online-backup API, not a file copy."""
    import sqlite3
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "copy.db"
        src = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, timeout=120)
        dst = sqlite3.connect(tmp)
        try:
            src.backup(dst)
        finally:
            src.close()
            dst.close()
        return tmp.read_bytes()


def snapshot(model: str, dest_dir: str | Path, keep: int = 3, now: dt.datetime | None = None) -> Path | None:
    """Resume snapshot for off-machine backup (e.g. Google Drive), safe to call while hpo/run_final is running.

    Same file set as export() (Optuna DBs copied via the SQLite backup API), written atomically as
    <dest>/resume_snapshot_<model>_<YYYYmmdd-HHMMSS>.tar.gz; only the newest `keep` snapshots are kept. Skipped
    when nothing resumable exists yet (no Optuna DB, no final-run folder), so an empty session can never rotate
    out a good snapshot. Restore it with --restore <snapshot>; it is NOT an export (no manifest, not importable)."""
    files = artifact_files(model)
    rels = [p.relative_to(ROOT).as_posix() for p in files]
    if not any(r.endswith(".db") or r.startswith("results/runs/") for r in rels):
        print(f"snapshot: nothing resumable for {model} yet; skipped", flush=True)
        return None
    blobs = {}
    for p, rel in zip(files, rels):
        try:
            blobs[rel] = _sqlite_bytes(p) if p.suffix == ".db" else p.read_bytes()
        except FileNotFoundError:          # e.g. a failed trial directory removed mid-snapshot
            continue
    mp = ROOT / "BUNDLE_MANIFEST.json"
    commit = json.loads(mp.read_text(encoding="utf-8")).get("commit") if mp.exists() else None
    now = now or dt.datetime.now()
    info_b = json.dumps({"model": model, "bundle_commit": commit, "created": now.isoformat(timespec="seconds"),
                         "n_files": len(blobs)}, indent=2).encode()
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    final = dest / f"resume_snapshot_{model}_{now.strftime('%Y%m%d-%H%M%S')}.tar.gz"
    part = dest / (final.name + ".partial")
    with tarfile.open(part, "w:gz") as tf:
        for rel, b in [*blobs.items(), ("SNAPSHOT_INFO.json", info_b)]:
            ti = tarfile.TarInfo(rel)
            ti.size, ti.mtime, ti.mode = len(b), int(now.timestamp()), 0o644
            tf.addfile(ti, io.BytesIO(b))
    os.replace(part, final)
    for old in sorted(dest.glob(f"resume_snapshot_{model}_*.tar.gz"))[:-keep]:
        old.unlink(missing_ok=True)
    print(f"snapshot: {final} ({final.stat().st_size / 1e6:.1f} MB, {len(blobs)} files)", flush=True)
    return final


def restore(path: str) -> None:
    """Re-load a previous export or resume snapshot (e.g. after a session timeout) so hpo/run_final resume.
    Logs from the earlier session are kept as logs/cloud/prev_<name> instead of overwriting this session's."""
    with tarfile.open(path, "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.startswith("/") or ".." in Path(m.name).parts or not m.isfile():
                raise Abort(f"unsafe member in restore archive: {m.name}")
            if m.name in ("EXPORT_MANIFEST.json", "SNAPSHOT_INFO.json") or "test_unlock_audit" in m.name:
                continue
            dest = ROOT / m.name
            if m.name.startswith("logs/"):
                dest = CLOUD_LOGS / f"prev_{Path(m.name).name}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
    log(f"restored previous export {path}")


def parse(argv=None):
    ap = argparse.ArgumentParser(description="Phase 4B SSM cloud runner")
    ap.add_argument("--model", required=True, choices=sorted(SHORT))
    ap.add_argument("--stage", required=True, choices=["preflight", "hpo", "finals", "all"])
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--backend", default="auto", choices=["auto", "pytorch", "mamba_ssm"])
    ap.add_argument("--install", action="store_true", help="pip-install pinned Linux dependencies (+ mamba-ssm)")
    ap.add_argument("--accept-precision-deviation", action="store_true")
    ap.add_argument("--allow-near-parity", action="store_true")
    ap.add_argument("--allow-uncommitted-tuned-configs", action="store_true")
    ap.add_argument("--restore", help="previous phase4_*_export.tar.gz or resume_snapshot_*.tar.gz to resume from")
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--pin-all", action="store_true",
                    help="--install also re-pins preinstalled packages to the lock file (never torch); use only if "
                         "data parity fails with the platform's numpy/scipy/pandas")
    ap.add_argument("--mamba-install-timeout", type=float, default=MAMBA_INSTALL_TIMEOUT,
                    help="seconds per causal-conv1d / mamba-ssm pip attempt (non-fatal)")
    ap.add_argument("--snapshot-to", help="only write a resume snapshot to this directory (e.g. Google Drive) and "
                                          "exit; safe while another runner process is training")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    guard_seal(argv)
    args = parse(argv)
    if args.snapshot_to:
        snapshot(args.model, args.snapshot_to)
        return 0
    manifest = bundle_manifest()
    log(f"bundle commit {manifest['commit']} | model {args.model} | stage {args.stage}")
    if args.restore:
        restore(args.restore)
    pkg = install(args) if args.install else None
    rep = env_report(args)
    (CLOUD_LOGS / f"env_{args.model}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    log(f"GPU {rep.get('gpu')} (SM {rep.get('capability')}), torch {rep['torch']}, CUDA {rep['cuda_runtime']}, "
        f"{rep['cpu_count']} CPUs, {rep['n_gpus_visible']} GPU(s) visible -> using GPU 0 only")
    if not rep["cuda_available"]:
        raise Abort("no CUDA GPU")
    precision = check_precision(rep, args)
    parity = data(args)
    backend = resolve_backend(args)
    env = stage_env(precision, backend)
    extra = {"precision": precision, "ssm_backend": backend, "gpu": rep.get("gpu"), "capability": rep.get("capability"),
             "split_parity_exact": parity["exact"], "torch": rep["torch"], "cuda_runtime": rep["cuda_runtime"],
             "install_policy": pkg["policy"] if pkg else None,
             "torch_coupled_changed_by_install": pkg["never_touch_changed"] if pkg else None}
    if not args.skip_smoke:
        smoke(args, env)
    try:
        if args.stage in ("hpo", "all"):
            run_hpo(args, env)
        if args.stage in ("finals", "all"):
            if args.stage == "all" and not args.allow_uncommitted_tuned_configs:
                raise Abort("--stage all trains finals on uncommitted tuned configs; pass "
                            "--allow-uncommitted-tuned-configs (provenance deviation) or run hpo/finals separately.")
            run_finals(args, env, manifest)
    finally:
        guard_seal([])  # audit log must still be absent
        export(args, manifest, extra)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
SKIP_PINS = {"torch", "setuptools", "colorama"}       # torch installed separately; keep platform setuptools
CLOUD_LOGS = ROOT / "logs" / "cloud"


class Abort(SystemExit):
    pass


def log(msg: str) -> None:
    line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    CLOUD_LOGS.mkdir(parents=True, exist_ok=True)
    with open(CLOUD_LOGS / "runner.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sh(cmd: list[str], env: dict | None = None, check: bool = True, log_file: Path | None = None) -> int:
    log("$ " + " ".join(cmd))
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as f:
            r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(cmd, cwd=ROOT, env=env)
    if check and r.returncode != 0:
        raise Abort(f"command failed ({r.returncode}): {' '.join(cmd)}")
    return r.returncode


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


def install(args) -> None:
    lock = (ROOT / "requirements.lock.txt").read_text(encoding="utf-8-sig").split()
    pins = [p for p in lock if p.split("==")[0].lower() not in SKIP_PINS]
    req = CLOUD_LOGS / "requirements_cloud.txt"
    req.parent.mkdir(parents=True, exist_ok=True)
    req.write_text("\n".join(pins) + "\n", encoding="utf-8")
    import importlib.metadata as md
    try:
        have = md.version("torch")
    except md.PackageNotFoundError:
        have = None
    if not (have or "").startswith("2.11.0"):
        sh([sys.executable, "-m", "pip", "install", "-q", TORCH_PIN, "--index-url", TORCH_INDEX],
           log_file=CLOUD_LOGS / "pip.log")
    sh([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)], log_file=CLOUD_LOGS / "pip.log")
    if args.model == "bimamba2" and args.backend != "pytorch":
        # Prebuilt wheel if one matches torch/CUDA/Python; else Triton-only install (no CUDA build). Failure is
        # not fatal: the backend then resolves to pytorch and the reason is recorded.
        rc = sh([sys.executable, "-m", "pip", "install", "-q", "mamba-ssm", "--no-build-isolation"],
                check=False, log_file=CLOUD_LOGS / "pip_mamba.log",
                env={**os.environ, "MAMBA_SKIP_CUDA_BUILD": "TRUE", "CAUSAL_CONV1D_SKIP_CUDA_BUILD": "TRUE"})
        log(f"mamba-ssm install exit code {rc} (details: logs/cloud/pip_mamba.log)")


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
def export(args, manifest: dict, extra: dict) -> Path:
    short = SHORT[args.model]
    pats = [f"configs/tuned/{short}_*.yaml", f"results/hpo/{args.model}_hpo.csv", f"results/hpo/{args.model}_*.db",
            f"results/hpo/trials/{short}_*/*", f"results/runs/final_{args.model}_*/*",
            "results/tables/mamba2_kernel_equivalence.json", "logs/cloud/*", f"logs/final_*{args.model}*.log"]
    log(f"exporting {args.model}/{args.stage}")   # last log line before hashing (runner.log is exported)
    files = sorted({p for pat in pats for p in ROOT.glob(pat) if p.is_file() and p.name != "EXPORT_MANIFEST.json"})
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


def restore(path: str) -> None:
    """Re-load a previous export (e.g. after a Kaggle session timeout) so hpo/run_final resume."""
    with tarfile.open(path, "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.startswith("/") or ".." in Path(m.name).parts or not m.isfile():
                raise Abort(f"unsafe member in restore archive: {m.name}")
            if m.name == "EXPORT_MANIFEST.json" or "test_unlock_audit" in m.name:
                continue
            dest = ROOT / m.name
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
    ap.add_argument("--restore", help="previous phase4_*_export.tar.gz to resume from")
    ap.add_argument("--skip-smoke", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    guard_seal(argv)
    args = parse(argv)
    manifest = bundle_manifest()
    log(f"bundle commit {manifest['commit']} | model {args.model} | stage {args.stage}")
    if args.restore:
        restore(args.restore)
    if args.install:
        install(args)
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
             "split_parity_exact": parity["exact"]}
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

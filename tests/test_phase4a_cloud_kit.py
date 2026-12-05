"""Phase 4A: S4D fused-kernel equivalence, precision/backend policy, cloud bundle, data parity, cloud-run import."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
CUDA = torch.cuda.is_available()


# ============================================================ 1. S4D fused bidirectional kernel (D-48)
def _s4d(seed=0, **kw):
    from src.models.s4d import S4DClassifier
    torch.manual_seed(seed)
    return S4DClassifier(**{"d_model": 256, "n_layers": 6, "d_state": 64, "dropout": 0.1, "total_stride": 4, **kw})


def _run_s4d(model, x, y, reference: bool, monkeypatch):
    from src.models.s4d import BiS4DLayer
    monkeypatch.setattr(BiS4DLayer, "forward", BiS4DLayer.forward_reference if reference else _FUSED)
    model.eval()                     # dropout off -> deterministic forward/backward
    model.zero_grad(set_to_none=True)
    out = model(x)
    F.binary_cross_entropy_with_logits(out, y).backward()
    return out.detach(), {k: p.grad.detach().clone() for k, p in model.named_parameters()}


from src.models.s4d import BiS4DLayer as _L  # noqa: E402
_FUSED = _L.forward


def test_s4d_param_count_unchanged():
    from src.models.common import count_params
    assert count_params(_s4d()) == 1_575_173            # Phase 1 value (computational_feasibility.md §6)


def test_s4d_bidirectional_kernel_matches_direct_convolution():
    from src.models.s4d import BiS4DLayer
    torch.manual_seed(1)
    H, L = 3, 9
    kf, kb, D = torch.randn(H, L, dtype=torch.float64), torch.randn(H, L, dtype=torch.float64), torch.randn(H, dtype=torch.float64)
    u = torch.randn(2, H, L, dtype=torch.float64)
    direct = torch.zeros_like(u)
    for t in range(L):
        for s in range(L):
            if s <= t:
                direct[..., t] += kf[:, t - s] * u[..., s]
            if s >= t:
                direct[..., t] += kb[:, s - t] * u[..., s]
        direct[..., t] += D * u[..., t]
    for n in (2 * L, 2 * L - 1, 32):
        k = BiS4DLayer.bidirectional_kernel(kf, kb, D, n)
        y = torch.fft.irfft(torch.fft.rfft(u, n=n) * torch.fft.rfft(k, n=n), n=n)[..., :L]
        assert (y - direct).abs().max().item() < 1e-12


@pytest.mark.skipif(not CUDA, reason="needs the CUDA GPU")
@pytest.mark.parametrize("seed", [0, 1, 3])
def test_s4d_fused_equals_reference_fp64(monkeypatch, seed):
    """Exact mathematical equivalence: float64 forward + every parameter gradient agree to ~1e-15.
    Run on CUDA (the training device), each implementation on its own copy of the model: on this machine the
    CPU (MKL) float64 FFT backward was observed to return intermittently wrong gradients (up to ~3e-4) for the
    reference AND the fused implementation alike when one model object is reused (Phase 4A report §2)."""
    import copy
    base = _s4d(seed).double()
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(4, 12, 1000, dtype=torch.float64, generator=g).cuda()
    y = (torch.rand(4, 5, generator=g) > 0.5).double().cuda()
    o_ref, g_ref = _run_s4d(copy.deepcopy(base).cuda(), x, y, True, monkeypatch)
    o_new, g_new = _run_s4d(copy.deepcopy(base).cuda(), x, y, False, monkeypatch)
    assert (o_new - o_ref).abs().max().item() < 1e-10
    assert max((g_new[k] - g_ref[k]).abs().max().item() for k in g_ref) < 1e-10


@pytest.mark.skipif(not CUDA, reason="needs the CUDA GPU")
def test_s4d_fused_equals_reference_fp32_cuda_within_1e5(monkeypatch):
    """PI criterion: max_abs_diff < 1e-5 on forward outputs and gradients (true fp32: TF32 disabled)."""
    old = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        _fp32_check(monkeypatch)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old


def _fp32_check(monkeypatch):
    m = _s4d().cuda()
    g = torch.Generator().manual_seed(0)
    x = torch.randn(16, 12, 1000, generator=g).cuda()
    y = (torch.rand(16, 5, generator=g) > 0.5).float().cuda()
    o_ref, g_ref = _run_s4d(m, x, y, True, monkeypatch)
    o_new, g_new = _run_s4d(m, x, y, False, monkeypatch)
    assert (o_new - o_ref).abs().max().item() < 1e-5
    assert max((g_new[k] - g_ref[k]).abs().max().item() for k in g_ref) < 1e-5


# ============================================================ 2. precision policy (D-49)
def test_precision_matrix():
    from src.utils.precision import PrecisionError, resolve_precision as rp
    a = rp("auto", "cuda", capability=(8, 9))
    assert (a.name, a.use_scaler, a.matches_protocol, a.amp_dtype) == ("bf16", False, True, torch.bfloat16)
    assert rp("auto", "cuda", capability=(8, 0)).name == "bf16"            # A100
    t4 = rp("auto", "cuda", capability=(7, 5))                              # T4: no native bf16
    assert (t4.name, t4.use_scaler, t4.matches_protocol) == ("fp16", True, False) and "DEVIATES" in t4.reason
    p100 = rp("auto", "cuda", capability=(6, 0))
    assert (p100.name, p100.matches_protocol) == ("fp32", False)
    with pytest.raises(PrecisionError):
        rp("bf16", "cuda", capability=(7, 5))
    with pytest.raises(PrecisionError):
        rp("fp16", "cuda", capability=(6, 0))
    with pytest.raises(PrecisionError):
        rp("bf8", "cuda", capability=(8, 9))
    assert rp("fp16", "cuda", capability=(8, 9)).use_scaler
    f32 = rp("fp32", "cuda", capability=(8, 9))
    assert f32.amp_dtype is None and not f32.use_scaler and f32.make_scaler() is None
    cpu = rp("bf16", "cpu")
    assert cpu.name == "fp32" and cpu.device_type == "cpu"


def test_precision_default_is_phase3_bf16(monkeypatch):
    from src.utils.precision import plan_from_env
    monkeypatch.delenv("ECG_PRECISION", raising=False)
    assert plan_from_env({}, "cuda" if CUDA else "cpu").requested == "bf16"
    monkeypatch.setenv("ECG_PRECISION", "fp32")
    assert plan_from_env({"precision": "bf16"}, "cpu").requested == "fp32"   # env (cloud runner) wins


@pytest.mark.skipif(not CUDA, reason="needs the CUDA GPU")
def test_bf16_autocast_identical_to_phase3_and_fp16_scaler_step():
    from src.utils.precision import resolve_precision
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Conv1d(12, 16, 7), torch.nn.GELU(), torch.nn.Flatten(), torch.nn.LazyLinear(5)).cuda()
    x = torch.randn(8, 12, 100, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):   # Phase 3 trainer code
        a = m(x)
    with resolve_precision("bf16", "cuda").autocast():
        b = m(x)
    assert a.dtype == b.dtype == torch.bfloat16 and torch.equal(a, b)
    plan = resolve_precision("fp16", "cuda")
    scaler, opt = plan.make_scaler(), torch.optim.AdamW(m.parameters(), 1e-3)
    with plan.autocast():
        loss = F.binary_cross_entropy_with_logits(m(x).float(), torch.ones(8, 5, device="cuda"))
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update()
    assert torch.isfinite(loss)


# ============================================================ 3. BiMamba-2 SSM backend (D-52)
def test_ssm_backend_resolution():
    from src.models import ecg_mamba2 as M
    assert M.resolve_ssm_backend("pytorch") == "pytorch"
    with pytest.raises(ValueError):
        M.resolve_ssm_backend("cuda_magic")
    import sys
    if not sys.platform.startswith("linux"):
        assert M.resolve_ssm_backend("auto") == "pytorch"      # Windows: always the verified PyTorch scan
    if M._CHUNK_SCAN is None:
        try:
            M.load_mamba_chunk_scan()
        except ImportError:
            with pytest.raises(ImportError):                    # explicit request never falls back silently
                M.resolve_ssm_backend("mamba_ssm")


def test_equivalence_verdict_records_tier():
    """D-53: the equivalence report names the tier that passed (strict / relaxed / none)."""
    from scripts.verify_mamba2_equivalence import verdict

    def rep(scan_abs, scan_rel, logit, grad_rel):
        return verdict({"forward": {"max_abs": scan_abs, "rel": scan_rel}},
                       {"fp32": {"logits_max_abs": logit, "grad_max_rel": grad_rel}})
    assert rep(1e-6, 1e-6, 1e-6, 1e-6)["tier_passed"] == "strict"
    v = rep(1e-4, 5e-4, 5e-4, 5e-3)
    assert v["tier_passed"] == "relaxed" and v["tolerance"] and not v["strict"]
    assert rep(1e-4, 5e-4, 5e-4, 5e-2)["tier_passed"] == "none"          # gradient rel err > 1e-2
    assert rep(1e-2, 2e-3, 5e-4, 5e-3)["tier_passed"] == "none"          # scan rel err > 1e-3


def _fake_official(x, dt, A, B, C, chunk_size, **kw):
    """Stand-in with the documented mamba_chunk_scan_combined semantics (x (b,l,h,p), dt (b,l,h), A (h,),
    B/C (b,l,g=1,n)), implemented with our own scan - tests the adapter plumbing, not the kernel."""
    from src.models.ecg_mamba2 import ssd_scan
    assert B.shape[2] == 1 and C.shape[2] == 1 and x.is_contiguous() and dt.dim() == 3 and A.dim() == 1
    return ssd_scan(x * dt[..., None], A * dt, B[:, :, 0], C[:, :, 0], chunk_size)


def test_mamba_ssm_adapter_plumbing_with_fake_kernel(monkeypatch):
    from src.models import ecg_mamba2 as M
    from src.models.common import count_params
    monkeypatch.setattr(M, "_CHUNK_SCAN", _fake_official)
    torch.manual_seed(0)
    ref = M.ECGBiMamba2(ssm_backend="pytorch").eval()
    off = M.ECGBiMamba2(ssm_backend="mamba_ssm").eval()
    assert off.resolved_backend == "mamba_ssm" and ref.resolved_backend == "pytorch"
    assert count_params(ref) == count_params(off) == 1_621_045
    off.load_state_dict(ref.state_dict())                      # identical parameter layout
    x = torch.randn(2, 12, 1000)
    assert torch.allclose(ref(x), off(x), atol=1e-6)


# ============================================================ 4. cloud bundle (D-50/D-51)
def _git(repo, *args):
    from cloud.build_bundle import git_exe
    subprocess.run([git_exe(), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=repo,
                   check=True, capture_output=True)


@pytest.fixture
def mini_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "cloud").mkdir(parents=True)
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("x = 1\n")
    (repo / "cloud" / "split_checksums.json").write_text('{"schema": 1}\n')
    (repo / ".gitignore").write_text("data/\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_build_bundle_clean_archive_and_manifest(mini_repo, tmp_path):
    from cloud.build_bundle import MANIFEST_NAME, build_bundle, verify_tree_against_manifest
    from src.utils.run_io import bundle_git_info
    out = build_bundle(mini_repo, tmp_path / "dist")
    head = subprocess.run([__import__("cloud.build_bundle", fromlist=["git_exe"]).git_exe(), "rev-parse", "HEAD"],
                          cwd=mini_repo, capture_output=True, text=True).stdout.strip()
    assert out.name == f"ecg_bundle_{head[:12]}.tar.gz"
    ex = tmp_path / "ex"
    with tarfile.open(out) as tf:
        tf.extractall(ex, filter="data")
    man = json.loads((ex / MANIFEST_NAME).read_text())
    assert man["commit"] == head and man["dirty"] is False
    assert set(man["files"]) == {".gitignore", "src/a.py", "cloud/split_checksums.json"}
    for rel, sha in man["files"].items():
        assert hashlib.sha256((ex / rel).read_bytes()).hexdigest() == sha
    assert man["split_checksums_sha256"] == man["files"]["cloud/split_checksums.json"]
    assert verify_tree_against_manifest(ex, man) == {"modified": [], "missing": []}
    info = bundle_git_info(ex)                                 # cloud provenance: bundle commit, clean
    assert info["commit"] == head and info["dirty"] is False and info["provenance"] == "bundle"
    (ex / "src" / "a.py").write_text("x = 2\n")                # any edit on the cloud -> dirty
    assert bundle_git_info(ex)["dirty"] is True
    assert verify_tree_against_manifest(ex, man)["modified"] == ["src/a.py"]


def test_build_bundle_rejects_dirty_tree_unless_forced(mini_repo, tmp_path):
    from cloud.build_bundle import BundleError, build_bundle
    (mini_repo / "src" / "a.py").write_text("x = 3\n")
    with pytest.raises(BundleError, match="dirty"):
        build_bundle(mini_repo, tmp_path / "dist")
    out = build_bundle(mini_repo, tmp_path / "dist", force_dirty=True)
    assert out.name.endswith("_DIRTY.tar.gz")
    with tarfile.open(out) as tf:
        man = json.loads(tf.extractfile("BUNDLE_MANIFEST.json").read())
        assert man["dirty"] is True and tf.extractfile("src/a.py").read() == b"x = 1\n"  # HEAD, not the edit


def test_build_bundle_requires_committed_checksums(mini_repo, tmp_path):
    from cloud.build_bundle import BundleError, build_bundle
    _git(mini_repo, "rm", "-q", "cloud/split_checksums.json")
    _git(mini_repo, "commit", "-q", "-m", "drop")
    with pytest.raises(BundleError, match="split_checksums"):
        build_bundle(mini_repo, tmp_path / "dist")


# ============================================================ 5. data/split parity manifest (D-50)
def test_committed_split_checksums_match_local_data_exactly():
    from src.data.split_checksums import compare, compute_split_checksums
    stored = json.loads((ROOT / "cloud" / "split_checksums.json").read_text())
    assert set(stored["ptbxl"]) == {"train", "val"}            # Fold 10 never fingerprinted
    assert all(set(v) == {"train", "val"} for v in stored["nstdb"].values())
    assert stored["ptbxl"]["train"]["n_records"] == 17084 and stored["ptbxl"]["val"]["n_records"] == 2146
    rep = compare(stored, compute_split_checksums())
    assert rep["exact"], rep["mismatches"][:3]


def test_split_compare_exact_near_and_mismatch():
    from src.data.split_checksums import compare, fingerprint
    a = np.arange(10, dtype=np.float32)
    exp = {"x": fingerprint(a)}
    assert compare(exp, {"x": fingerprint(a.copy())})["exact"]
    b = a.copy(); b[3] = np.nextafter(b[3], np.float32(10))     # last-bit difference
    r = compare(exp, {"x": fingerprint(b)})
    assert not r["exact"] and r["near"]
    c = a.copy(); c[3] += 1.0
    r = compare(exp, {"x": fingerprint(c)})
    assert not r["exact"] and not r["near"]


# ============================================================ 6. cloud-run import harness (D-51)
def _head():
    from cloud.build_bundle import git_exe
    return subprocess.run([git_exe(), "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _synthetic_run(d: Path, commit: str, n=300, seed=0):
    from src.evaluation.report import build_thresholds, build_val_metrics
    from src.utils import run_io
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, (n, 5)).astype(np.float32)
    preds = {}
    for cond, noise in (("clean", 0.8), ("mixed_snr", 1.6)):
        lg = ((y * 2 - 1) * 1.5 + rng.normal(0, noise, y.shape)).astype(np.float32)
        preds[cond] = {"logits": lg, "probs": expit(lg).astype(np.float32)}
    run_io.save_val_preds(d, np.arange(n) + 1000, np.repeat(np.arange(n // 2), 2), y, preds)
    vp = run_io.load_val_preds(d)
    thr = build_thresholds(vp, n_boot=20, seed=0)
    run_io.write_json(d / "thresholds_fold9.json", thr)
    run_io.write_json(d / "val_metrics.json", build_val_metrics(vp, thr, n_boot=20, seed=0, ci_conditions=("clean",),
                                                                subset_conditions=("clean",)))
    cfg = {"eval": {"n_boot": 20, "bootstrap_seed": 0, "ci_conditions": ["clean"], "subset_conditions": ["clean"]}}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    run_io.write_json(d / "env_meta.json", {"commit": commit, "dirty": False, "seed": 42})
    (d / "train_history.csv").write_text("epoch,train_loss\n1,0.5\n")
    torch.save({"w": torch.zeros(1)}, d / "best.pt")


def _export(tmp_path, mutate=None, audit=False, commit=None, name="exp.tar.gz") -> Path:
    stage = tmp_path / "stage"
    rd = stage / "results" / "runs" / "final_s4d_clean_bce_s42"
    _synthetic_run(rd, commit or _head())
    (stage / "configs" / "tuned").mkdir(parents=True)
    (stage / "configs" / "tuned" / "s4d_clean.yaml").write_text("optim: {lr: 0.001}\n")
    if audit:
        (stage / "logs").mkdir()
        (stage / "logs" / "test_unlock_audit.log").write_text("x\n")
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    man = {"schema": 1, "bundle_commit": commit or _head(), "audit_log_present": audit,
           "files": {p.relative_to(stage).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    if mutate:
        mutate(stage, man)
    (stage / "EXPORT_MANIFEST.json").write_text(json.dumps(man))
    out = tmp_path / name
    with tarfile.open(out, "w:gz") as tf:
        for p in sorted(q for q in stage.rglob("*") if q.is_file()):
            tf.add(p, arcname=p.relative_to(stage).as_posix())
    return out


def _validate(archive, tmp_path):
    from scripts.import_cloud_runs import safe_extract, validate
    dest = tmp_path / ("x_" + archive.stem.replace(".", "_"))
    names = safe_extract(archive, dest)
    return validate(dest, names)


def test_import_accepts_valid_export(tmp_path):
    rep = _validate(_export(tmp_path), tmp_path)
    assert rep["ok"], rep["errors"]
    assert rep["runs"] == {"final_s4d_clean_bce_s42": "ok"}


def test_import_catches_corrupted_metrics(tmp_path):
    def corrupt(stage, man):
        p = stage / "results/runs/final_s4d_clean_bce_s42/val_metrics.json"
        vm = json.loads(p.read_text())
        vm["conditions"]["clean"]["clean_fold9"]["auroc"]["macro"] += 1e-3          # valid hash, wrong number
        p.write_text(json.dumps(vm))
        man["files"]["results/runs/final_s4d_clean_bce_s42/val_metrics.json"] = hashlib.sha256(p.read_bytes()).hexdigest()
    rep = _validate(_export(tmp_path, corrupt), tmp_path)
    assert not rep["ok"] and any("round trip" in e for e in rep["errors"])


def test_import_catches_missing_file_tampering_dirty_and_unknown_commit(tmp_path):
    def drop_ckpt(stage, man):
        (stage / "results/runs/final_s4d_clean_bce_s42/best.pt").unlink()
        man["files"].pop("results/runs/final_s4d_clean_bce_s42/best.pt")
    rep = _validate(_export(tmp_path / "a", drop_ckpt), tmp_path / "a")
    assert any("missing best.pt" in e for e in rep["errors"])

    def tamper(stage, man):
        (stage / "configs/tuned/s4d_clean.yaml").write_text("optim: {lr: 0.5}\n")   # manifest hash now stale
    rep = _validate(_export(tmp_path / "b", tamper), tmp_path / "b")
    assert any("sha256 mismatch" in e for e in rep["errors"])

    def dirty(stage, man):
        p = stage / "results/runs/final_s4d_clean_bce_s42/env_meta.json"
        p.write_text(json.dumps({"commit": man["bundle_commit"], "dirty": True}))
        man["files"]["results/runs/final_s4d_clean_bce_s42/env_meta.json"] = hashlib.sha256(p.read_bytes()).hexdigest()
    rep = _validate(_export(tmp_path / "c", dirty), tmp_path / "c")
    assert any("dirty=True" in e for e in rep["errors"])

    rep = _validate(_export(tmp_path / "d", commit="0" * 40), tmp_path / "d")
    assert any("not found in local git history" in e for e in rep["errors"])


def test_import_rejects_fold10_unlock_artifact(tmp_path):
    rep = _validate(_export(tmp_path, audit=True), tmp_path)
    assert not rep["ok"] and any("seal" in e for e in rep["errors"])


def test_import_rejects_unsafe_archive(tmp_path):
    from scripts.import_cloud_runs import ImportErrorReport, safe_extract
    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(bad, "w:gz") as tf:
        info = tarfile.TarInfo("../escape.txt"); info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ImportErrorReport, match="unsafe"):
        safe_extract(bad, tmp_path / "out")


# ============================================================ 7. runner guards + notebook + 6-model table
def test_cloud_runner_guards(monkeypatch, tmp_path):
    import cloud.run_cloud_phase4 as R
    monkeypatch.setattr(R, "CLOUD_LOGS", tmp_path / "cloud_logs")   # never write runner logs into the repo
    with pytest.raises(SystemExit, match="allow-sealed-test"):
        R.guard_seal(["--model", "s4d", "--allow-sealed-test"])
    args = R.parse(["--model", "bimamba2", "--stage", "hpo"])
    t4 = {"precision_plan": {"name": "fp16", "requested": "auto", "reason": "auto: SM 7.5", "use_scaler": True,
                             "capability": "7.5", "matches_protocol": False}}
    with pytest.raises(SystemExit, match="deviates"):
        R.check_precision(t4, args)
    args.accept_precision_deviation = True
    assert R.check_precision(t4, args) == "fp16"
    pre = R.parse(["--model", "bimamba2", "--stage", "preflight"])
    assert R.check_precision(t4, pre) == "fp16"                        # preflight trains nothing
    # finals guards, independent of which tuned configs the repo holds (S4D's are committed since Phase 4B-1a)
    fake_root = tmp_path / "root"
    monkeypatch.setattr(R, "ROOT", fake_root)
    fin = R.parse(["--model", "s4d", "--stage", "finals"])
    with pytest.raises(SystemExit, match="tuned configs missing"):
        R.run_finals(fin, {}, {"files": {}})
    (fake_root / "configs" / "tuned").mkdir(parents=True)
    for r in ("clean", "noise_aware"):
        (fake_root / "configs" / "tuned" / f"s4d_{r}.yaml").write_text("x: 1\n")
    with pytest.raises(SystemExit, match="not in the bundle"):                # present but not committed/bundled
        R.run_finals(fin, {}, {"files": {}})
    assert "ECG_SSM_BACKEND" not in R.stage_env("bf16", "n/a")
    assert R.stage_env("bf16", "mamba_ssm")["ECG_SSM_BACKEND"] == "mamba_ssm"
    assert not (ROOT / "logs" / "cloud").exists()


def test_runner_export_passes_import_validation(monkeypatch, tmp_path):
    """The archive written by the runner's own export() must validate, even with a stale manifest and a live
    runner.log in logs/cloud (regression: both were hashed before being rewritten/appended)."""
    import argparse
    import cloud.run_cloud_phase4 as R
    stage = tmp_path / "stage"
    _synthetic_run(stage / "results" / "runs" / "final_s4d_clean_bce_s42", _head())
    (stage / "logs" / "cloud").mkdir(parents=True)
    (stage / "logs" / "cloud" / "EXPORT_MANIFEST.json").write_text('{"stale": true}')
    monkeypatch.setattr(R, "ROOT", stage)
    monkeypatch.setattr(R, "CLOUD_LOGS", stage / "logs" / "cloud")
    monkeypatch.setattr(R, "AUDIT", stage / "logs" / "test_unlock_audit.log")
    R.log("earlier runner output")
    out = R.export(argparse.Namespace(model="s4d", stage="finals"), {"commit": _head()}, {})
    rep = _validate(out, tmp_path)
    assert rep["ok"], rep["errors"]
    assert rep["runs"] == {"final_s4d_clean_bce_s42": "ok"}
    with tarfile.open(out) as tf:
        assert sum(n.endswith("EXPORT_MANIFEST.json") for n in tf.getnames()) == 1


def test_install_keeps_platform_torch_and_installs_only_missing():
    """Phase 4B-2a (D-56): never overwrite Colab's CUDA torch; install only missing lock-file packages."""
    import cloud.run_cloud_phase4 as R
    assert R.torch_action("2.9.0+cu126", "12.6") == "keep"
    assert R.torch_action("2.11.0+cu128", "12.8") == "keep"
    assert R.torch_action("2.3.1+cu121", "12.1") == "install"          # too old
    assert R.torch_action("2.9.0+cpu", None) == "install"              # CPU-only build
    assert R.torch_action(None, None) == "install"                     # absent
    pins = ["torch==2.11.0+cu128", "numpy==2.5.5", "wfdb==5.14.0", "optuna==5.1.0", "sympy==1.14.0",
            "typing_extensions==4.16.0", "colorama==0.4.6", "scipy==1.18.1"]
    have = {"torch": "2.9.0+cu126", "numpy": "2.0.2", "sympy": "1.13.1", "typing-extensions": "4.12.2",
            "scipy": "1.18.1"}
    todo, rep = R.plan_install(pins, have)
    assert todo == ["wfdb==5.14.0", "optuna==5.1.0"]
    assert rep["torch"]["action"] == rep["sympy"]["action"] == rep["typing-extensions"]["action"] == "never_touch"
    assert rep["numpy"]["action"] == "keep_platform" and rep["scipy"]["action"] == "ok"
    todo_all, rep_all = R.plan_install(pins, have, pin_all=True)
    assert todo_all == ["numpy==2.5.5", "wfdb==5.14.0", "optuna==5.1.0"]   # torch-coupled still untouched
    assert not any(p.split("==")[0].lower() in ("torch", "sympy", "typing_extensions", "colorama") for p in todo_all)
    args = R.parse(["--model", "bimamba2", "--stage", "preflight"])
    assert args.pin_all is False and args.mamba_install_timeout == R.MAMBA_INSTALL_TIMEOUT


def test_runner_sh_timeout_kills_and_is_nonfatal(monkeypatch, tmp_path):
    import cloud.run_cloud_phase4 as R
    monkeypatch.setattr(R, "CLOUD_LOGS", tmp_path / "cloud_logs")
    t0 = time.perf_counter()
    rc = R.sh([sys.executable, "-c", "import time; time.sleep(60)"], check=False, timeout=2,
              log_file=tmp_path / "cloud_logs" / "x.log")
    assert rc == R.TIMEOUT_RC and time.perf_counter() - t0 < 30
    assert R.sh([sys.executable, "-c", "pass"], check=False, timeout=60) == 0
    with pytest.raises(SystemExit, match="command failed"):
        R.sh([sys.executable, "-c", "raise SystemExit(3)"])


def test_drive_snapshot_roundtrip_skip_empty_and_rotation(monkeypatch, tmp_path):
    """Resume snapshots (Drive backup): consistent SQLite copy, skipped while empty, newest 3 kept, restorable
    without clobbering the new session's logs, never containing a Fold-10 audit file."""
    import sqlite3
    import cloud.run_cloud_phase4 as R
    src = tmp_path / "src"
    monkeypatch.setattr(R, "ROOT", src)
    monkeypatch.setattr(R, "CLOUD_LOGS", src / "logs" / "cloud")
    drive = tmp_path / "drive"
    (src / "logs" / "cloud").mkdir(parents=True)
    (src / "logs" / "cloud" / "runner.log").write_text("session 1\n")
    assert R.snapshot("bimamba2", drive) is None and not list(drive.glob("*"))   # nothing resumable yet
    (src / "results" / "hpo" / "trials" / "bimamba2_noise_aware_t000").mkdir(parents=True)
    (src / "results" / "hpo" / "trials" / "bimamba2_noise_aware_t000" / "train_history.csv").write_text("epoch\n1\n")
    con = sqlite3.connect(src / "results" / "hpo" / "bimamba2_noise_aware.db")
    con.execute("create table trials (n int, v real)")
    con.executemany("insert into trials values (?, ?)", [(0, 0.9), (1, 0.91)])
    con.commit()                                       # connection left open, as a live Optuna process would
    (src / "results" / "hpo" / "s4d_noise_aware.db").write_bytes(b"other model")   # not part of this snapshot
    snaps = []
    for i in range(4):
        snaps.append(R.snapshot("bimamba2", drive, now=R.dt.datetime(2026, 12, 5, 10, 0, i)))
    con.close()
    kept = sorted(p.name for p in drive.glob("resume_snapshot_bimamba2_*.tar.gz"))
    assert kept == [s.name for s in snaps[1:]] and not list(drive.glob("*.partial"))
    with tarfile.open(snaps[-1]) as tf:
        names = tf.getnames()
    assert "results/hpo/bimamba2_noise_aware.db" in names and "SNAPSHOT_INFO.json" in names
    assert "results/hpo/s4d_noise_aware.db" not in names and not any("test_unlock_audit" in n for n in names)
    # restore into a fresh "runtime"
    dst = tmp_path / "dst"
    monkeypatch.setattr(R, "ROOT", dst)
    monkeypatch.setattr(R, "CLOUD_LOGS", dst / "logs" / "cloud")
    (dst / "logs" / "cloud").mkdir(parents=True)
    (dst / "logs" / "cloud" / "runner.log").write_text("session 2\n")
    R.restore(str(snaps[-1]))
    rows = sqlite3.connect(dst / "results" / "hpo" / "bimamba2_noise_aware.db").execute(
        "select n, v from trials order by n").fetchall()
    assert rows == [(0, 0.9), (1, 0.91)]
    assert (dst / "logs" / "cloud" / "runner.log").read_text().startswith("session 2\n")   # not overwritten
    assert (dst / "logs" / "cloud" / "prev_runner.log").read_text() == "session 1\n"
    assert not (dst / "SNAPSHOT_INFO.json").exists()
    assert (dst / "results" / "hpo" / "trials" / "bimamba2_noise_aware_t000" / "train_history.csv").exists()


def test_notebook_is_valid_and_never_unseals():
    nb = json.loads((ROOT / "cloud" / "phase4_ssm_runner.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 8
    code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "run_cloud_phase4.py" in code and "allow-sealed-test" not in code and "allow_sealed_test" not in code
    # Phase 4B-2a: optional Drive backup, on by default, snapshots via the runner, exports copied to Drive
    assert 'USE_GOOGLE_DRIVE = True' in code and "drive.mount" in code and "--snapshot-to" in code
    assert "ecg_phase4_{MODEL}" in code and "copy2(f, DRIVE_DIR)" in code
    assert "pip install" not in code and "torch==" not in code          # installs only via the runner policy
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            import ast
            ast.parse("\n".join(l for l in "".join(c["source"]).splitlines() if not l.startswith("!")))


def test_compare_baselines_extends_to_six_architectures(tmp_path):
    from experiments import compare_baselines as CB
    tables = ROOT / "results" / "tables"
    pairs = [("resnet1d18", "phase3a1", "resnet18"), ("tcn", "phase3a2", "tcn"),
             ("transformer1d", "phase3b1", "transformer1d"), ("bilstm", "phase3b2", "bilstm")]
    for m, t, s in pairs:
        shutil.copy(tables / f"{t}_val_{s}.csv", tmp_path)
    for s in ("s4d", "bimamba2"):                              # stand-ins until Phase 4B tables exist
        shutil.copy(tables / "phase3b2_val_bilstm.csv", tmp_path / f"fake4b_val_{s}.csv")
    pairs += [("s4d", "fake4b", "s4d"), ("bimamba2", "fake4b", "bimamba2")]
    CB.main(["--out", "six", "--tables-dir", str(tmp_path)] + [a for p in pairs for a in ("--pair", ":".join(p))])
    md = (tmp_path / "six.md").read_text(encoding="utf-8")
    header = next(line for line in md.splitlines() if line.startswith("| Metric |"))
    assert header.count("|") - 1 == 1 + 12                    # 6 models x 2 regimes
    assert "band-passed inputs, clean_fold9_bp thresholds (D-46)" in md
    import pandas as pd
    d = pd.read_csv(tmp_path / "six.csv")
    assert set(d.model) == {p[0] for p in pairs}
    assert not d[(d.metric == "sens_at_thr") & (d.view == "mixed_-6dB_bp") & (d.policy == "clean_fold9_bp")].empty

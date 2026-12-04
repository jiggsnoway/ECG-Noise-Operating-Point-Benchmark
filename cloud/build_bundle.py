"""Build the self-contained cloud bundle from a committed git snapshot (Phase 4A, D-50/D-51).

  python cloud/build_bundle.py                 # -> cloud/dist/ecg_bundle_<commit12>.tar.gz

The bundle is `git archive HEAD` (tracked files only: code, configs, frozen NSTDB partitions,
cloud/split_checksums.json; never data, checkpoints, runs or Optuna DBs) plus BUNDLE_MANIFEST.json:

  commit                  full HEAD hash, recorded as `commit` in every cloud run's env_meta.json
  dirty                   always false for a real bundle (a dirty working tree is refused)
  files                   sha256 of every archived file; on the cloud, any modified or deleted file makes
                          env_meta.json report dirty=true (the bundle equivalent of `git status --porcelain`)
  split_checksums_sha256  hash of cloud/split_checksums.json (data parity manifest)

A dirty tree is refused unless --force-dirty is given (unit tests only). Even then the archive holds
HEAD, not the uncommitted edits, and the manifest is marked dirty=true so no run from it can pass the
import provenance check.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GIT_FALLBACK = r"C:\Program Files\Git\cmd\git.exe"
MANIFEST_NAME = "BUNDLE_MANIFEST.json"
CHECKSUMS_REL = "cloud/split_checksums.json"
SCHEMA = 1


class BundleError(RuntimeError):
    pass


def git_exe() -> str:
    exe = shutil.which("git")
    if exe:
        return exe
    if Path(GIT_FALLBACK).exists():
        return GIT_FALLBACK
    raise BundleError("git not found")


def _git(repo: Path, *args: str, binary: bool = False):
    r = subprocess.run([git_exe(), *args], cwd=repo, capture_output=True, timeout=120)
    if r.returncode != 0:
        raise BundleError(f"git {' '.join(args)} failed: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout if binary else r.stdout.decode().strip()


def build_bundle(repo: Path = REPO, out_dir: Path | None = None, force_dirty: bool = False,
                 require_checksums: bool = True) -> Path:
    repo = Path(repo)
    out_dir = Path(out_dir) if out_dir else repo / "cloud" / "dist"
    status = _git(repo, "status", "--porcelain")
    dirty = bool(status.strip())
    if dirty and not force_dirty:
        raise BundleError("working tree is dirty; commit first (D-41). Uncommitted changes:\n" + status)
    commit = _git(repo, "rev-parse", "HEAD")
    # core.autocrlf=false: archive the committed blobs byte-for-byte (no CRLF smudging on Windows checkouts)
    raw = _git(repo, "-c", "core.autocrlf=false", "archive", "--format=tar", "HEAD", binary=True)

    files: dict[str, str] = {}
    members: list[tuple[tarfile.TarInfo, bytes | None]] = []
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as src:
        for m in src.getmembers():
            if m.name == "pax_global_header":
                continue
            data = src.extractfile(m).read() if m.isfile() else None
            if m.isfile():
                files[m.name] = hashlib.sha256(data).hexdigest()
            members.append((m, data))
    if require_checksums and CHECKSUMS_REL not in files:
        raise BundleError(f"{CHECKSUMS_REL} is not committed; run `python -m src.data.split_checksums --write "
                          f"{CHECKSUMS_REL}` and commit it first")
    manifest = {
        "schema": SCHEMA, "commit": commit, "dirty": dirty, "built_from_dirty_tree": dirty,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "split_checksums_sha256": files.get(CHECKSUMS_REL), "n_files": len(files), "files": files,
        "fold10_policy": "sealed: --allow-sealed-test is never passed; logs/test_unlock_audit.log must not exist",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"ecg_bundle_{commit[:12]}{'_DIRTY' if dirty else ''}.tar.gz"
    with tarfile.open(out, "w:gz") as dst:
        for m, data in members:
            dst.addfile(m, io.BytesIO(data) if data is not None else None)
        blob = json.dumps(manifest, indent=2).encode()
        info = tarfile.TarInfo(MANIFEST_NAME)
        info.size, info.mtime, info.mode = len(blob), int(dt.datetime.now().timestamp()), 0o644
        dst.addfile(info, io.BytesIO(blob))
    return out


def verify_tree_against_manifest(root: Path, manifest: dict) -> dict:
    """Cloud side: compare files on disk with the manifest. Returns {"modified": [...], "missing": [...]}."""
    modified, missing = [], []
    for rel, sha in manifest["files"].items():
        p = Path(root) / rel
        if not p.exists():
            missing.append(rel)
        elif hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            modified.append(rel)
    return {"modified": modified, "missing": missing}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--force-dirty", action="store_true", help="unit tests only; the bundle is marked dirty")
    a = ap.parse_args(argv)
    try:
        out = build_bundle(REPO, Path(a.out_dir) if a.out_dir else None, a.force_dirty)
    except BundleError as e:
        print(f"REFUSED: {e}")
        return 2
    print(f"bundle: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

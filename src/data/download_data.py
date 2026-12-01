"""Download PTB-XL v1.0.3 (CSV metadata + records100) and MIT-BIH NSTDB v1.0.0 noise records.

Sources are the official PhysioNet open-access endpoints only. Every extracted file is
checked against the SHA256SUMS.txt published with the dataset.

Usage:
    python -m src.data.download_data            # both datasets
    python -m src.data.download_data --only nstdb
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DL_CACHE = RAW / "_downloads"

PTBXL_ZIP_URL = "https://physionet.org/content/ptb-xl/get-zip/1.0.3/"
PTBXL_SUMS_URL = "https://physionet.org/files/ptb-xl/1.0.3/SHA256SUMS.txt"
PTBXL_DIR = RAW / "ptb-xl"
PTBXL_KEEP_FILES = {"ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt", "SHA256SUMS.txt", "RECORDS"}
PTBXL_KEEP_PREFIX = "records100/"

NSTDB_BASE = "https://physionet.org/files/nstdb/1.0.0/"
NSTDB_DIR = RAW / "nstdb"
NSTDB_FILES = ["bw.hea", "bw.dat", "ma.hea", "ma.dat", "em.hea", "em.dat", "SHA256SUMS.txt"]

CHUNK = 1 << 20


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for block in r.iter_content(CHUNK):
                f.write(block)
                bar.update(len(block))
    tmp.replace(dest)


def parse_sums(path: Path) -> dict[str, str]:
    sums = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            sums[parts[1].lstrip("*").strip()] = parts[0].lower()
    return sums


def verify_against_sums(base: Path, sums: dict[str, str], wanted: list[str]) -> list[str]:
    bad = []
    for rel in tqdm(wanted, desc=f"sha256 {base.name}"):
        p = base / rel
        if not p.exists() or sha256(p) != sums[rel]:
            bad.append(rel)
    return bad


def download_ptbxl() -> None:
    PTBXL_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DL_CACHE / "ptb-xl-1.0.3.zip"
    if not zip_path.exists():
        fetch(PTBXL_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        csv_name = next(n for n in names if n.endswith("/ptbxl_database.csv") or n == "ptbxl_database.csv")
        prefix = csv_name[: -len("ptbxl_database.csv")]
        members = []
        for n in names:
            if not n.startswith(prefix) or n.endswith("/"):
                continue
            rel = n[len(prefix):]
            if rel in PTBXL_KEEP_FILES or rel.startswith(PTBXL_KEEP_PREFIX):
                members.append((n, rel))
        for n, rel in tqdm(members, desc="extract ptb-xl"):
            out = PTBXL_DIR / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(n) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
    sums_path = PTBXL_DIR / "SHA256SUMS.txt"
    if not sums_path.exists():
        fetch(PTBXL_SUMS_URL, sums_path)
    sums = parse_sums(sums_path)
    wanted = [k for k in sums if k in PTBXL_KEEP_FILES - {"SHA256SUMS.txt"} or k.startswith(PTBXL_KEEP_PREFIX)]
    bad = verify_against_sums(PTBXL_DIR, sums, wanted)
    print(f"PTB-XL: {len(wanted)} files checked, {len(bad)} mismatches")
    if bad:
        print("First mismatches:", bad[:10])
        sys.exit(1)


def download_nstdb() -> None:
    NSTDB_DIR.mkdir(parents=True, exist_ok=True)
    for fn in NSTDB_FILES:
        dest = NSTDB_DIR / fn
        if not dest.exists():
            fetch(NSTDB_BASE + fn, dest)
    sums = parse_sums(NSTDB_DIR / "SHA256SUMS.txt")
    wanted = [f for f in NSTDB_FILES if f != "SHA256SUMS.txt"]
    bad = verify_against_sums(NSTDB_DIR, sums, wanted)
    print(f"NSTDB: {len(wanted)} files checked, {len(bad)} mismatches")
    if bad:
        print("Mismatches:", bad)
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["ptbxl", "nstdb"], default=None)
    args = ap.parse_args()
    if args.only in (None, "nstdb"):
        download_nstdb()
    if args.only in (None, "ptbxl"):
        download_ptbxl()


if __name__ == "__main__":
    main()

"""Package manuscript/ as an Overleaf upload zip (main.tex, references.bib, sections/, figures/, tables/ at zip root).

Refuses to package unless the manuscript audit passes. The zip is git-ignored.

    python scripts/package_overleaf_zip.py                  # -> manuscript_overleaf.zip in the repo root
    python scripts/package_overleaf_zip.py --out other.zip
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
DEFAULT_OUT = ROOT / "manuscript_overleaf.zip"
TOP_FILES = ["main.tex", "references.bib"]
TOP_DIRS = ["sections", "figures", "tables"]


def build(out: Path) -> Path:
    files = [MS / f for f in TOP_FILES]
    for d in TOP_DIRS:
        files += sorted(p for p in (MS / d).rglob("*") if p.is_file() and not p.name.startswith("_tmp"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            info = zipfile.ZipInfo(p.relative_to(MS).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())   # fixed timestamps -> reproducible zip
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    from scripts.audit_manuscript_numbers import run
    ok, _ = run()
    if not ok:
        print("manuscript audit FAILED; run scripts/audit_manuscript_numbers.py and fix before packaging")
        return 1
    out = build(args.out)
    n = len(zipfile.ZipFile(out).namelist())
    print(f"wrote {out} ({out.stat().st_size} bytes, {n} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

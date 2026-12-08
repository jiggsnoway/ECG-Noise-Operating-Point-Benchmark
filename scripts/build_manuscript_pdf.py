"""Compile manuscript/main.tex to PDF in a temporary build directory and report LaTeX/BibTeX diagnostics.

Runs pdflatex -> bibtex -> pdflatex -> pdflatex on a copy of manuscript/ (no .aux/.bbl/.log enters the repo),
then copies the PDF to manuscript/main.pdf and to ECG_Noise_Robustness_Benchmark_Paper.pdf in the repo root
(both git-ignored). TeX binaries are looked up in $TINYTEX_BIN, then %APPDATA%/TinyTeX/bin/windows, then PATH.

    python scripts/build_manuscript_pdf.py [--keep-build DIR]
Exit 1 on any LaTeX/BibTeX error, undefined citation or reference, or overfull box > 10 pt.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
PDF_OUT = [MS / "main.pdf", ROOT / "ECG_Noise_Robustness_Benchmark_Paper.pdf"]
OVERFULL_LIMIT_PT = 10.0


def tex_bin() -> Path | None:
    cands = [os.environ.get("TINYTEX_BIN"), str(Path(os.environ.get("APPDATA", "")) / "TinyTeX" / "bin" / "windows")]
    for c in cands:
        if c and (Path(c) / ("pdflatex.exe" if os.name == "nt" else "pdflatex")).exists():
            return Path(c)
    found = shutil.which("pdflatex")
    return Path(found).parent if found else None


def run(cmd: list[str], cwd: Path) -> int:
    return subprocess.run(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode


def diagnostics(build: Path) -> dict:
    log = (build / "main.log").read_text(encoding="latin-1")
    blg = (build / "main.blg").read_text(encoding="latin-1") if (build / "main.blg").exists() else ""
    overfull = [(float(m.group(2)), m.group(0).strip()) for m in
                re.finditer(r"Overfull \\([hv])box \(([\d.]+)pt too [a-z]+\)[^\n]*", log)]
    underfull = re.findall(r"Underfull \\[hv]box[^\n]*", log)
    return {
        "latex_errors": re.findall(r"^! .*", log, re.M),
        "undefined_citations": sorted(set(re.findall(r"Citation `([^']+)' .*undefined", log))),
        "undefined_references": sorted(set(re.findall(r"Reference `([^']+)' .*undefined", log))),
        "rerun_needed": "Rerun to get" in log,
        "overfull_gt_limit": [o for o in overfull if o[0] > OVERFULL_LIMIT_PT],
        "overfull_all": overfull,
        "underfull_count": len(underfull),
        "float_warnings": re.findall(r"LaTeX Warning: (?:Float too large|Text page \d+ contains only floats)[^\n]*", log),
        "latex_warnings": re.findall(r"LaTeX Warning: [^\n]*", log),
        "bibtex_errors": int(m.group(1)) if (m := re.search(r"\(There (?:were|was) (\d+) error", blg)) else 0,
        "bibtex_warnings": re.findall(r"^Warning--.*", blg, re.M),
        "pages": int(m.group(1)) if (m := re.search(r"Output written on main\.pdf \((\d+) pages?", log)) else 0,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep-build", type=Path, help="build here and keep the directory (default: temp, deleted)")
    args = ap.parse_args(argv)
    binp = tex_bin()
    if binp is None:
        print("pdflatex not found (set TINYTEX_BIN or install TinyTeX)")
        return 2
    ext = ".exe" if os.name == "nt" else ""
    pdflatex = [str(binp / f"pdflatex{ext}"), "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    bibtex = [str(binp / f"bibtex{ext}"), "main"]
    tmp = None
    if args.keep_build:
        build = args.keep_build
        if build.exists():
            shutil.rmtree(build)
    else:
        tmp = tempfile.mkdtemp(prefix="ms_build_")
        build = Path(tmp) / "manuscript"
    def _ignore(d: str, names: list[str]) -> list[str]:
        top = Path(d).resolve() == MS.resolve()
        return [n for n in names if n.startswith("_tmp") or (top and n in {"main.pdf", "README.md"})]

    shutil.copytree(MS, build, ignore=_ignore)
    try:
        codes = [run(pdflatex, build), run(bibtex, build), run(pdflatex, build), run(pdflatex, build)]
        d = diagnostics(build)
        if not (build / "main.pdf").exists():
            print(f"no PDF produced; return codes {codes}; errors: {d['latex_errors'][:5]}")
            return 1
        for out in PDF_OUT:
            shutil.copyfile(build / "main.pdf", out)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"pdflatex/bibtex return codes: {codes}")
    print(f"pages: {d['pages']}")
    for k in ("latex_errors", "undefined_citations", "undefined_references", "overfull_gt_limit",
              "float_warnings", "bibtex_warnings"):
        print(f"{k}: {len(d[k])}" + "".join(f"\n    {x}" for x in d[k][:20]))
    print(f"bibtex_errors: {d['bibtex_errors']}; rerun_needed: {d['rerun_needed']}; "
          f"overfull (all): {len(d['overfull_all'])}; underfull: {d['underfull_count']}")
    other = [w for w in d["latex_warnings"] if "Citation" not in w and "Reference" not in w]
    print(f"other LaTeX warnings: {len(other)}" + "".join(f"\n    {w}" for w in other[:20]))
    for out in PDF_OUT:
        print(f"wrote {out} ({out.stat().st_size} bytes)")
    bad = (d["latex_errors"] or d["undefined_citations"] or d["undefined_references"] or d["overfull_gt_limit"]
           or d["bibtex_errors"] or any(c != 0 for c in codes))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

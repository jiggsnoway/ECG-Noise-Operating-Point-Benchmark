"""Build the arXiv upload package in arxiv_submission/ from the current manuscript/ (no venue template).

manuscript/ (IEEEtran) stays the single source of text, tables and figures. This script rewrites a copy into the
plain `article` class (11 pt, one column):
  * IEEE-only macros replaced: \\IEEEPARstart, IEEEkeywords, \\appendices, \\markboth;
  * all LaTeX comments stripped (arXiv publishes the source; internal notes stay in the repository);
  * the bibliography is pre-built: arXiv does not run BibTeX, so main.bbl ships with the source.
Then it zips the source (arxiv_submission/arxiv_submission.zip), unpacks the zip into an empty temp folder and
compiles it the way arXiv does (pdflatex only, no BibTeX), and fails on any error, undefined citation or
reference, overfull box > 10 pt, missing file, or stale content.

    python scripts/build_arxiv_package.py
Outputs: arxiv_submission/source/ (tracked), arxiv_submission/arxiv_submission.zip and
arxiv_submission/arxiv_preview.pdf (both git-ignored).
"""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_manuscript_pdf import diagnostics, run, tex_bin  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
OUT = ROOT / "arxiv_submission"
SRC = OUT / "source"
ZIP = OUT / "arxiv_submission.zip"
PREVIEW = OUT / "arxiv_preview.pdf"

TITLE = ("Noise Moves the Operating Point: A Pre-Specified Benchmark of State-Space Models for High-Sensitivity "
         "12-Lead ECG Classification")
REPO_URL = "https://github.com/jiggsnoway/ECG-Noise-Operating-Point-Benchmark"
# strings that must be present, proving the package carries the current (post-Georgia, D-66) manuscript
LANDSCAPE = {"tab2_fold10_6models.tex", "tab6_external_georgia.tex"}  # same two wide tables as the BSPC build
REQUIRED = ["Georgia", "Clopper", "tab:crosswalk", "tab:mi_posthoc", "Ethics and data use",
            "We used Claude while doing the research"]

PREAMBLE = r"""\documentclass[11pt]{article}

\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{cite}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{adjustbox}
\usepackage{rotating}
\usepackage[table]{xcolor}
\usepackage{microtype}
\usepackage{url}
\usepackage[hidelinks]{hyperref}

\graphicspath{{figures/}}

\setcounter{topnumber}{3}
\renewcommand{\topfraction}{0.9}
\renewcommand{\floatpagefraction}{0.8}
\renewcommand{\textfraction}{0.08}

\newcommand{\fartau}{\ensuremath{\mathrm{FAR}_{\tau_{95}}}}
\newcommand{\faroracle}{\ensuremath{\mathrm{FAR}@95\%}}
\newcommand{\NA}{NA}
\newcommand{\dB}{\,dB}
\newcommand{\mdb}[1]{$-$#1\,dB}

\hyphenation{Bi-Mamba Res-Net Trans-former PTB-XL}

\begin{document}

\title{""" + TITLE + r"""}
\author{Jigyashman Hazarika, Prince Kumar and Nyasha Chauhan\thanks{Code, configurations, result tables and the full commit history:
\url{""" + REPO_URL + r"""}. This work received no external funding.}\\[4pt]
{\normalsize Department of Artificial Intelligence and Machine Learning}\\
{\normalsize BMS Institute of Technology and Management, Bengaluru, India}\\
{\normalsize\texttt{24ug1byai019@bmsit.in}, \texttt{24ug1byai065@bmsit.in}, \texttt{24ug1byai247@bmsit.in}}}
\date{}
\maketitle
"""


def strip_comments(text: str) -> str:
    """Drop LaTeX comments but keep a bare % where it ended a line (it suppresses the line-end space)."""
    out = []
    for line in text.split("\n"):
        new = re.sub(r"(?<!\\)%.*$", "%", line)
        if new.strip() == "%":
            continue  # comment-only line: dropping it changes no spacing or paragraph break
        out.append(new)
    return "\n".join(out)


def convert_abstract(text: str) -> str:
    kw = re.search(r"\\begin\{IEEEkeywords\}\s*(.*?)\s*\\end\{IEEEkeywords\}", text, re.S)
    if kw is None:
        raise SystemExit("abstract: IEEEkeywords block not found")
    keywords = " ".join(kw.group(1).split()).rstrip(".")
    text = text[:kw.start()] + "\\medskip\\noindent\\textbf{Keywords:} " + keywords + ".\n" + text[kw.end():]
    return text


def main_body() -> str:
    t = (MS / "main.tex").read_text(encoding="utf-8")
    start = t.index("\\input{sections/00_abstract}")
    end = t.index("\\end{document}")
    body = t[start:end]
    body = body.replace("\\appendices\n", "\\appendix\n")
    if "\\appendix\n" not in body:
        raise SystemExit("main.tex: \\appendices not found")
    return PREAMBLE + "\n" + body + "\\end{document}\n"


def build_source() -> None:
    if SRC.exists():
        shutil.rmtree(SRC)
    SRC.mkdir(parents=True)
    for d in ("sections", "tables", "figures"):
        shutil.copytree(MS / d, SRC / d, ignore=shutil.ignore_patterns("_tmp*"))
    shutil.copyfile(MS / "references.bib", SRC / "references.bib")
    (SRC / "main.tex").write_text(strip_comments(main_body()), encoding="utf-8", newline="\n")
    for f in sorted((SRC / "sections").glob("*.tex")) + sorted((SRC / "tables").glob("*.tex")):
        t = f.read_text(encoding="utf-8")
        if f.name == "00_abstract.tex":
            t = convert_abstract(t)
        t = re.sub(r"\\IEEEPARstart\{(\w)\}\{(\w+)\}", r"\1\2", t)
        if f.name in LANDSCAPE:  # rotate the two widest tables to a landscape page so their text stays legible
            t, n = re.subn(r"\\begin\{table\*\}(\[[^\]]*\])?", lambda _m: "\\begin{sidewaystable}", t)
            t = t.replace("\\end{table*}", "\\end{sidewaystable}")
            t, k = re.subn(r"\\begin\{adjustbox\}\{(max )?width=\\textwidth\}",
                           lambda _m: "\\begin{adjustbox}{width=\\textheight}", t)
            if n != 1 or k != 1:
                raise SystemExit(f"{f.name}: landscape conversion did not match")
        f.write_text(strip_comments(t), encoding="utf-8", newline="\n")
    leftovers = [f.name for f in SRC.rglob("*.tex") if re.search(r"\\IEEE|IEEEkeywords|\\appendices",
                                                                 f.read_text(encoding="utf-8"))]
    if leftovers:
        raise SystemExit(f"IEEE-only macros left in {leftovers}")


def compile_dir(build: Path, bibtex: bool) -> dict:
    binp = tex_bin()
    if binp is None:
        raise SystemExit("pdflatex not found")
    pdflatex = [str(binp / "pdflatex"), "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    codes = [run(pdflatex, build)]
    if bibtex:
        codes.append(run([str(binp / "bibtex"), "main"], build))
    codes += [run(pdflatex, build), run(pdflatex, build)]
    d = diagnostics(build)
    d["codes"] = codes
    return d


def main() -> int:
    OUT.mkdir(exist_ok=True)
    build_source()
    tmp = Path(tempfile.mkdtemp(prefix="arxiv_"))
    ok = True
    try:
        # 1) full build (with BibTeX) only to produce main.bbl for the package
        b1 = tmp / "bib"
        shutil.copytree(SRC, b1)
        d1 = compile_dir(b1, bibtex=True)
        if not (b1 / "main.bbl").exists():
            print("BibTeX produced no main.bbl")
            return 1
        shutil.copyfile(b1 / "main.bbl", SRC / "main.bbl")
        # 2) zip exactly what arXiv receives
        if ZIP.exists():
            ZIP.unlink()
        with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(SRC.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(SRC).as_posix())
        # 3) unpack into an empty folder and compile as arXiv does: pdflatex only, no BibTeX
        b2 = tmp / "arxiv"
        b2.mkdir()
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(b2)
            names = z.namelist()
        d2 = compile_dir(b2, bibtex=False)
        if (b2 / "main.pdf").exists():
            shutil.copyfile(b2 / "main.pdf", PREVIEW)
        else:
            ok = False
        problems = {k: d2[k] for k in ("latex_errors", "undefined_citations", "undefined_references",
                                       "overfull_gt_limit") if d2[k]}
        missing = re.findall(r"(?:File|Package \w+ Error: File) `([^']+)' not found", (b2 / "main.log").read_text("latin-1"))
        text = "\n".join((SRC / n).read_text(encoding="utf-8", errors="replace") for n in names if n.endswith(".tex"))
        absent = [s for s in REQUIRED if s not in text]
        comments = [n for n in names if n.endswith(".tex") and re.search(r"(?<!\\)%[^\n]", (SRC / n).read_text("utf-8"))]
        print(f"bib build codes {d1['codes']}; arXiv-style build codes {d2['codes']}; pages {d2['pages']}; "
              f"files in zip {len(names)}; zip {ZIP.stat().st_size // 1024} KB")
        for label, v in (("problems", problems), ("missing files", missing), ("stale: absent", absent),
                         ("comments left in", comments)):
            if v:
                print(f"  {label}: {v}")
                ok = False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ARXIV PACKAGE PASSED" if ok else "ARXIV PACKAGE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

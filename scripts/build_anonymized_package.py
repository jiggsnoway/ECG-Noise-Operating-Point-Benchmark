"""Build double-anonymized copies of the IEEE manuscript and the BSPC package in submission_anonymized/.

Neither target venue needs this today (BSPC states single anonymized review; most IEEE journals, J-BHI
included, use single-anonymous review). It exists for a venue that asks for double-anonymized files.
Works on the generated sources only (manuscript/ and submission_bspc/), never edits them, and rewrites a copy:
  * author names, e-mails and affiliation removed; the CRediT statement moves to the title page;
  * repository and release URLs replaced by a withheld-for-review note (the links go on the title page);
  * author-specific wording already plural (three authors), so no rewording is needed.
Then it compiles every PDF, scans PDF text, PDF metadata and the LaTeX sources for identifying strings,
and writes a separate title page with the author details.

    python scripts/build_anonymized_package.py          # build + scan
    python scripts/build_anonymized_package.py --check  # scan the existing outputs only
Exit 1 on any compile error, undefined reference, or identifying string.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_bspc_package as bspc  # noqa: E402
from build_manuscript_pdf import diagnostics, run, tex_bin  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
OUT = ROOT / "submission_anonymized"
IEEE_SRC = OUT / "ieee_source"
BSPC_SRC = OUT / "bspc_source"
SUPP_SRC = OUT / "bspc_supplementary_source"
TP_SRC = OUT / "title_page_source"

REPO_URL = bspc.REPO_URL
RELEASE_URL = bspc.RELEASE_URL
IEEE_EMAIL = "24ug1byai019@bmsit.in"
FORBIDDEN = [bspc.AUTHOR, "Hazarika", "Jigyashman", "jiggsnoway", "Prince Kumar", "Nyasha", "Chauhan", "24ug1byai", bspc.EMAIL, IEEE_EMAIL, "bmsit", "BMSIT",
             "BMS Institute", "Bengaluru", "Bangalore", "Karnataka", "AIML",
             "Artificial Intelligence and Machine Learning"]

WITHHELD_FOOTNOTE = r"\footnote{Link withheld for anonymized review; it is given on the separate title page.}"
WITHHELD_REPO_SENTENCE = (
    "Code and reproducibility artifacts, including the full un-squashed commit\n"
    "        history from which the pre-unlock chronology can be checked, will be made public on acceptance; the\n"
    "        link is withheld during anonymized review and given on the separate title page.")
REPO_SENTENCE = re.compile(
    r"Code and reproducibility artifacts, including the full un-squashed commit\s+history from which the "
    r"pre-unlock chronology can be checked, are publicly available at\s+\\url\{" + re.escape(REPO_URL) + r"\}\.")


def sub_once(pattern: str | re.Pattern, repl: str, text: str, what: str, count: int = 1, flags: int = 0) -> str:
    """Replace and fail loudly if the source changed and the pattern no longer matches."""
    rx = pattern if isinstance(pattern, re.Pattern) else re.compile(pattern, flags)
    new, n = rx.subn(lambda _m: repl, text)
    if n < count:
        raise SystemExit(f"anonymization rule did not match ({what}): expected {count}, got {n}")
    return new


def common(text: str, where: str) -> str:
    text = text.replace(r"\footnote{\url{" + RELEASE_URL + "}}", WITHHELD_FOOTNOTE)
    if REPO_SENTENCE.search(text):
        text = sub_once(REPO_SENTENCE, WITHHELD_REPO_SENTENCE, text, f"{where}: repository sentence")
    return text


# ---------------------------------------------------------------------------------------------- IEEE
IEEE_AUTHOR = re.compile(r"\\author\{.*?\n\}\n", re.S)
IEEE_AUTHOR_NEW = (
    "\\author{Anonymous Author(s)%\n"
    "\\thanks{This work received no external funding.}%\n"
    "\\thanks{Code, configurations and result tables will be made public on acceptance; the repository link is\n"
    "withheld during anonymized review.}%\n"
    "}\n")


def anonymize_ieee(dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(MS, dst, ignore=shutil.ignore_patterns("main.pdf", "README.md", "_tmp*"))
    main = dst / "main.tex"
    t = main.read_text(encoding="utf-8")
    t = sub_once(IEEE_AUTHOR, IEEE_AUTHOR_NEW, t, "IEEE author block")
    main.write_text(t, encoding="utf-8", newline="\n")
    for f in sorted((dst / "sections").glob("*.tex")):
        s = f.read_text(encoding="utf-8")
        f.write_text(common(s, f.name), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------------------------- BSPC
BSPC_AUTHOR = re.compile(r"\\author\[inst1\]\{.*?country=\{India\}\}\n", re.S)
CREDIT = re.compile(r"\\section\*\{CRediT authorship contribution statement\}.*?(?=\\section\*)", re.S)
DATA_AVAIL = re.compile(r"(\\section\*\{Data and code availability\}\n).*?(?=The datasets are openly available)", re.S)
DATA_AVAIL_NEW = (
    "Code, configurations, result tables and the full commit history will be made public on acceptance. The\n"
    "external validation protocol was locked and published before any Georgia recording was downloaded, as the\n"
    "release \\texttt{d64-protocol-lock}. The repository and release links are withheld during anonymized review\n"
    "and given on the separate title page. ")


def anonymize_bspc(dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(bspc.FLAT, dst)
    main = dst / "main_bspc.tex"
    t = main.read_text(encoding="utf-8")
    t = sub_once(BSPC_AUTHOR, "", t, "BSPC author block")
    t = sub_once(CREDIT, "", t, "CRediT statement")
    t, n = DATA_AVAIL.subn(lambda m: m.group(1) + DATA_AVAIL_NEW, t, count=1)
    if n != 1:
        raise SystemExit("anonymization rule did not match (data availability)")
    t = common(t, "main_bspc.tex")
    main.write_text(t, encoding="utf-8", newline="\n")


SUPP_AUTHOR = re.compile(r"\\vspace\{10pt\}\n" + re.escape(bspc.AUTHORS_LINE) + r"\\\\\[2pt\]\n.*?\n.*?\n(?=\\end\{center\})")


def anonymize_supp(dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(bspc.SUPP, dst)
    f = dst / "supplementary_bspc.tex"
    t = f.read_text(encoding="utf-8")
    t = sub_once(SUPP_AUTHOR, "", t, "supplement author block")
    f.write_text(common(t, f.name), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------------------------- title page
def title_page(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    tex = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=2.5cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage{{url}}
\usepackage[hidelinks]{{hyperref}}
\begin{{document}}
\sloppy
\begin{{center}}
{{\Large\bfseries {bspc.TITLE}\par}}
\vspace{{14pt}}
{{\large Title page with author details (not for reviewers)\par}}
\end{{center}}
\vspace{{10pt}}
\noindent\textbf{{Authors.}} {bspc.AUTHORS_LINE} (first author: {bspc.AUTHOR})\\
{bspc.DEPT},\\
{bspc.INST}, Bengaluru, Karnataka, India.\\
Corresponding author: {bspc.AUTHOR}, \texttt{{{bspc.EMAIL}}} (institutional e-mail \texttt{{{IEEE_EMAIL}}})\\
Prince Kumar: \texttt{{24ug1byai065@bmsit.in}}\\
Nyasha Chauhan: \texttt{{24ug1byai247@bmsit.in}}

\medskip\noindent\textbf{{CRediT authorship contribution statement.}} {bspc.AUTHOR}: Conceptualization,
Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing (original draft),
Writing (review and editing), Visualization. Prince Kumar: Validation, Writing (review and editing). Nyasha
Chauhan: Visualization, Writing (review and editing). All authors read and approved the final manuscript
and agree to be accountable for all aspects of the work.

\medskip\noindent\textbf{{Funding.}} This research did not receive any specific grant from funding agencies in the
public, commercial, or not-for-profit sectors.

\medskip\noindent\textbf{{Declaration of competing interest.}} The authors declare no known competing financial
interests or personal relationships that could have appeared to influence the work reported in this paper.

\medskip\noindent\textbf{{Links withheld from the anonymized manuscript.}} Code, configurations, result tables and
the full commit history:\\
\url{{{REPO_URL}}}\\
External validation protocol, published as the tagged release \texttt{{d64-protocol-lock}} before any Georgia
recording was downloaded:\\
\url{{{RELEASE_URL}}}
\end{{document}}
"""
    (dst / "main.tex").write_text(tex, encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------------------------- build + scan
def compile_dir(src: Path, main_name: str, pdf_out: Path, bib: bool) -> dict:
    binp = tex_bin()
    if binp is None:
        raise SystemExit("pdflatex not found")
    tmp = Path(tempfile.mkdtemp(prefix="anon_build_"))
    try:
        build = tmp / "b"
        shutil.copytree(src, build)
        if main_name != "main.tex":
            (build / main_name).rename(build / "main.tex")
        pdflatex = [str(binp / "pdflatex"), "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
        codes = [run(pdflatex, build)]
        if bib:
            codes.append(run([str(binp / "bibtex"), "main"], build))
        codes += [run(pdflatex, build), run(pdflatex, build)]
        d = diagnostics(build)
        d["codes"] = codes
        if (build / "main.pdf").exists():
            shutil.copyfile(build / "main.pdf", pdf_out)
        return d
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def pdf_text(pdf: Path) -> str:
    gs = tex_bin() / "rungs.exe"
    if not gs.exists():
        gs = shutil.which("gs") or shutil.which("gswin64c")
    out = subprocess.run([str(gs), "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=txtwrite", "-sOutputFile=-", str(pdf)],
                         capture_output=True, text=True, errors="replace").stdout
    return out + pdf.read_bytes().decode("latin-1")  # raw bytes cover the Info dictionary and XMP metadata


def scan(path: Path, text: str) -> list[str]:
    low = text.lower()
    return [f"{path.relative_to(ROOT)}: '{tok}'" for tok in FORBIDDEN if tok.lower() in low]


PDFS = {
    "IEEE_Manuscript_Anonymized.pdf": (IEEE_SRC, "main.tex", True),
    "BSPC_Manuscript_Anonymized.pdf": (BSPC_SRC, "main_bspc.tex", True),
    "BSPC_Supplementary_Anonymized.pdf": (SUPP_SRC, "supplementary_bspc.tex", False),
}
TITLE_PDF = "Title_Page_With_Author_Details.pdf"


def zip_dir(src: Path, out: Path) -> None:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(src).as_posix())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="scan existing outputs only")
    args = ap.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    ok = True
    if not args.check:
        anonymize_ieee(IEEE_SRC)
        anonymize_bspc(BSPC_SRC)
        anonymize_supp(SUPP_SRC)
        title_page(TP_SRC)
        for name, (src, main_name, bib) in {**PDFS, TITLE_PDF: (TP_SRC, "main.tex", False)}.items():
            d = compile_dir(src, main_name, OUT / name, bib)
            bad = d["latex_errors"] or d["undefined_citations"] or d["undefined_references"] or d["overfull_gt_limit"]
            print(f"[{name}] codes {d['codes']}; pages {d['pages']}; errors {len(d['latex_errors'])}; "
                  f"undefined refs {len(d['undefined_references'])}; undefined cites {len(d['undefined_citations'])}; overfull>10pt {len(d['overfull_gt_limit'])}")
            ok &= not bad
        zip_dir(IEEE_SRC, OUT / "IEEE_LaTeX_Source_Anonymized.zip")
        zip_dir(BSPC_SRC, OUT / "BSPC_LaTeX_Source_Anonymized.zip")
    hits = []
    for name in PDFS:
        p = OUT / name
        if not p.exists():
            hits.append(f"missing {name}")
            continue
        hits += scan(p, pdf_text(p))
    for src in (IEEE_SRC, BSPC_SRC, SUPP_SRC):
        for f in src.rglob("*"):
            if f.is_file() and f.suffix in {".tex", ".bib"}:
                hits += scan(f, f.read_text(encoding="utf-8", errors="replace"))
    for z in OUT.glob("*_Anonymized.zip"):
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                if n.endswith((".tex", ".bib")):
                    hits += scan(z, zf.read(n).decode("utf-8", errors="replace"))
    tp = OUT / TITLE_PDF
    if not tp.exists() or bspc.AUTHOR not in pdf_text(tp):
        hits.append("title page missing or without the author name")
    for h in hits:
        print("  IDENTIFYING:", h)
    ok &= not hits
    print("ANONYMIZED PACKAGE PASSED" if ok else "ANONYMIZED PACKAGE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

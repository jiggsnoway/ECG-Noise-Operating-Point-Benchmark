"""Phase 10 (BSPC): build the Elsevier Biomedical Signal Processing and Control submission package.

Generates, inside submission_bspc/ only (manuscript/ and results/ are read, never written):
  source_flat/main_bspc.tex          elsarticle preprint 12pt, line numbers; body = manuscript/sections/01..06 with
                                     IEEE-only markup removed, figure*/table* -> figure/table, tables inlined
  source_flat/references.bib         byte copy of manuscript/references.bib
  source_flat/fig1..fig6 *.pdf       byte copies of manuscript/figures/ (flat, no subfolders)
  supplementary_source/supplementary_bspc.tex   Appendices S1-S3 with Tables S1-S3 (from the manuscript appendix)
  BSPC_Highlights.{txt,docx}, BSPC_Cover_Letter.{txt,docx}
  BSPC_Manuscript.pdf, BSPC_Supplementary_Material.pdf, BSPC_LaTeX_Source_Flat.zip
LaTeX runs in a temporary directory (no aux files in the repo).

    python scripts/build_bspc_package.py               # sources + documents + compile + zip
    python scripts/build_bspc_package.py --check       # verify tracked sources equal the generated ones
    python scripts/build_bspc_package.py --sources-only
Exit 1 on LaTeX/BibTeX errors, undefined citations/references, overfull boxes > 2 pt or float warnings.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
OUT = ROOT / "submission_bspc"
FLAT = OUT / "source_flat"
SUPP = OUT / "supplementary_source"
OVERFULL_LIMIT_PT = 2.0

TITLE = ("Noise Moves the Operating Point: A Pre-Specified Benchmark of State-Space Models for "
         "High-Sensitivity 12-Lead ECG Classification")
AUTHOR = "Jigyashman Hazarika"              # first and corresponding author
COAUTHORS = [("Prince Kumar", "24ug1byai065@bmsit.in"), ("Nyasha Chauhan", "24ug1byai247@bmsit.in")]
AUTHORS_LINE = "Jigyashman Hazarika, Prince Kumar and Nyasha Chauhan"
EMAIL = "jiggsnoway18@gmail.com"
DEPT = "Department of Artificial Intelligence and Machine Learning"
INST = "BMS Institute of Technology and Management"
REPO_URL = "https://github.com/jiggsnoway/ECG-Noise-Operating-Point-Benchmark"
RELEASE_URL = REPO_URL + "/releases/tag/d64-protocol-lock"
SECTIONS = ["01_introduction", "02_related_work", "03_methods", "04_results", "05_discussion", "06_conclusion"]
FIGURES = ["fig1_snr_degradation.pdf", "fig2_threshold_shift_and_sensitivity.pdf",
           "fig3_single_noise_and_calibration.pdf", "fig4_pareto_efficiency.pdf",
           "fig5_confirmatory_forest.pdf", "fig6_external_georgia.pdf"]
# single-column figure widths (fraction of \textwidth); every figure keeps its aspect ratio
FIG_WIDTH = {"fig1_snr_degradation.pdf": "0.95", "fig2_threshold_shift_and_sensitivity.pdf": "1.0",
             "fig3_single_noise_and_calibration.pdf": "0.95", "fig4_pareto_efficiency.pdf": "1.0",
             "fig5_confirmatory_forest.pdf": "0.95", "fig6_external_georgia.pdf": "1.0"}
# tables that are too wide for portrait single column at a readable size are typeset in landscape
LANDSCAPE = {"tab2_fold10_6models", "tab6_external_georgia"}

# ---- BSPC abstract (<= 250 words; every number is verbatim from docs/MANUSCRIPT_NUMBERS.md) ------------------
ABSTRACT = r"""High-sensitivity ECG classifiers run at fixed decision thresholds but are usually ranked by
clean-data AUROC. We tested whether AUROC predicts false-positive rates when 12-lead ECGs are noisy, whether
selective state-space models (SSMs) lower those rates, and whether the findings hold at another hospital. Six
architectures (ResNet18-1D, TCN, 1D-Transformer, Bi-LSTM, S4D, BiMamba-2) were trained on PTB-XL superclasses,
clean or with noise, under equal tuning budgets and three seeds, and tested with time-disjoint MIT-BIH NSTDB noise
at $-$6 to 24\,dB. The primary endpoint, clean-locked FAR (\fartau{}), is the record-level false-positive rate
at per-class thresholds frozen for 95\% sensitivity on clean validation data. An internally pre-specified 17-test plan was
applied once to PTB-XL Fold 10. At $-$6\,dB, noise-aware BiMamba-2 and ResNet18-1D had similar macro-AUROC
(0.8716 vs 0.8718), but BiMamba-2 had a higher \fartau{} (0.6858 vs 0.5680; $\Delta$ +0.1179, 95\% CI [+0.0646, +0.1433], Holm
$p=0.004$), so the SSM hypothesis was not supported. Noise-aware training lowered $-$6\,dB \fartau{} in every
architecture, by 0.1349 to 0.3041. A second 17-test protocol, adding a reference-free signal-quality (SQI)
threshold router, was published before 8,064 Georgia G12EC records were downloaded and tested zero-shot.
There, noise-aware training again helped all six models, and BiMamba-2 again exceeded
ResNet18-1D in false alarms at similar AUROC ($\Delta$ +0.073). In three pre-specified contrasts, SQI routing lowered $-$6\,dB FAR
by 0.040 to 0.112 but sensitivity fell to 0.906--0.937; FAR on as-recorded ECGs did not rise. Neither
threshold policy kept 95\% sensitivity at the new hospital."""

KEYWORDS = ["Electrocardiogram", "Noise robustness", "State-space models", "False-alarm rate",
            "Operating-point calibration", "External validation"]

PREAMBLE = r"""\documentclass[preprint,12pt]{elsarticle}

\usepackage[a4paper,margin=2.5cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{adjustbox}
\usepackage{rotating}
\usepackage[table]{xcolor}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{lineno}
\usepackage{xurl}
\usepackage[hidelinks]{hyperref}

\journal{Biomedical Signal Processing and Control}

% clean-locked FAR = false-alarm rate at per-class thresholds frozen at 95% sensitivity on clean Fold 9;
% "oracle FAR@95%" (iso-sensitivity) is reserved for the in-sample oracle that re-locks thresholds.
\newcommand{\fartau}{\ensuremath{\mathrm{FAR}_{\tau_{95}}}}
\newcommand{\faroracle}{\ensuremath{\mathrm{FAR}@95\%}}
\newcommand{\NA}{NA}
\newcommand{\dB}{\,dB}
\newcommand{\mdb}[1]{$-$#1\,dB}

\setcounter{topnumber}{3}
\renewcommand{\topfraction}{0.9}
\renewcommand{\floatpagefraction}{0.8}
\renewcommand{\textfraction}{0.08}

\hyphenation{Bi-Mamba Res-Net Trans-former PTB-XL}
\setlength{\emergencystretch}{2em}
"""

FRONTMATTER = r"""\begin{document}

\begin{frontmatter}

\title{%(title)s}

\author[inst1]{%(author)s\corref{cor1}}
\ead{%(email)s}
\author[inst1]{Prince Kumar}
\ead{24ug1byai065@bmsit.in}
\author[inst1]{Nyasha Chauhan}
\ead{24ug1byai247@bmsit.in}
\cortext[cor1]{Corresponding author.}
\affiliation[inst1]{organization={%(dept)s, %(inst)s},
            addressline={Doddaballapur Main Road, Avalahalli, Yelahanka},
            city={Bengaluru},
            postcode={560119},
            state={Karnataka},
            country={India}}

\begin{abstract}
%(abstract)s
\end{abstract}

\begin{keyword}
%(keywords)s
\end{keyword}

\end{frontmatter}

\linenumbers
"""

BACKMATTER = r"""
\section*{CRediT authorship contribution statement}
\textbf{Jigyashman Hazarika:} Conceptualization, Methodology, Software, Validation, Formal analysis,
Investigation, Data curation, Writing -- original draft, Writing -- review \& editing, Visualization.
\textbf{Prince Kumar:} Validation, Writing -- review \& editing.
\textbf{Nyasha Chauhan:} Visualization, Writing -- review \& editing.
All authors read and approved the final manuscript and agree to be accountable for all aspects of the work.

\section*{Declaration of competing interest}
The authors declare that they have no known competing financial interests or personal relationships that could have
appeared to influence the work reported in this paper.

\section*{Funding}
This research did not receive any specific grant from funding agencies in the public, commercial, or
not-for-profit sectors.

\section*{Ethical approval}
Not required. This study performs secondary analysis exclusively on publicly available, de-identified clinical
ECG datasets hosted on PhysioNet (PTB-XL, MIT-BIH Noise Stress Test Database, and the Georgia 12-Lead ECG
Challenge Database). PTB-XL was released with the approval of the Institutional Ethics Committee (PTB-2020-1),
with pseudonymised patient information and shifted recording dates~\cite{wagner2020ptbxl}. Only the three noise
recordings of the MIT-BIH Noise Stress Test Database were used. The Georgia recordings carry no patient
identifier, and no attempt was made to re-identify any individual. All data were used under their licences,
listed in the Acknowledgments.

\section*{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}
We used Claude while doing the research and writing the manuscript. It helped us brainstorm and refine ideas,
think through methods, tighten technical explanations, and clean up the language. We checked everything it gave
us and rewrote it where needed. The methodology, experimental design, implementation, results, and
interpretations are ours, and so is responsibility for the final manuscript. We did not use AI to produce any of
the experimental results reported here.

\section*{Data and code availability}
Code, configurations, result tables and the full commit history are available at
\url{%(repo)s}. The external validation protocol was locked and published before any Georgia recording was
downloaded, as the release \texttt{d64-protocol-lock}
(\url{%(release)s}). The datasets are openly available on PhysioNet: PTB-XL
(\url{https://doi.org/10.13026/kfzx-aw45}), the MIT-BIH Noise Stress Test Database
(\url{https://doi.org/10.13026/C2HS3T}) and the PhysioNet/CinC Challenge 2021 data including Georgia G12EC
(\url{https://doi.org/10.13026/34va-7q14}).

\section*{Acknowledgments}
The authors thank PhysioNet and the creators of the PTB-XL, MIT-BIH Noise Stress Test and Georgia 12-lead ECG
Challenge databases for making these datasets publicly available. PTB-XL (CC BY 4.0), the MIT-BIH Noise Stress
Test Database (ODC-By 1.0) and the PhysioNet/CinC Challenge 2021 data (CC BY 4.0) are distributed by PhysioNet.

\bibliographystyle{elsarticle-num}
\bibliography{references}

\end{document}
"""

SUPP_PREAMBLE = r"""\documentclass[12pt]{article}
%% float placement: no float page for a single small table (avoids half-empty pages)
\renewcommand{\topfraction}{0.9}
\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.8}
\usepackage[a4paper,margin=2.5cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{adjustbox}
\usepackage[table]{xcolor}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{xurl}
\usepackage[hidelinks]{hyperref}

\newcommand{\fartau}{\ensuremath{\mathrm{FAR}_{\tau_{95}}}}
\newcommand{\faroracle}{\ensuremath{\mathrm{FAR}@95\%%}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thesection}{S\arabic{section}}
\setlength{\parskip}{4pt}
\setlength{\emergencystretch}{3em}

\begin{document}

\begin{center}
{\Large\bfseries %(title)s\par}
\vspace{10pt}
{\large Supplementary Material\par}
\vspace{10pt}
%(authors)s\\[2pt]
%(dept)s, %(inst)s, Bengaluru, Karnataka, India\\[2pt]
Corresponding author: %(author)s, \texttt{%(email)s}
\end{center}
\vspace{6pt}

Appendix~S1 gives the full per-class sensitivity at the frozen
thresholds (Table~S1), Appendix~S2 the two Fold-9 protocol checks (Tables~S2 and~S3), Appendix~S3 the Georgia
G12EC label crosswalk (Table~S4) and a post hoc MI uncertainty analysis (Table~S5), and Appendix~S4 the
reproducibility audit trail, including the Fold-10 and Georgia G12EC audit-log records.
"""

SUPP_REPRO = r"""
\subsection*{Software stack and reproduction commands}
All runs used Python 3.12.10, PyTorch 2.11.0+cu128 and CUDA 12.8 on Windows 11 with one NVIDIA RTX 4050 Laptop
GPU (6\,GB). Package versions are pinned in \texttt{requirements.lock.txt} (among them numpy 2.5.5, scipy 1.18.1,
scikit-learn 1.9.1, pandas 3.1.2, wfdb 5.14.0, optuna 5.1.0 and matplotlib 3.11.2). The commands below
regenerate the statistics, tables and figures from the stored predictions; none of them opens Fold 10 or
re-runs the Georgia evaluation.

\begin{small}
\begin{verbatim}
python -m venv .venv
.venv\Scripts\pip install -r requirements.lock.txt
.venv\Scripts\python -m pytest -q -p no:cacheprovider
.venv\Scripts\python -m experiments.phase6_stats
.venv\Scripts\python -m experiments.phase6_diagnostics --split test
.venv\Scripts\python -m experiments.phase9b_external_stats
.venv\Scripts\python -m experiments.phase9b_external_tables
.venv\Scripts\python -m experiments.phase10_mi_posthoc
.venv\Scripts\python -m experiments.generate_phase7_artifacts
.venv\Scripts\python -m experiments.make_manuscript_numbers
\end{verbatim}
\end{small}
The repository file \texttt{REPRODUCIBILITY.md} maps every table and figure to the command and source table
that produce it.
"""


# ---------------------------------------------------------------------------------------------------------------
def strip_header_comments(text: str) -> str:
    lines = text.splitlines()
    while lines and lines[0].lstrip().startswith("%"):
        lines.pop(0)
    return "\n".join(lines).strip() + "\n"


def table_block(name: str, prefer_here: bool = False) -> str:
    """Inline a synced manuscript table for single-column elsarticle (cell contents untouched)."""
    t = strip_header_comments((MS / "tables" / f"{name}.tex").read_text(encoding="utf-8"))
    if name in LANDSCAPE:
        t = re.sub(r"\\begin\{table\*\}(\[[^\]]*\])?", r"\\begin{sidewaystable}", t)
        t = t.replace("\\end{table*}", "\\end{sidewaystable}")
        t = re.sub(r"\\begin\{adjustbox\}\{(max )?width=\\textwidth\}",
                   r"\\begin{adjustbox}{width=\\textheight}", t)
    else:
        t = re.sub(r"\\begin\{table\*\}(\[[^\]]*\])?", r"\\begin{table}[!htbp]" if prefer_here else
                   r"\\begin{table}[!tbp]", t)
        t = t.replace("\\end{table*}", "\\end{table}")
    return f"% table {name}: synced from manuscript/tables/{name}.tex (cell contents untouched)\n{t}"


def figure_fix(m: re.Match) -> str:
    body = m.group(1)
    fig = re.search(r"\\includegraphics\[width=[\d.]+\\textwidth\]\{([^}]*)\}", body).group(1)
    body = re.sub(r"\\includegraphics\[width=[\d.]+\\textwidth\]",
                  lambda _m: f"\\includegraphics[width={FIG_WIDTH[fig]}\\textwidth]", body)
    return "\\begin{figure}[!tbp]" + body + "\\end{figure}"


def adapt_section(text: str) -> str:
    t = text.replace("\\IEEEPARstart{A}{utomated}", "Automated")
    t = re.sub(r"\\begin\{figure\*\}\[!t\](.*?)\\end\{figure\*\}", figure_fix, t, flags=re.S)
    t = re.sub(r"\\input\{tables/([^}]*)\}", lambda m: table_block(m.group(1)), t)
    t = t.replace("(Appendix~\\ref{app:audit})", "(Supplementary Material, Appendix~S4)")
    t = t.replace("Table~\\ref{tab:crosswalk}", "Supplementary Table~S4")
    t = t.replace("Table~\\ref{tab:mi_posthoc}", "Supplementary Table~S5")
    t = t.replace("(Appendix~\\ref{app:checks})", "(Supplementary Material, Appendix~S2)")
    for bad in ("IEEE", "\\appendices", "app:"):
        assert bad not in t, f"unconverted {bad!r} left in the section text"
    return t


def main_tex() -> str:
    front = FRONTMATTER % {"title": TITLE, "author": AUTHOR, "email": EMAIL, "dept": DEPT, "inst": INST,
                           "abstract": ABSTRACT, "keywords": " \\sep ".join(KEYWORDS)}
    body = "\n".join(adapt_section((MS / "sections" / f"{s}.tex").read_text(encoding="utf-8")) for s in SECTIONS)
    head = ("% BSPC submission source (flat). Generated by scripts/build_bspc_package.py from manuscript/sections;\n"
            "% do not edit by hand (numbers are audited by scripts/audit_bspc_package.py).\n")
    return head + PREAMBLE + "\n" + front + "\n" + body + BACKMATTER % {"repo": REPO_URL, "release": RELEASE_URL}


def supp_tex() -> str:
    app = (MS / "sections" / "07_appendix.tex").read_text(encoding="utf-8")
    parts = re.split(r"\\section\{[^}]*\}\s*\\label\{app:[^}]*\}", app)
    assert len(parts) == 5, "manuscript appendix layout changed"
    a, b, g, c = parts[1], parts[2], parts[3], parts[4]
    a = a.replace("Table~\\ref{tab:perclass}", "Table~S1")
    b = b.replace("(Table~\\ref{tab:warmup})", "(Table~S2)").replace("(Table~\\ref{tab:500hz})", "(Table~S3)")
    g = g.replace("Table~\\ref{tab:crosswalk}", "Table~S4").replace("Table~\\ref{tab:mi_posthoc}", "Table~S5")
    for x in (a, b, g):
        assert "\\ref{" not in x
    inp = lambda m: table_block(m.group(1), prefer_here=True)  # noqa: E731
    a = re.sub(r"\\input\{tables/([^}]*)\}", inp, a)
    b = re.sub(r"\\input\{tables/([^}]*)\}", inp, b)
    g = re.sub(r"\\input\{tables/([^}]*)\}", inp, g)
    head = ("% BSPC Supplementary Material. Generated by scripts/build_bspc_package.py from\n"
            "% manuscript/sections/07_appendix.tex and manuscript/tables/tabA*.tex; do not edit by hand.\n")
    pre = SUPP_PREAMBLE % {"title": TITLE, "author": AUTHOR, "authors": AUTHORS_LINE, "email": EMAIL, "dept": DEPT, "inst": INST}
    return (head + pre
            + "\n\\section{Per-class sensitivity reference}\n\\label{supp:perclass}\n" + a.strip() + "\n"
            + "\n\\section{Protocol checks on Fold 9}\n\\label{supp:checks}\n" + b.strip() + "\n"
            + "\n\\section{Georgia label crosswalk and MI uncertainty}\n\\label{supp:georgia}\n" + g.strip() + "\n"
            + "\n\\section{Fold-10 seal and reproducibility audit trail}\n\\label{supp:audit}\n" + c.strip() + "\n"
            + SUPP_REPRO + "\n\\end{document}\n")


# ---- highlights, cover letter --------------------------------------------------------------------------------
HIGHLIGHTS = [
    "Noise-aware training cut heavy-noise false alarms in all six ECG architectures",
    "At similar AUROC, BiMamba-2 had 0.118 more FAR than ResNet18-1D from threshold shift",
    "Blind SQI routing cut -6 dB false-positive rates but also lowered sensitivity",
    "Zero-shot test on 8,064 Georgia ECGs replicated the AUROC versus false-alarm split",
    "Thresholds locked at one hospital lost their 95% sensitivity target at another",
]
HIGHLIGHT_MAX = 85

COVER_LETTER = [
    "Dear Editor-in-Chief,",
    "",
    "Please consider the enclosed manuscript, \"" + TITLE + "\", for publication as a Research Paper in "
    "Biomedical Signal Processing and Control.",
    "",
    "ECG decision support runs at a fixed high-sensitivity threshold, but classifiers are usually compared by "
    "AUROC on clean recordings. The manuscript asks whether that ranking predicts the record-level "
    "false-positive rate at a frozen threshold once realistic electrode-motion, muscle and baseline-wander noise is added, and whether selective "
    "state-space models (Mamba-type networks) help. We trained six architectures on PTB-XL under equal tuning "
    "budgets and three seeds, added time-disjoint MIT-BIH NSTDB noise from 24 to -6 dB, and tested them once on "
    "the held-out fold under an internally pre-specified 17-test plan. This signal-quality question, studied at "
    "a fixed clinical operating point, falls within the journal's scope.",
    "",
    "At -6 dB, BiMamba-2 and ResNet18-1D did not differ significantly in macro-AUROC, yet BiMamba-2 "
    "produced significantly more false alarms at the frozen thresholds, because noise shifted its scores. "
    "Noise-aware training reduced heavy-noise false alarms in every architecture and had a larger effect than the "
    "choice of model. We then built a reference-free signal-quality estimator that selects noise-matched "
    "thresholds without knowing the true noise level, and published a second confirmatory protocol as a "
    "GitHub release before downloading any external data. On 8,064 Georgia G12EC recordings, evaluated "
    "zero-shot, the benefit of noise-aware training and the AUROC versus false-alarm split both replicated. "
    "Blind routing lowered heavy-noise false alarms but also lowered sensitivity, and neither policy held 95% "
    "sensitivity at the new hospital, which we report as a limitation for deployment.",
    "",
    "All code, configurations, result tables and the full commit history are public at " + REPO_URL + ", and "
    "the external protocol lock is the release " + RELEASE_URL + ". The datasets are open PhysioNet resources.",
    "",
    "This manuscript is original, has not been published previously, and is not under consideration by any "
    "other journal. The authors have no competing interests to declare, and the work received no specific "
    "funding. Highlights, a graphical abstract and a Supplementary Material file are included. We select the "
    "traditional subscription publishing option.",
    "",
    "Thank you for considering this submission.",
    "",
    "Sincerely,",
    "",
    AUTHOR + " (corresponding author)",
    DEPT,
    INST + ", Bengaluru, Karnataka, India",
    "E-mail: " + EMAIL,
    "",
    "Co-authors: " + " and ".join(f"{n} ({e})" for n, e in COAUTHORS) + ", same department and institute",
]


def docx_bytes(paragraphs: list[str], bullets: bool = False) -> bytes:
    """Minimal valid WordprocessingML (.docx) built with zipfile: one paragraph per entry."""
    import io
    paras = []
    for p in paragraphs:
        text = escape(("\u2022 " if bullets and p else "") + p)
        paras.append('<w:p><w:pPr><w:spacing w:after="120"/></w:pPr>'
                     f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/></w:rPr>'
                     f'<w:t xml:space="preserve">{text}</w:t></w:r></w:p>')
    document = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body>' + "".join(paras) +
                '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
                '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="709" '
                'w:footer="709" w:gutter="0"/></w:sectPr></w:body></w:document>')
    content_types = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                     '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                     '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                     '<Default Extension="xml" ContentType="application/xml"/>'
                     '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-'
                     'officedocument.wordprocessingml.document.main+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            'officeDocument" Target="word/document.xml"/></Relationships>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in (("[Content_Types].xml", content_types), ("_rels/.rels", rels),
                           ("word/document.xml", document)):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 9, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    return buf.getvalue()


def documents() -> dict[Path, bytes]:
    for h in HIGHLIGHTS:
        assert len(h) <= HIGHLIGHT_MAX, f"highlight over {HIGHLIGHT_MAX} characters ({len(h)}): {h}"
    assert 3 <= len(HIGHLIGHTS) <= 5
    return {
        OUT / "BSPC_Highlights.txt": ("Highlights\n\n" + "\n".join(f"- {h}" for h in HIGHLIGHTS) + "\n").encode(),
        OUT / "BSPC_Highlights.docx": docx_bytes(HIGHLIGHTS, bullets=True),
        OUT / "BSPC_Cover_Letter.txt": ("\n".join(COVER_LETTER) + "\n").encode("utf-8"),
        OUT / "BSPC_Cover_Letter.docx": docx_bytes(COVER_LETTER),
    }


def sources() -> dict[Path, bytes]:
    files = {FLAT / "main_bspc.tex": main_tex().encode("utf-8"),
             FLAT / "references.bib": (MS / "references.bib").read_bytes(),
             SUPP / "supplementary_bspc.tex": supp_tex().encode("utf-8")}
    for f in FIGURES:
        files[FLAT / f] = (MS / "figures" / f).read_bytes()
    for p, data in files.items():
        if p.suffix in (".tex", ".bib"):
            bad = sorted({c for c in data.decode("utf-8") if ord(c) > 127})
            assert not bad, f"{p.name}: non-ASCII {bad}"
    return files


# ---- compile ------------------------------------------------------------------------------------------------
def tex_bin() -> Path | None:
    cands = [os.environ.get("TINYTEX_BIN"), str(Path(os.environ.get("APPDATA", "")) / "TinyTeX" / "bin" / "windows")]
    for c in cands:
        if c and (Path(c) / ("pdflatex.exe" if os.name == "nt" else "pdflatex")).exists():
            return Path(c)
    found = shutil.which("pdflatex")
    return Path(found).parent if found else None


def diagnostics(build: Path, stem: str) -> dict:
    log = (build / f"{stem}.log").read_text(encoding="latin-1")
    blg = (build / f"{stem}.blg").read_text(encoding="latin-1") if (build / f"{stem}.blg").exists() else ""
    overfull = [float(m.group(1)) for m in re.finditer(r"Overfull \\[hv]box \(([\d.]+)pt too", log)]
    return {
        "latex_errors": re.findall(r"^! .*", log, re.M),
        "undefined_citations": sorted(set(re.findall(r"Citation `([^']+)' .*undefined", log))),
        "undefined_references": sorted(set(re.findall(r"Reference `([^']+)' .*undefined", log))),
        "overfull_gt_limit": [o for o in overfull if o > OVERFULL_LIMIT_PT],
        "overfull_all": overfull,
        "float_warnings": re.findall(r"LaTeX Warning: (?:Float too large|Text page \d+ contains only floats)"
                                     r"[^\n]*", log),
        "bibtex_errors": int(m.group(1)) if (m := re.search(r"\(There (?:were|was) (\d+) error", blg)) else 0,
        "bibtex_warnings": re.findall(r"^Warning--.*", blg, re.M),
        "rerun_needed": "Rerun to get" in log or "Label(s) may have changed" in log,
        "pages": int(m.group(1)) if (m := re.search(rf"Output written on {stem}\.pdf \((\d+) pages?", log)) else 0,
    }


def compile_one(src_dir: Path, stem: str, binp: Path, bib: bool) -> tuple[Path, dict, list[int], str]:
    ext = ".exe" if os.name == "nt" else ""
    tmp = tempfile.mkdtemp(prefix=f"bspc_{stem}_")
    build = Path(tmp) / "build"
    shutil.copytree(src_dir, build)
    if not (build / "references.bib").exists() and bib:
        shutil.copyfile(FLAT / "references.bib", build / "references.bib")
    pdflatex = [str(binp / f"pdflatex{ext}"), "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"]
    run = lambda cmd: subprocess.run(cmd, cwd=build, stdout=subprocess.DEVNULL,  # noqa: E731
                                     stderr=subprocess.DEVNULL).returncode
    codes = [run(pdflatex)]
    if bib:
        codes.append(run([str(binp / f"bibtex{ext}"), stem]))
    codes += [run(pdflatex), run(pdflatex)]
    return build / f"{stem}.pdf", diagnostics(build, stem), codes, tmp


def report(name: str, d: dict, codes: list[int]) -> bool:
    print(f"[{name}] return codes {codes}; pages {d['pages']}")
    for k in ("latex_errors", "undefined_citations", "undefined_references", "overfull_gt_limit", "float_warnings",
              "bibtex_warnings"):
        print(f"    {k}: {len(d[k])}" + "".join(f"\n        {x}" for x in d[k][:10]))
    print(f"    bibtex_errors: {d['bibtex_errors']}; overfull (all, pt): {d['overfull_all']}; "
          f"rerun_needed: {d['rerun_needed']}")
    return not (d["latex_errors"] or d["undefined_citations"] or d["undefined_references"] or d["overfull_gt_limit"]
                or d["float_warnings"] or d["bibtex_errors"] or d["rerun_needed"] or any(codes))


def write_all(files: dict[Path, bytes]) -> int:
    n = 0
    for p, data in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists() or p.read_bytes() != data:
            p.write_bytes(data)
            n += 1
    return n


def make_zip() -> Path:
    out = OUT / "BSPC_LaTeX_Source_Flat.zip"
    names = sorted(p for p in FLAT.iterdir())
    assert all(p.is_file() for p in names), "source_flat/ must not contain subfolders"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in names:
            info = zipfile.ZipInfo(p.name, date_time=(2026, 12, 9, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify tracked sources/documents equal the generated ones")
    ap.add_argument("--sources-only", action="store_true")
    args = ap.parse_args(argv)
    files = {**sources(), **{p: d for p, d in documents().items() if p.suffix == ".txt"}}
    if args.check:
        stale = [str(p.relative_to(ROOT)) for p, d in files.items() if not p.exists() or p.read_bytes() != d]
        print("BSPC sources up to date" if not stale else "stale: " + ", ".join(stale))
        return 1 if stale else 0
    print(f"wrote {write_all(files)} source file(s)")
    if args.sources_only:
        return 0
    print(f"wrote {write_all(documents())} document file(s)")
    binp = tex_bin()
    if binp is None:
        print("pdflatex not found")
        return 2
    ok = True
    for src, stem, bib, dst in ((FLAT, "main_bspc", True, OUT / "BSPC_Manuscript.pdf"),
                                (SUPP, "supplementary_bspc", False, OUT / "BSPC_Supplementary_Material.pdf")):
        pdf, d, codes, tmp = compile_one(src, stem, binp, bib)
        try:
            if pdf.exists():
                shutil.copyfile(pdf, dst)
                print(f"wrote {dst.relative_to(ROOT)} ({dst.stat().st_size} bytes)")
            ok &= report(stem, d, codes) and pdf.exists()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    z = make_zip()
    print(f"wrote {z.relative_to(ROOT)} ({z.stat().st_size} bytes, {len(zipfile.ZipFile(z).namelist())} files)")
    print("BSPC BUILD " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

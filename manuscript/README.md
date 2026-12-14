# Manuscript bundle (Phase 8, IEEEtran journal)

Title: *Noise Moves the Operating Point: A Pre-Specified Benchmark of State-Space Models for High-Sensitivity
12-Lead ECG Classification*. Authors: Jigyashman Hazarika (`24ug1byai019@bmsit.in`), Prince Kumar (`24ug1byai065@bmsit.in`) and Nyasha Chauhan (`24ug1byai247@bmsit.in`), Dept. of AIML, BMSIT&M,
Bengaluru, India. Both are set in `main.tex` (author block under the name, not a footnote).

Upload: build `manuscript_overleaf.zip` with `scripts/package_overleaf_zip.py` (audit-gated, git-ignored) and use Overleaf "New project → Upload project". Compiler: pdfLaTeX;
main document: `main.tex`. Bibliography: BibTeX with `IEEEtran.bst` (bundled with the IEEEtran class on Overleaf).

| Path | Content | Edit? |
|---|---|---|
| `main.tex` | preamble, title, author metadata, section inputs | yes |
| `sections/00_abstract.tex` … `07_appendix.tex` | prose | yes, then re-run the audit |
| `references.bib` | bibliography; all 34 entries verified (a `% TODO_VERIFY_BIB` flag fails the audit) | yes |
| `figures/fig1…fig5*.pdf` | copies of `results/figures/` | no (re-sync) |
| `tables/tab1…tab5*.tex` | copies of `results/tables/latex/`, tabular wrapped in `adjustbox` | no (re-sync) |
| `tables/tabA1…tabA3*.tex` | appendix tables generated from `results/tables/*.csv` | no (re-sync) |

Before every commit or upload, from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\sync_manuscript_assets.py
.\.venv\Scripts\python.exe scripts\audit_manuscript_numbers.py
```

The audit fails on missing `\input`/`\includegraphics` targets, placeholders (`NaN`, `TODO_NUMBER`, `TBD`, `??`),
unresolved `\cite` keys, any prose number that is not found in a source artifact (primarily
`docs/MANUSCRIPT_NUMBERS.md`), stale synced assets, brace/environment/column errors, or a changed Fold-10 audit log.
It also fails on any `% TODO_VERIFY_BIB` entry, non-ASCII character or author-metadata placeholder.

Local PDF (Phase 8C, needs user-space TinyTeX in `%APPDATA%\TinyTeX` or `TINYTEX_BIN`):

```powershell
.\.venv\Scripts\python.exe scripts\build_manuscript_pdf.py
```

It compiles a copy in a temp dir (pdflatex → bibtex → pdflatex ×2), fails on LaTeX/BibTeX errors, undefined
citations/references or overfull boxes > 10 pt, and writes `manuscript/main.pdf` and
`ECG_Noise_Robustness_Benchmark_Paper.pdf` (both git-ignored; no aux files are written into the repo).

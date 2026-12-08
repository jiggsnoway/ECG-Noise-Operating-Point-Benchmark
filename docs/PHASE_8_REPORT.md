# Phase 8 report — Overleaf-ready IEEEtran manuscript and number audit

Date: 2026-12-08. Scope: manuscript drafting only. No training, no inference, no Fold-10 access; `results/runs/`
untouched; `logs/test_unlock_audit.log` byte-identical (SHA-256 `318cb953…e200`, 1 line, Phase 6B entry).

## 1. Deliverables
| Path | Content |
|---|---|
| `manuscript/main.tex` | `\documentclass[journal]{IEEEtran}`; cite, amsmath/amssymb, graphicx, booktabs, multirow, adjustbox, xcolor, microtype, hyperref |
| `manuscript/sections/00_abstract.tex` … `07_appendix.tex` | structured abstract, introduction (motivation arc + 4 contributions), related work, methods, results, discussion + limitations, conclusion, appendix (per-class sensitivity, D-43, 500 Hz, seal audit trail) |
| `manuscript/references.bib` | 34 entries; fields copied only from `docs/literature_review.md`; 29 marked `% TODO_VERIFY_BIB` |
| `manuscript/figures/`, `manuscript/tables/` | synced fig1–fig5 (PDF) and tab1–tab5; generated appendix tables A1–A3 |
| `scripts/sync_manuscript_assets.py` | copies figures byte-for-byte; copies tables with one adaptation (tabular wrapped in `adjustbox{max width=\textwidth}`); generates A1–A3 from CSVs; `--check` |
| `scripts/audit_manuscript_numbers.py` | paths, placeholders, cite keys + TODO list, headline numbers vs `MANUSCRIPT_NUMBERS.md`, every prose number traced to a source artifact, sync, static LaTeX, seal |
| `tests/test_phase8_manuscript.py` | audit passes; all 5 figures/8 tables used; synced cells unchanged; A1 −6 dB rows = tab2; negative checks; seal |

Phase 7B sources (`results/tables/latex/*.tex`, `results/figures/*`) are not modified.

## 2. Framing
Preregistered clinical operating-point and noise-robustness benchmark. Confirmatory (D-60, F1–F4): H1 not supported
(significant in the unfavourable direction), H2 supported, H4 supported for all 6 architectures, H5 not supported at
the locked FA-loss parameters, H3 not evaluable. Oracle thresholds, SNR-matched Fold-9 thresholds, X1–X6 and
recalibration are labelled exploratory in the text, captions and tables.

## 3. Audit and checks
- `scripts/audit_manuscript_numbers.py`: AUDIT PASSED; 62/62 headline values found in the manuscript and verbatim in
  `docs/MANUSCRIPT_NUMBERS.md`; every prose number (decimals and integers ≥ 100) traced to a named source artifact,
  0 untraced.
- LaTeX: `pdflatex`/`latexmk` not installed locally, so no compile was run. Static check passed (brace balance,
  `\begin`/`\end` nesting, tabular column counts in all 8 tables, no non-ASCII characters in `.tex`).
- pytest: see section 5.

## 4. Open items before submission (author)
1. Verify and complete the 29 `% TODO_VERIFY_BIB` entries (list printed by the audit).
2. Fill author metadata in `main.tex`: author names, affiliations, e-mail, received date, funding, acknowledgments,
   code-repository URL (also referenced in the appendix).
3. Compile on Overleaf and check float placement (11 two-column floats) and table widths.

## 5. Verification
- Full suite: `pytest -q -p no:cacheprovider` → 224 passed, 0 skipped (672 s), including the 6 new Phase 8 tests.
- `logs/test_unlock_audit.log`: SHA-256 `318cb9536129f2bbbf197a376e63b52ce535c0faf93dca41061c8c044442e200`, 1 line,
  unchanged.

Section 4 items 1-3 were closed in Phases 8B and 8C (below).

## 6. Phase 8C: final bibliography, local compile, layout polish
- **Bibliography.** 7 entries replaced with the PI's verified fields (almasud2025fm, ibrahim2025uad, lin2024msecg,
  mehari2022s4ecg, cetintas2026msca, wang2026s4ecg, clifford2015challenge). `menneni_wearable_nst` was kept: the
  Zenodo concept DOI 10.5281/zenodo.24042752 and the GitHub repository both resolve, and the Zenodo record gives the
  author (Tejas Menneni), year (2026) and version (v1.0.6). 34 entries, 0 `% TODO_VERIFY_BIB`; the audit now fails
  if any flag remains (`unverified_bib` check). `mert2026ptbxl` keeps its full title.
- **Compile.** User-space TinyTeX 2026.12.04 (TeX Live 2026, pdfTeX 1.40.29) in `%APPDATA%\TinyTeX`, outside the
  repository; extra packages: courier, times, helvetic, psnfss. `scripts/build_manuscript_pdf.py` copies
  `manuscript/` to a temp dir and runs pdflatex → bibtex → pdflatex → pdflatex. Result: 12 pages, 0 LaTeX errors,
  0 BibTeX errors, 0 undefined citations/references, 0 overfull boxes, 0 float warnings (9 underfull boxes, cosmetic).
- **Layout fixes** (only `main.tex`, `sections/*.tex` and the deterministic table wrapper in the sync script; no
  numbers or Phase 7B sources changed): float parameters so up to three two-column floats stack at a page top;
  float definitions moved next to their first citation so Fig. 1-5 and Tables I-VIII are numbered in citation order
  and none drift past the references; Tables I, II and V set at full text width with `tabcolsep` 3pt (were
  unreadably small); appendix Tables VII-VIII as `table*`; the audit-log hash in the appendix given line-break
  points (was a 160.8 pt overfull box). All 12 pages were rendered to PNG outside the repository and inspected.
- **Outputs.** `manuscript/main.pdf` and `ECG_Noise_Robustness_Benchmark_Paper.pdf` (415,599 bytes each) are
  git-ignored build products; no aux files are written into the repository. `manuscript_overleaf.zip` rebuilt
  (161,400 bytes, 23 files).
- **Verification.** Audit: AUDIT PASSED, 62/62 headline values, 220 prose numbers traced, 0 untraced, 0 non-ASCII,
  0 placeholders, 0 TODO_VERIFY_BIB. Full suite: 226 passed, 0 skipped (696 s). Audit log SHA-256 unchanged, 1 line.

### 6.1 Front-matter revision (author request, after `fbe8500`)
- **Title shortened** to "Noise Moves the Operating Point: A Preregistered Benchmark of State-Space Models for
  High-Sensitivity 12-Lead ECG Classification" (was "... of Selective State-Space Models and 1D Baselines for
  High-Sensitivity Multi-Label 12-Lead ECG Classification"); running head "Noise Moves the Operating Point:
  Preregistered ECG Benchmark".
- **Author block** printed under the name (was an affiliation footnote): Jigyashman Hazarika /
  `24ug1byai019@bmsit.in` / Dept. of AIML, BMSIT&M / Bengaluru, India. The institutional e-mail replaces the
  earlier personal address. Funding and code-availability statements merged into one first-page footnote.
- Only `manuscript/main.tex` changed (no numbers). Recompiled: 12 pages, 0 errors, 0 undefined citations/references,
  0 overfull boxes; audit passed; Phase 8 tests 8/8; zip rebuilt; audit log unchanged.

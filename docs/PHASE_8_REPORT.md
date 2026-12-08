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

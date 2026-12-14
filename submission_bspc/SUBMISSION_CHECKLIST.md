# BSPC submission checklist (Elsevier Editorial Manager)

Journal: *Biomedical Signal Processing and Control*. Article type: Research Paper.

Rebuild everything from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\generate_bspc_graphical_abstract.py
.\.venv\Scripts\python.exe scripts\build_bspc_package.py
.\.venv\Scripts\python.exe scripts\audit_bspc_package.py      # must print BSPC AUDIT PASSED
```

## Files and upload slots

| File in `submission_bspc/` | Editorial Manager item type | Tracked in git |
|---|---|---|
| `BSPC_Cover_Letter.docx` (text copy: `BSPC_Cover_Letter.txt`) | Cover Letter | `.txt` yes, `.docx` no (generated) |
| `BSPC_Highlights.docx` (text copy: `BSPC_Highlights.txt`) | Highlights | `.txt` yes, `.docx` no (generated) |
| `BSPC_Graphical_Abstract.tiff` (or `.png`; vector copy `.pdf`) | Graphical Abstract | no (generated) |
| `BSPC_Manuscript.pdf` | Manuscript (PDF for review) | no (generated) |
| `BSPC_LaTeX_Source_Flat.zip`, or the files of `source_flat/` uploaded one by one | LaTeX Source Files | `source_flat/` yes, `.zip` no |
| `source_flat/fig1_snr_degradation.pdf` ... `fig6_external_georgia.pdf` | Figure (one item per figure) | yes |
| `BSPC_Supplementary_Material.pdf` | Supplementary Material | no (generated) |
| `supplementary_source/supplementary_bspc.tex` | (source of the supplement; not uploaded) | yes |

`source_flat/` has no subfolders: `main_bspc.tex`, `references.bib` and the six figure PDFs sit side by side,
so Editorial Manager's flattening does not break any `\includegraphics` or `\bibliography` path. The
compiler is pdfLaTeX with `elsarticle` and `elsarticle-num`.

## Review model and which manuscript to upload

BSPC uses **single-anonymized** review (Guide for Authors, checked 2026-12-14): reviewers see the author names.
Upload the named `BSPC_Manuscript.pdf` and `source_flat/`. Do **not** upload anything from
`submission_anonymized/`; that folder is for double-anonymized venues only.

## Declaration of interest form (generate during submission)

The guide says "The declarations tool should always be completed." Use Elsevier's declarations tool, select
"I have nothing to declare", download the Word file it produces (.docx) and upload it at the attach-files
step as "Declaration of Interest Statement". This file comes from Elsevier's tool and is not part of this package.

## Questions in the submission form

- Declarations (CRediT, competing interest, funding, ethics, generative AI, data and code availability) are
  already in the manuscript before the reference list; copy the same text into the form fields if asked.
- Data availability: public repository and the `d64-protocol-lock` release; PhysioNet DOIs
  10.13026/kfzx-aw45 (PTB-XL), 10.13026/C2HS3T (MIT-BIH NSTDB), 10.13026/34va-7q14 (PhysioNet/CinC 2021).
- Corresponding author e-mail: as in the manuscript title page.

## Publishing option

At the publishing-option step choose **Subscription** (traditional publishing, no article publishing charge),
not Gold Open Access. Gold Open Access carries an article publishing charge.

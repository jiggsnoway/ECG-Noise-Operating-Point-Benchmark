# arXiv submission

Upload `arxiv_submission.zip` on arXiv as the TeX source. Choose pdfLaTeX if asked; arXiv detects it
from the files.

The package is the current manuscript in the plain LaTeX `article` class (11 pt, one column), with no
journal template. It is generated from `manuscript/`, so rebuild it after every manuscript change:

```powershell
.\.venv\Scripts\python.exe scripts\build_arxiv_package.py
```

It must print `ARXIV PACKAGE PASSED`. The script:

- converts the IEEE-only commands (`\IEEEPARstart`, the keyword block, `\appendices`, the running
  head) into plain `article` commands;
- removes every LaTeX comment, because arXiv publishes the source files;
- rotates the two widest tables (Fold-10 results, Georgia results) onto landscape pages, as in
  the BSPC version;
- ships `main.bbl`, because arXiv does not run BibTeX;
- unzips the archive into an empty folder and compiles it with pdfLaTeX only, as arXiv does. It
  fails on any error, missing file, undefined citation or reference, or missing post-Georgia
  content.

| Path | What it is |
|---|---|
| `arxiv_submission.zip` | the upload (git-ignored) |
| `arxiv_preview.pdf` | the PDF compiled from that zip, for checking before upload (git-ignored) |
| `source/` | the unzipped contents, tracked so changes can be reviewed |

On the arXiv form, the abstract box takes plain text and has a 1,920-character limit. Paste the
abstract from `manuscript/sections/00_abstract.tex` without the LaTeX markup. Choose the
license yourself; CC BY 4.0 matches the datasets' licences, but that decision is the author's.

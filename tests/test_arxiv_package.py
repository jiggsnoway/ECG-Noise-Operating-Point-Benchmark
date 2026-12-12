"""arXiv package: plain article class, no IEEE macros, no comments, current content (no LaTeX compile)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_arxiv_package as arx  # noqa: E402


def test_tracked_arxiv_source_is_plain_article_and_current():
    src = ROOT / "arxiv_submission" / "source"
    main = (src / "main.tex").read_text(encoding="utf-8")
    assert main.startswith("\\documentclass[11pt]{article}")
    assert (src / "main.bbl").exists()
    text = "\n".join(f.read_text(encoding="utf-8") for f in src.rglob("*.tex"))
    assert not re.search(r"\\IEEE|IEEEkeywords|\\appendices|\\documentclass[^\n]*IEEEtran", text)
    assert not re.search(r"(?<!\\)%[^\n]", text), "LaTeX comments must be stripped"
    for s in arx.REQUIRED:
        assert s in text, s
    assert text.count("\\begin{sidewaystable}") == 2


def test_arxiv_sections_match_manuscript_text():
    """Every manuscript section reaches the arXiv copy (same paragraphs once comments are removed)."""
    src = ROOT / "arxiv_submission" / "source" / "sections"
    for f in sorted((ROOT / "manuscript" / "sections").glob("*.tex")):
        if f.name == "00_abstract.tex":
            continue
        want = re.sub(r"\\IEEEPARstart\{(\w)\}\{(\w+)\}", r"\1\2", arx.strip_comments(f.read_text("utf-8")))
        assert (src / f.name).read_text(encoding="utf-8") == want, f.name

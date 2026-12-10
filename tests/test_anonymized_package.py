"""Double-anonymized package rules and the float-after-first-citation rule (no LaTeX compile needed)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_anonymized_package as anon  # noqa: E402


def _tex_files(d: Path):
    return [f for f in d.rglob("*") if f.suffix in {".tex", ".bib"}]


def test_anonymized_sources_hold_no_identifying_strings(tmp_path):
    anon.anonymize_ieee(tmp_path / "ieee")
    anon.anonymize_bspc(tmp_path / "bspc")
    anon.anonymize_supp(tmp_path / "supp")
    hits = []
    for d in ("ieee", "bspc", "supp"):
        for f in _tex_files(tmp_path / d):
            low = f.read_text(encoding="utf-8").lower()
            hits += [f"{f.name}: {tok}" for tok in anon.FORBIDDEN if tok.lower() in low]
    assert not hits, hits
    bspc_main = (tmp_path / "bspc" / "main_bspc.tex").read_text(encoding="utf-8")
    assert "CRediT" not in bspc_main
    assert "withheld during anonymized review" in bspc_main
    assert "withheld for anonymized review" in (tmp_path / "ieee" / "sections" / "03_methods.tex").read_text("utf-8")
    assert "Anonymous Author(s)" in (tmp_path / "ieee" / "main.tex").read_text(encoding="utf-8")


def test_title_page_keeps_author_details_and_links(tmp_path):
    anon.title_page(tmp_path)
    t = (tmp_path / "main.tex").read_text(encoding="utf-8")
    for s in (anon.bspc.AUTHOR, anon.bspc.EMAIL, anon.REPO_URL, anon.RELEASE_URL, "CRediT"):
        assert s in t


def test_results_floats_follow_their_first_citation():
    """Each Results float is defined after the paragraph that first cites it, so it can never print earlier."""
    t = (ROOT / "manuscript" / "sections" / "04_results.tex").read_text(encoding="utf-8")
    labels = {}
    for m in re.finditer(r"^\\input\{(tables/[^}]+)\}", t, re.M):
        body = (ROOT / "manuscript" / (m.group(1) + ".tex")).read_text(encoding="utf-8")
        lab = re.search(r"\\label\{([^}]+)\}", body)
        if lab:
            labels[lab.group(1)] = m.start()
    for m in re.finditer(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", t, re.S):
        labels[re.search(r"\\label\{([^}]+)\}", m.group(0)).group(1)] = m.start()
    assert len(labels) >= 12
    for lab, pos in labels.items():
        first = re.search(r"\\ref\{" + re.escape(lab) + r"\}", t)
        assert first and first.start() < pos, f"{lab} is defined before its first citation"

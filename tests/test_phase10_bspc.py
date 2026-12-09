"""Phase 10: the Elsevier BSPC submission package is isolated from manuscript/, number-faithful and complete."""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path
from xml.dom import minidom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_bspc_package as audit  # noqa: E402
from scripts import build_bspc_package as bspc  # noqa: E402


def test_manuscript_untouched_and_audit_logs_identical():
    assert audit.check_manuscript_unchanged() == []
    assert audit.check_seals() == []


def test_tracked_sources_match_generator():
    assert audit.check_sources_current() == []


def test_main_source_is_elsevier_and_declarations_complete():
    assert audit.check_main() == []
    t = audit.MAIN.read_text(encoding="utf-8")
    n_audit, n_tokens = audit.abstract_words(t)
    assert max(n_audit, n_tokens) <= 250
    assert "\\author[inst1]{Jigyashman Hazarika\\corref{cor1}}" in t
    assert "jiggsnoway18@gmail.com" in t and "BMS Institute of Technology and Management" in t
    assert t.index("\\section*{Data and code availability}") < t.index("\\bibliographystyle{elsarticle-num}")
    for doi in ("10.13026/kfzx-aw45", "10.13026/C2HS3T", "10.13026/34va-7q14"):
        assert doi in t


def test_flat_folder_resolves_figures_and_citations():
    assert audit.check_flat() == []
    names = sorted(p.name for p in bspc.FLAT.iterdir())
    assert set(bspc.FIGURES) <= set(names) and "main_bspc.tex" in names and "references.bib" in names


def test_tables_verbatim_and_numbers_traced():
    assert audit.check_tables() == []
    errs, rep = audit.check_numbers()
    assert errs == [] and rep["untraced"] == [] and rep["headlines"] >= 99


def test_supplement_has_three_appendices_and_both_seals():
    s = audit.SUPP.read_text(encoding="utf-8")
    for sec in ("Per-class sensitivity reference", "Protocol checks on Fold 9",
                "Fold-10 seal and reproducibility audit trail"):
        assert f"\\section{{{sec}}}" in s
    assert "\\renewcommand{\\thetable}{S\\arabic{table}}" in s and "Supplementary Material" in s
    flat = s.replace("\\allowbreak ", "")
    assert "318cb9536129f2bbbf197a376e63b52ce535c0faf93dca41061c8c044442e200" in flat
    assert "834aceb72f0f495b04989f7124fdcfcb449f84d036c6a19daef4c0661c26f34e" in flat


def test_highlights_length_and_docx_validity():
    assert 3 <= len(bspc.HIGHLIGHTS) <= 5 and all(len(h) <= 85 for h in bspc.HIGHLIGHTS)
    assert audit.check_highlights() == []
    for data in (bspc.docx_bytes(bspc.HIGHLIGHTS, bullets=True), bspc.docx_bytes(bspc.COVER_LETTER)):
        z = zipfile.ZipFile(io.BytesIO(data))
        assert {"[Content_Types].xml", "_rels/.rels", "word/document.xml"} <= set(z.namelist())
        doc = minidom.parseString(z.read("word/document.xml"))
        assert doc.getElementsByTagName("w:p")


def test_cover_letter_states_scope_originality_and_subscription():
    text = " ".join(bspc.COVER_LETTER)
    for phrase in ("Biomedical Signal Processing and Control", "8,064", "not under consideration",
                   "competing interests", bspc.RELEASE_URL, "subscription"):
        assert phrase in text


def test_graphical_abstract_spec(tmp_path):
    from PIL import Image
    from scripts import generate_bspc_graphical_abstract as ga
    assert ga.main(["--out-dir", str(tmp_path)]) == 0
    with Image.open(tmp_path / "BSPC_Graphical_Abstract.png") as im:
        assert im.size == (2656, 1062) and min(im.info["dpi"]) >= 299.5
    with Image.open(tmp_path / "BSPC_Graphical_Abstract.tiff") as im:
        assert im.size == (2656, 1062) and im.info.get("compression") == "tiff_lzw"
    assert (tmp_path / "BSPC_Graphical_Abstract.pdf").stat().st_size > 5_000
    nums = ga.load_numbers()
    assert nums["na_wins"] == nums["na_total"] == 6 and nums["e4_ni"] == nums["e4_total"] == 6
    assert round(nums["f10_far"][2], 4) == 0.1179 and round(nums["geo_far"][2], 3) == 0.073


def test_full_audit_passes():
    ok, rep = audit.run()
    assert ok, {k: v for k, v in rep["checks"].items() if v}

"""Phase 8: the manuscript bundle is standalone, in sync with the generated artifacts, and number-audited."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_manuscript_numbers as audit  # noqa: E402
from scripts import sync_manuscript_assets as sync  # noqa: E402

PHASE7_SOURCES = [ROOT / "results" / "tables" / "latex" / n for n in sync.TABLES] + \
                 [ROOT / "results" / "figures" / n for n in sync.FIGURES]


def test_manuscript_audit_passes():
    ok, report = audit.run()
    failures = {k: v for k, v in report["checks"].items() if v}
    assert ok, failures
    assert report["numbers"]["untraced"] == []
    assert all(r["in_manuscript"] and r["in_MANUSCRIPT_NUMBERS"] for r in report["numbers"]["headlines"])


def test_all_five_figures_and_tables_are_used():
    _, report = audit.run()
    assert sorted(report["figures"]) == sorted(sync.FIGURES)
    for name in sync.TABLES + list(sync.GENERATED):
        assert f"tables/{name[:-4]}" in report["tables"], name


def test_synced_tables_keep_cell_contents():
    """Only the adjustbox wrapper and header differ from the Phase 7 sources."""
    for name in sync.TABLES:
        src = (ROOT / "results" / "tables" / "latex" / name).read_text(encoding="utf-8").replace("\r\n", "\n")
        dst = (ROOT / "manuscript" / "tables" / name).read_text(encoding="utf-8")
        stripped = "\n".join(l for l in dst.split("\n")
                             if not l.startswith("% synced from") and not l.startswith("% Only change")
                             and "adjustbox" not in l and l != "\\setlength{\\tabcolsep}{3pt}")
        assert stripped == src, name


def test_appendix_sensitivity_matches_tab2():
    """The generated -6 dB per-class rows equal the Phase 7 tab2 values (same CSV, same rounding)."""
    a1 = (ROOT / "manuscript" / "tables" / "tabA1_perclass_sensitivity.tex").read_text(encoding="utf-8")
    tab2 = (ROOT / "results" / "tables" / "latex" / "tab2_fold10_6models.tex").read_text(encoding="utf-8")
    for line in tab2.splitlines():
        if line.count("&") == 12:
            cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
            assert " & ".join(cells[8:13]) in a1, cells[:2]


def test_placeholder_and_cite_checks_detect_problems(tmp_path, monkeypatch):
    bad = audit.MS / "sections" / "_tmp_phase8_probe.tex"
    bad.write_text("FAR TBD and ?? and \\cite{no_such_key_xyz}\n", encoding="utf-8")
    try:
        assert audit.check_placeholders()
        monkeypatch.setattr(audit, "tex_files", lambda: [bad])
        errors, *_ = audit.check_citations()
        assert any("no_such_key_xyz" in e for e in errors)
    finally:
        bad.unlink()


def test_ascii_and_author_placeholder_checks_detect_problems(monkeypatch):
    bad = audit.MS / "sections" / "_tmp_phase8b_probe.tex"
    bad.write_text("Ré wrote this. CODE\\_REPOSITORY\\_URL\\_PLACEHOLDER and AUTHOR~NAME~2\n", encoding="utf-8")
    try:
        monkeypatch.setattr(audit, "tex_files", lambda: [bad])
        assert any("non-ASCII" in e for e in audit.check_ascii())
        found = " ".join(audit.check_author_placeholders())
        assert "PLACEHOLDER" in found and "AUTHOR~NAME~2" in found
    finally:
        bad.unlink()


def test_terminology_check_detects_d63_violations(monkeypatch):
    """D-63: 'preregistered' claims, the retired macro and a frozen-threshold FAR@95 label are all caught;
    the oracle label and the internal pre-specification wording pass."""
    bad = audit.MS / "sections" / "_tmp_phase9a_probe.tex"
    bad.write_text("A preregistered plan.\nThe \\farns{} rose.\nmacro FAR@95\\%Sens at frozen thresholds\n"
                   "Oracle FAR@95\\% and the oracle \\faroracle{}; internally pre-specified.\n", encoding="utf-8")
    try:
        monkeypatch.setattr(audit, "tex_files", lambda: [bad])
        errs = audit.check_terminology()
        assert any(":1:" in e and "preregist" in e for e in errs)
        assert any(":2:" in e and "farns" in e for e in errs)
        assert any(":3:" in e and "FAR@95" in e for e in errs)
        assert not any(":4:" in e for e in errs)
    finally:
        bad.unlink()


def test_tracked_audit_record_matches_log():
    """The public, tracked copy of the one-line unlock audit record is byte-identical to logs/ (D-63)."""
    log = ROOT / "logs" / "test_unlock_audit.log"
    rec = ROOT / "docs" / "test_unlock_audit_record.txt"
    assert rec.read_bytes() == log.read_bytes()


def test_overleaf_zip_layout(tmp_path):
    from scripts import package_overleaf_zip as pkg
    import zipfile
    out = pkg.build(tmp_path / "ms.zip")
    names = zipfile.ZipFile(out).namelist()
    assert "main.tex" in names and "references.bib" in names
    assert all(n.split("/")[0] in {"main.tex", "references.bib", "sections", "figures", "tables"} for n in names)
    assert sum(n.startswith("figures/") for n in names) == len(sync.FIGURES)


def test_phase7_sources_untouched_and_seal_intact():
    assert audit.check_seal() == []
    for p in PHASE7_SOURCES:
        assert p.exists(), p
    assert "% generated by experiments/generate_phase7_artifacts.py" in \
        (ROOT / "results" / "tables" / "latex" / "tab1_confirmatory_d60.tex").read_text(encoding="utf-8")


def test_phase9b2_ieee_author_block_urls_and_external_seal():
    """D-65: author block under the title (institutional e-mail, Dept. of AIML, BMSIT&M), live URLs, Georgia seal."""
    main = (ROOT / "manuscript" / "main.tex").read_text(encoding="utf-8")
    assert r"\documentclass[journal]{IEEEtran}" in main and r"\bibliographystyle{IEEEtran}" in main
    assert r"\texttt{24ug1byai019@bmsit.in}" in main and r"Dept. of AIML, BMSIT\&M" in main
    assert "Bengaluru, India" in main and "jiggsnoway18@gmail.com" not in main
    assert audit.check_urls() == [] and audit.check_external_seal() == []
    bib = (ROOT / "manuscript" / "references.bib").read_text(encoding="utf-8")
    assert "10.23919/CinC53138.2021.9662687" in bib and "10.13026/34va-7q14" in bib
    assert "fig6_external_georgia.pdf" in sync.FIGURES and "tab6_external_georgia.tex" in sync.TABLES

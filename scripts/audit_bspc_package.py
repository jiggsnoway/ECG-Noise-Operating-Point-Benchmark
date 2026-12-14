"""Phase 10.6: audit the BSPC submission package (submission_bspc/) without touching manuscript/ or results/.

Checks: manuscript/ has no uncommitted changes; both audit logs byte-identical; BSPC sources equal
the generated ones; abstract <= 250 words with no citation/footnote; no IEEE markup; the seven back-matter
sections before the bibliography; highlights (3-5 bullets, <= 85 characters); graphical abstract (>= 1328 x 531
px, >= 300 DPI, 5:2); flat source folder resolving every figure and citation; ASCII-only .tex/.bib; headline
numbers present and every prose number traceable to a source artifact.

    python scripts/audit_bspc_package.py     # prints BSPC AUDIT PASSED / FAILED
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_manuscript_numbers as ms_audit  # noqa: E402
from scripts import build_bspc_package as bspc  # noqa: E402

BASE_COMMIT = "HEAD"      # manuscript/ is the source of truth; the BSPC package must be built from its committed state
GIT = r"C:\Program Files\Git\cmd\git.exe"
SUB = ROOT / "submission_bspc"
MAIN = bspc.FLAT / "main_bspc.tex"
SUPP = bspc.SUPP / "supplementary_bspc.tex"
GA_PNG = SUB / "BSPC_Graphical_Abstract.png"
SEALS = {
    "logs/test_unlock_audit.log": ms_audit.AUDIT_SHA256,
    "docs/test_unlock_audit_record.txt": ms_audit.AUDIT_SHA256,
    "logs/external_eval_audit.log": ms_audit.EXTERNAL_SHA256,
    "docs/external_eval_audit_record.txt": ms_audit.EXTERNAL_SHA256,
}
BACKMATTER = ["CRediT authorship contribution statement", "Declaration of competing interest", "Funding",
              "Ethical approval",
              "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process",
              "Data and code availability", "Acknowledgments"]
EXTRA_SOURCES = ["requirements.lock.txt", "REPRODUCIBILITY.md"]   # software versions quoted in the supplement
ABSTRACT_MAX = 250


def git(*args: str) -> subprocess.CompletedProcess:
    exe = GIT if Path(GIT).exists() else "git"
    return subprocess.run([exe, *args], cwd=ROOT, capture_output=True, text=True)


def check_manuscript_unchanged() -> list[str]:
    r = git("diff", "--name-only", BASE_COMMIT, "--", "manuscript/")
    if r.returncode != 0:
        return [f"git diff against {BASE_COMMIT} failed: {r.stderr.strip()[:200]}"]
    changed = [x for x in r.stdout.splitlines() if x.strip()]
    untracked = [x for x in git("ls-files", "--others", "--exclude-standard", "manuscript/").stdout.splitlines()
                 if x.strip()]
    return [f"manuscript/ changed since {BASE_COMMIT}: {x}" for x in changed + untracked]


def check_seals() -> list[str]:
    errs = []
    for rel, sha in SEALS.items():
        p = ROOT / rel
        if not p.exists():
            if rel.startswith("logs/"):          # git-ignored; a fresh clone only has the tracked copies
                continue
            errs.append(f"{rel} missing")
            continue
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            errs.append(f"{rel} SHA-256 changed")
        if len(data.splitlines()) != 1:
            errs.append(f"{rel} is not a single line")
    return errs


def check_sources_current() -> list[str]:
    files = {**bspc.sources(), **{p: d for p, d in bspc.documents().items() if p.suffix == ".txt"}}
    return [f"stale generated file: {p.relative_to(ROOT)} (run scripts/build_bspc_package.py)"
            for p, d in files.items() if not p.exists() or p.read_bytes() != d]


def abstract_body(text: str) -> str:
    return text.split("\\begin{abstract}", 1)[1].split("\\end{abstract}", 1)[0]


def abstract_words(text: str) -> tuple[int, int]:
    """(audit word count, whitespace-token count) of the abstract body."""
    body = abstract_body(text)
    plain = re.sub(r"\\[a-zA-Z]+\{\}", "X", body)
    plain = re.sub(r"\\[a-zA-Z]+", " ", plain)
    plain = re.sub(r"[{}$~]", " ", plain)
    return ms_audit.word_count(body), len(plain.split())


def check_main() -> list[str]:
    t = MAIN.read_text(encoding="utf-8")
    errs = []
    n_audit, n_tokens = abstract_words(t)
    if max(n_audit, n_tokens) > ABSTRACT_MAX:
        errs.append(f"abstract has {max(n_audit, n_tokens)} words (> {ABSTRACT_MAX})")
    if re.search(r"\\(cite|footnote|ref)\b", abstract_body(t)):
        errs.append("abstract contains a citation, reference or footnote")
    for bad in ("IEEE", "IEEEtran", "Index Terms", "IEEEkeywords", "IEEEPARstart"):
        if bad in t:
            errs.append(f"main_bspc.tex still contains {bad!r}")
    if "\\documentclass[preprint,12pt]{elsarticle}" not in t or "\\linenumbers" not in t:
        errs.append("main_bspc.tex is not elsarticle preprint 12pt with line numbers")
    if "\\journal{Biomedical Signal Processing and Control}" not in t:
        errs.append("\\journal{Biomedical Signal Processing and Control} missing")
    kw = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", t, re.S)
    if not kw or len([k for k in kw.group(1).split("\\sep") if k.strip()]) != 6:
        errs.append("keyword environment must hold 6 \\sep-separated terms")
    bib_at = t.find("\\bibliographystyle{elsarticle-num}")
    if bib_at < 0 or "\\bibliography{references}" not in t:
        errs.append("elsarticle-num bibliography missing")
    last = -1
    for sec in BACKMATTER:
        at = t.find(f"\\section*{{{sec}}}")
        if at < 0:
            errs.append(f"back-matter section missing: {sec}")
        elif not (last < at < bib_at):
            errs.append(f"back-matter section out of order or after the bibliography: {sec}")
        last = max(last, at)
    for name in ("\\usepackage{lineno}", "\\usepackage{booktabs}", "\\usepackage{adjustbox}"):
        if name not in t:
            errs.append(f"{name} missing")
    if re.search(r"\\begin\{(figure|table)\*\}", t):
        errs.append("two-column floats (figure*/table*) remain")
    if re.search(r"Appendix~\\ref|Table~\\ref\{tab:(perclass|warmup|500hz)\}", t):
        errs.append("main text still points at in-paper appendices")
    return errs


def check_flat() -> list[str]:
    errs = []
    if any(p.is_dir() for p in bspc.FLAT.iterdir()):
        errs.append("source_flat/ contains a subfolder")
    t = ms_audit.strip_comments(MAIN.read_text(encoding="utf-8"))
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", t):
        if "/" in m.group(1) or not (bspc.FLAT / m.group(1)).exists():
            errs.append(f"unresolved or non-flat figure path: {m.group(1)}")
    keys = set(re.findall(r"@\w+\{([^,\s]+),", (bspc.FLAT / "references.bib").read_text(encoding="utf-8")))
    cited = {k.strip() for m in re.finditer(r"\\cite\{([^}]*)\}", t) for k in m.group(1).split(",")}
    errs += [f"citation not in references.bib: {k}" for k in sorted(cited - keys)]
    if (bspc.FLAT / "references.bib").read_bytes() != (ROOT / "manuscript" / "references.bib").read_bytes():
        errs.append("source_flat/references.bib differs from manuscript/references.bib")
    for f in list(bspc.FLAT.glob("*.tex")) + list(bspc.FLAT.glob("*.bib")) + [SUPP]:
        bad = sorted({c for c in f.read_text(encoding="utf-8") if ord(c) > 127})
        if bad:
            errs.append(f"{f.name}: non-ASCII {bad}")
    return errs


def check_highlights() -> list[str]:
    p = SUB / "BSPC_Highlights.txt"
    bullets = [ln[2:] for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]
    errs = [] if 3 <= len(bullets) <= 5 else [f"{len(bullets)} highlights (need 3-5)"]
    errs += [f"highlight over 85 characters ({len(b)}): {b}" for b in bullets if len(b) > 85]
    return errs


def check_graphical_abstract() -> list[str]:
    if not GA_PNG.exists():
        return ["BSPC_Graphical_Abstract.png missing (run scripts/generate_bspc_graphical_abstract.py)"]
    from PIL import Image
    with Image.open(GA_PNG) as im:
        w, h = im.size
        dpi = im.info.get("dpi", (0, 0))
    errs = []
    if w < 1328 or h < 531:
        errs.append(f"graphical abstract {w}x{h} smaller than 1328x531")
    if abs(w / h - 2.5) > 0.01:
        errs.append(f"graphical abstract ratio {w / h:.3f} is not 5:2")
    if min(dpi) < 299.5:
        errs.append(f"graphical abstract DPI {dpi} < 300")
    for ext in ("tiff", "pdf"):
        if not (SUB / f"BSPC_Graphical_Abstract.{ext}").exists():
            errs.append(f"BSPC_Graphical_Abstract.{ext} missing")
    return errs


def check_numbers() -> tuple[list[str], dict]:
    """Headline tokens of the manuscript audit must appear in the BSPC text; every prose number must trace to a
    source artifact (the manuscript audit SOURCES plus the software-version files)."""
    texts = {MAIN.name: MAIN.read_text(encoding="utf-8"), SUPP.name: SUPP.read_text(encoding="utf-8")}
    corpus = ms_audit.norm_numbers(" ".join(ms_audit.strip_comments(t) for t in texts.values()))
    primary = ms_audit.norm_numbers(ms_audit.NUMBERS_MD.read_text(encoding="utf-8"))
    sources = ms_audit.SOURCES + EXTRA_SOURCES
    corpora = {s: ms_audit.norm_numbers((ROOT / s).read_text(encoding="utf-8")) for s in sources}
    errs, n_head = [], 0
    for label, tokens in ms_audit.HEADLINES.items():
        for tok in tokens:
            n_head += 1
            if not ms_audit.contains_number(corpus, tok.lstrip("+")):
                errs.append(f"headline {tok} ({label}) missing from the BSPC text")
            if not ms_audit.contains_number(primary, tok if tok.startswith("+") else tok.lstrip("+")):
                errs.append(f"headline {tok} ({label}) missing from docs/MANUSCRIPT_NUMBERS.md")
    traced, untraced = 0, []
    for name, t in texts.items():
        t = t.split("\\begin{document}", 1)[1]                      # preamble holds layout lengths only
        # tables are script-generated; their cells are checked by check_tables() against manuscript/tables/
        t = re.sub(r"\\begin\{(table|sidewaystable)\}.*?\\end\{\1\}", " ", t, flags=re.S)
        t = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", " ", t, flags=re.S)
        t = re.sub(r"\\(journal|url|cortext)\{[^}]*\}", " ", t)
        t = re.sub(r"\\affiliation\[[^\]]*\]\{.*?\}\s*\n\s*\n", " ", t, flags=re.S)   # postal address, not a result
        for tok in ms_audit.prose_numbers(t):
            if any(ms_audit.contains_number(corpora[s], tok) for s in sources):
                traced += 1
            else:
                untraced.append(f"{name}: {tok}")
    errs += [f"number not found in any source artifact: {u}" for u in untraced]
    return errs, {"headlines": n_head, "traced": traced, "untraced": untraced}


def check_tables() -> list[str]:
    """Every inlined table keeps the caption, label and tabular body of its manuscript/tables/ source verbatim."""
    errs = []
    corpus = {MAIN.name: MAIN.read_text(encoding="utf-8"), SUPP.name: SUPP.read_text(encoding="utf-8")}
    expect = {MAIN.name: [f"tab{i}" for i in range(1, 7)], SUPP.name: ["tabA1", "tabA2", "tabA3", "tabA4", "tabA5"]}
    for fname, prefixes in expect.items():
        for pre in prefixes:
            src = next((ROOT / "manuscript" / "tables").glob(f"{pre}_*.tex"))
            s = src.read_text(encoding="utf-8")
            for part in (re.search(r"\\caption\{.*?\}\n", s, re.S).group(0),
                         re.search(r"\\label\{[^}]*\}", s).group(0),
                         re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", s, re.S).group(0)):
                if part not in corpus[fname]:
                    errs.append(f"{fname}: {src.name} not inlined verbatim ({part[:40]!r})")
    return errs


def run() -> tuple[bool, dict]:
    checks = {
        "manuscript_unchanged": check_manuscript_unchanged(),
        "audit_logs": check_seals(),
        "sources_current": check_sources_current(),
        "main_bspc": check_main(),
        "flat_source": check_flat(),
        "highlights": check_highlights(),
        "graphical_abstract": check_graphical_abstract(),
        "tables_verbatim": check_tables(),
    }
    checks["numbers"], nums = check_numbers()
    n_audit, n_tokens = abstract_words(MAIN.read_text(encoding="utf-8"))
    report = {"checks": checks, "numbers": nums, "abstract_words": n_audit, "abstract_tokens": n_tokens}
    return not any(checks.values()), report


def main() -> int:
    ok, rep = run()
    for name, errs in rep["checks"].items():
        print(f"[{'PASS' if not errs else 'FAIL'}] {name}" + ("" if not errs else f" ({len(errs)})"))
        for e in errs:
            print(f"    - {e}")
    print(f"\nabstract: {rep['abstract_words']} words (audit counter), {rep['abstract_tokens']} whitespace tokens")
    print(f"headline values checked: {rep['numbers']['headlines']}; prose numbers traced: "
          f"{rep['numbers']['traced']} (untraced {len(rep['numbers']['untraced'])})")
    print("\nBSPC AUDIT " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

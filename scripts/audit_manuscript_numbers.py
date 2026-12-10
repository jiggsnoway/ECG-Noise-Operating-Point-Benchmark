"""Phase 8 manuscript audit: paths, placeholders, citations, numbers, static LaTeX structure, seal.

Checks (exit 1 if any FAIL):
  1. every \\input / \\includegraphics target exists inside manuscript/ (no ``../`` or absolute paths);
  2. no NaN / TODO_NUMBER / TBD / ``??`` placeholders in sections/ or tables/;
  3. every \\cite key resolves in references.bib; any remaining ``% TODO_VERIFY_BIB`` entry FAILS (Phase 8C);
  4. headline numbers appear in the manuscript AND verbatim in docs/MANUSCRIPT_NUMBERS.md;
     every other decimal number (and integer >= 100) in the prose is found in a named source artifact;
  5. synced figures/tables match their generated sources (scripts/sync_manuscript_assets.py --check);
  6. static LaTeX check: brace balance, \\begin/\\end nesting, tabular column counts;
  7. logs/test_unlock_audit.log is byte-identical to the Phase 6B entry (SHA-256, 1 line);
  8. every .tex/.bib in the bundle is pure ASCII (pdfLaTeX-safe);
  9. no author-metadata placeholder (``*_PLACEHOLDER``, ``AUTHOR~NAME~n``, ...) remains in main.tex/sections.
 10. D-63 wording: no "preregist*" claims, FAR@95 only as the oracle label, abstract <= 250 words.
Also prints per-section word counts.

    python scripts/audit_manuscript_numbers.py [--json report.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
NUMBERS_MD = ROOT / "docs" / "MANUSCRIPT_NUMBERS.md"
AUDIT_LOG = ROOT / "logs" / "test_unlock_audit.log"
AUDIT_SHA256 = "318cb9536129f2bbbf197a376e63b52ce535c0faf93dca41061c8c044442e200"

# Source artifacts a prose number may come from (MANUSCRIPT_NUMBERS.md first: it is the primary sheet).
SOURCES = [
    "docs/MANUSCRIPT_NUMBERS.md",
    "results/tables/latex/tab1_confirmatory_d60.tex",
    "results/tables/latex/tab2_fold10_6models.tex",
    "results/tables/latex/tab3_ablations_and_oracle.tex",
    "results/tables/latex/tab4_deployment_profile.tex",
    "results/tables/latex/tab5_posthoc_exploratory.tex",
    "results/tables/phase1_data_audit.json",        # cohort counts
    "results/tables/phase6_test_meta.json",         # bootstrap, Fold-9/10 sizes
    "data/splits/nstdb_partitions.json",            # NSTDB boundaries
    "docs/decision_log.md",                         # D-60 protocol (guards, 240.8 s, 51 runs)
    "configs/base_noise_aware.yaml",                # noise-aware regime, FA-loss params, schedule
    "experiments/hpo.py",                           # shared HPO search space
    "docs/literature_review.md",                    # literature values quoted in Related Work
    "results/tables/latex/tab6_external_georgia.tex",   # Phase 9B.2 Georgia table (separate cohort)
    "results/tables/phase9b2_external_cohort.csv",      # Georgia cohort accounting
    "results/sqi/blind_sqi_estimator_meta.json",        # blind SQI estimator (Folds 1-8 training counts)
    "configs/external/georgia_snomed_map.yaml",         # D-64 label crosswalk
    "results/tables/phase10_georgia_mi_posthoc.md",     # post hoc MI uncertainty (Clopper-Pearson, MI-excluded)
    "docs/protocol_chronology.md",                      # commit, release and audit-log timestamps
]

# Headline claims: each token must appear in the manuscript prose and verbatim in MANUSCRIPT_NUMBERS.md.
HEADLINES = {
    "F1.1 -6 dB FAR BiMamba-2 NA / ResNet18-1D NA": ["0.6858", "0.5680"],
    "F1.1 delta, CI, Holm p": ["+0.1179", "+0.0646", "+0.1433", "0.004"],
    "F1.2 -6 dB AUROC": ["0.8716", "0.8718", "0.0002"],
    "F1.3 / F1.4 deltas": ["+0.0251", "0.615", "+0.0129"],
    "F2.1 clean AUROC NI": ["0.9070", "0.9089", "0.0020", "0.0048"],
    "F3 range of NA - clean -6 dB FAR": ["0.1349", "0.3041", "0.006"],
    "F4 FA - BCE -6 dB FAR": ["+0.0356", "0.250", "+0.0774", "0.003", "+0.0430", "0.042"],
    "F4 clean AUROC NI deltas": ["0.0037", "0.0016", "0.0040"],
    "oracle FAR and shift error (-6 dB)": ["0.566", "0.564", "+0.120", "+0.127", "+0.004"],
    "SNR-matched Fold-9 thresholds (exploratory)": ["0.686", "0.554", "0.099", "0.010", "0.500", "+0.030"],
    "SNR-matched sensitivity range": ["0.939", "0.949"],
    "FA-loss calibration intercept / mean P": ["1.145", "1.125", "1.096", "0.414", "0.394", "0.392", "0.259"],
    "deployment latency": ["4.45", "5.38", "31.37", "0.080", "2.739", "4.03", "243.50", "87.5"],
    "cohort and bootstrap": ["2146", "1917", "2158", "1877", "513", "2000"],
    # Phase 9B.2 (D-65): Georgia G12EC, a separate cohort (MANUSCRIPT_NUMBERS.md section 9B)
    "9B cohort accounting": ["10344", "46", "1650", "8064", "8648"],
    "9B E1 range (NA - clean, -6 dB FAR)": ["0.047", "0.210"],
    "9B E2 BiMamba-2 NA - ResNet18-1D NA": ["0.771", "0.698", "+0.073", "+0.069", "+0.077", "0.998"],
    "9B E3 routed - locked FAR, -6 dB": ["0.105", "0.112", "0.040", "0.666", "0.643", "0.658"],
    "9B E3 realised sensitivity": ["0.956", "0.911", "0.973", "0.937", "0.931", "0.906"],
    "9B as-recorded transfer": ["0.781", "0.808", "0.885", "0.910", "0.549", "0.606"],
    "9B blind estimator": ["2.22", "0.928", "19.70", "0.662", "0.544", "0.953"],
}
EXTERNAL_AUDIT_LOG = ROOT / "logs" / "external_eval_audit.log"
EXTERNAL_RECORD = ROOT / "docs" / "external_eval_audit_record.txt"
EXTERNAL_SHA256 = "834aceb72f0f495b04989f7124fdcfcb449f84d036c6a19daef4c0661c26f34e"
PROTOCOL_COMMIT = "a9d802c1ac494631e4da066a68ef1779a9b8528c"
REPO_URL = "https://github.com/jiggsnoway/ECG-Noise-Operating-Point-Benchmark"
RELEASE_URL = REPO_URL + "/releases/tag/d64-protocol-lock"
# file -> URLs that must appear in it (comments ignored)
URL_REQUIREMENTS = {"main.tex": [REPO_URL], "sections/07_appendix.tex": [REPO_URL],
                    "sections/03_methods.tex": [RELEASE_URL], "sections/05_discussion.tex": [RELEASE_URL]}

PLACEHOLDER_RE = re.compile(r"\bNaN\b|TODO_NUMBER|\bTBD\b|\?\?")
AUTHOR_PLACEHOLDER_RE = re.compile(r"(?:[A-Z]+\\_)*PLACEHOLDER|AUTHOR~NAME~\d|AFFILIATION\\_\d|MONTH DD, YYYY")


# ---------------------------------------------------------------------------------------------------------------
def strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def tex_files() -> list[Path]:
    return [MS / "main.tex"] + sorted((MS / "sections").glob("*.tex")) + sorted((MS / "tables").glob("*.tex"))


def norm_numbers(text: str) -> str:
    """Remove digit-group separators (1,234 / 1 234) so counts compare regardless of formatting."""
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    return re.sub(r"(?<=\d)[ \u2009\u202f](?=\d{3}(?!\d))", "", text)


def prose_numbers(text: str) -> list[str]:
    t = strip_comments(text)
    t = re.sub(r"\\(label|ref|cite|input|eqref|texttt|url)\{[^}]*\}", " ", t)
    t = re.sub(r"\\includegraphics(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?", " ", t)
    t = norm_numbers(t)
    decimals = re.findall(r"(?<![\w.])\d+\.\d+(?![\d.])", t)
    integers = [m for m in re.findall(r"(?<![\w.])\d+(?![\w.])", t) if int(m) >= 100]
    return decimals + integers


def contains_number(corpus: str, token: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(token)}(?![\d])", corpus) is not None


# ---------------------------------------------------------------------------------------------------------------
def check_paths() -> list[str]:
    errors = []
    for f in tex_files():
        text = strip_comments(f.read_text(encoding="utf-8"))
        for m in re.finditer(r"\\input\{([^}]*)\}", text):
            target = m.group(1)
            p = MS / (target if target.endswith(".tex") else target + ".tex")
            if ".." in target or target.startswith("/") or ":" in target:
                errors.append(f"{f.name}: \\input{{{target}}} leaves manuscript/")
            elif not p.exists():
                errors.append(f"{f.name}: \\input{{{target}}} missing ({p.relative_to(ROOT)})")
        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", text):
            target = m.group(1)
            if ".." in target or target.startswith("/") or ":" in target:
                errors.append(f"{f.name}: \\includegraphics{{{target}}} leaves manuscript/")
            elif not ((MS / "figures" / target).exists() or (MS / target).exists()):
                errors.append(f"{f.name}: figure {target} missing")
    return errors


def check_placeholders() -> list[str]:
    errors = []
    for f in sorted((MS / "sections").glob("*.tex")) + sorted((MS / "tables").glob("*.tex")):
        for i, line in enumerate(strip_comments(f.read_text(encoding="utf-8")).splitlines(), 1):
            if PLACEHOLDER_RE.search(line):
                errors.append(f"{f.relative_to(MS)}:{i}: placeholder: {line.strip()[:80]}")
    return errors


def parse_bib() -> tuple[dict[str, str], dict[str, str]]:
    """Return {key: entry type} and {key: TODO_VERIFY_BIB note} (note = the comment line above the entry)."""
    text = (MS / "references.bib").read_text(encoding="utf-8")
    keys, todo = {}, {}
    prev = ""
    for line in text.splitlines():
        m = re.match(r"@(\w+)\{([^,\s]+),", line)
        if m:
            keys[m.group(2)] = m.group(1).lower()
            if "TODO_VERIFY_BIB" in prev:
                todo[m.group(2)] = prev.split("TODO_VERIFY_BIB:", 1)[-1].strip()
        if line.strip():
            prev = line
    return keys, todo


def check_citations() -> tuple[list[str], list[str], dict[str, str], list[str]]:
    keys, todo = parse_bib()
    cited: list[str] = []
    for f in tex_files():
        for m in re.finditer(r"\\cite\{([^}]*)\}", strip_comments(f.read_text(encoding="utf-8"))):
            cited += [k.strip() for k in m.group(1).split(",") if k.strip()]
    missing = sorted({k for k in cited if k not in keys})
    unused = sorted(set(keys) - set(cited))
    errors = [f"\\cite key not in references.bib: {k}" for k in missing]
    return errors, sorted(set(cited)), todo, unused


def check_numbers() -> tuple[list[str], dict]:
    errors = []
    primary = norm_numbers(NUMBERS_MD.read_text(encoding="utf-8"))
    corpora = {s: norm_numbers((ROOT / s).read_text(encoding="utf-8")) for s in SOURCES}
    prose = {f: (MS / "sections" / f).read_text(encoding="utf-8")
             for f in sorted(p.name for p in (MS / "sections").glob("*.tex"))}
    all_prose = norm_numbers(" ".join(strip_comments(t) for t in prose.values()))
    headline_rows = []
    for label, tokens in HEADLINES.items():
        for tok in tokens:
            bare = tok.lstrip("+")
            in_ms = contains_number(all_prose, bare)
            in_src = contains_number(primary, tok if tok.startswith("+") else bare)
            headline_rows.append({"claim": label, "value": tok, "in_manuscript": in_ms, "in_MANUSCRIPT_NUMBERS": in_src})
            if not in_ms:
                errors.append(f"headline value {tok} ({label}) not found in manuscript prose")
            if not in_src:
                errors.append(f"headline value {tok} ({label}) not found in docs/MANUSCRIPT_NUMBERS.md")
    traced, untraced = 0, []
    by_source: dict[str, int] = {}
    for fname, text in prose.items():
        for tok in prose_numbers(text):
            src = next((s for s in SOURCES if contains_number(corpora[s], tok)), None)
            if src is None:
                untraced.append(f"{fname}: {tok}")
            else:
                traced += 1
                by_source[src] = by_source.get(src, 0) + 1
    errors += [f"number not found in any source artifact: {u}" for u in untraced]
    return errors, {"headlines": headline_rows, "prose_numbers_traced": traced, "by_source": by_source,
                    "untraced": untraced}


def check_sync() -> list[str]:
    sys.path.insert(0, str(ROOT))
    from scripts.sync_manuscript_assets import expected_files  # noqa: E402
    stale = [str(p.relative_to(ROOT)) for p, data in expected_files().items()
             if not p.exists() or p.read_bytes() != data]
    return [f"stale or missing synced asset: {s} (run scripts/sync_manuscript_assets.py)" for s in stale]


def _colspec_count(spec: str) -> int:
    spec = re.sub(r"@\{[^}]*\}|!\{[^}]*\}", "", spec)
    spec = re.sub(r"\*\{(\d+)\}\{([^}]*)\}", lambda m: m.group(2) * int(m.group(1)), spec)
    spec = re.sub(r"[pmb]\{[^}]*\}", "l", spec)
    return len(re.findall(r"[lcrX]", spec))


def check_static(f: Path) -> list[str]:
    errors = []
    text = strip_comments(f.read_text(encoding="utf-8"))
    body = re.sub(r"\\[{}]", "", text)
    depth = 0
    for ch in body:
        depth += ch == "{"
        depth -= ch == "}"
        if depth < 0:
            errors.append(f"{f.relative_to(MS)}: unmatched closing brace")
            break
    if depth > 0:
        errors.append(f"{f.relative_to(MS)}: {depth} unclosed brace(s)")
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]*)\}", text):
        kind, env = m.groups()
        if kind == "begin":
            stack.append(env)
        elif not stack or stack.pop() != env:
            errors.append(f"{f.relative_to(MS)}: \\end{{{env}}} does not match the open environment")
            break
    if stack and f.name != "main.tex":
        errors.append(f"{f.relative_to(MS)}: unclosed environment(s) {stack}")
    if f.name == "main.tex" and stack:
        errors.append(f"main.tex: unclosed environment(s) {stack}")
    for m in re.finditer(r"\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*\})*)\}(.*?)\\end\{tabular\}", text, re.S):
        ncol = _colspec_count(m.group(1))
        for row in re.split(r"\\\\", m.group(2)):
            row = re.sub(r"\\(toprule|midrule|bottomrule|hline)|\\cmidrule(\([^)]*\))?\{[^}]*\}", "", row).strip()
            if not row:
                continue
            cells = row.count("&") + 1
            for mc in re.finditer(r"\\multicolumn\{(\d+)\}", row):
                cells += int(mc.group(1)) - 1
            if cells != ncol:
                errors.append(f"{f.relative_to(MS)}: row has {cells} cells, tabular declares {ncol}: {row[:60]}")
    return errors


def check_ascii() -> list[str]:
    """pdfLaTeX safety: every .tex / .bib in the bundle must be pure ASCII (use LaTeX accent escapes)."""
    errors = []
    for f in tex_files() + [MS / "references.bib"]:
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            bad = sorted({c for c in line if ord(c) > 127})
            if bad:
                errors.append(f"{f.relative_to(MS)}:{i}: non-ASCII {bad}")
    return errors


def check_author_placeholders() -> list[str]:
    """No author-metadata placeholder may remain in main.tex or the section files (comments ignored)."""
    errors = []
    for f in [MS / "main.tex"] + sorted((MS / "sections").glob("*.tex")):
        for i, line in enumerate(strip_comments(f.read_text(encoding="utf-8")).splitlines(), 1):
            for m in AUTHOR_PLACEHOLDER_RE.findall(line):
                errors.append(f"{f.relative_to(MS)}:{i}: placeholder {m}")
    return errors


def check_seal() -> list[str]:
    data = AUDIT_LOG.read_bytes()
    errors = []
    if hashlib.sha256(data).hexdigest() != AUDIT_SHA256:
        errors.append("logs/test_unlock_audit.log SHA-256 changed")
    if len(data.splitlines()) != 1:
        errors.append(f"logs/test_unlock_audit.log has {len(data.splitlines())} lines (expected 1)")
    return errors


def check_external_seal() -> list[str]:
    """Phase 9B.2: the Georgia audit log holds one clean entry at the protocol commit, matches its tracked copy
    byte for byte, and has the recorded SHA-256."""
    errors = []
    if not EXTERNAL_RECORD.exists():
        return ["docs/external_eval_audit_record.txt missing"]
    rec = EXTERNAL_RECORD.read_bytes()
    if hashlib.sha256(rec).hexdigest() != EXTERNAL_SHA256:
        errors.append("docs/external_eval_audit_record.txt SHA-256 changed")
    lines = rec.decode("utf-8").splitlines()
    if len(lines) != 1 or f"commit={PROTOCOL_COMMIT}" not in lines[0] or "dataset=georgia_g12ec" not in lines[0]:
        errors.append("external audit record is not a single georgia_g12ec entry at the protocol commit")
    if EXTERNAL_AUDIT_LOG.exists() and EXTERNAL_AUDIT_LOG.read_bytes() != rec:
        errors.append("logs/external_eval_audit.log differs from docs/external_eval_audit_record.txt")
    return errors


def check_urls() -> list[str]:
    """Live repository / protocol-release URLs present; the old 'upon publication' availability text is gone."""
    errors = []
    for rel, urls in URL_REQUIREMENTS.items():
        text = strip_comments((MS / rel).read_text(encoding="utf-8"))
        for u in urls:
            if f"\\url{{{u}}}" not in text:
                errors.append(f"{rel}: missing \\url{{{u}}}")
    for f in [MS / "main.tex"] + sorted((MS / "sections").glob("*.tex")):
        if re.search(r"upon\s+publication", strip_comments(f.read_text(encoding="utf-8")), re.I):
            errors.append(f"{f.relative_to(MS)}: placeholder availability text ('upon publication')")
    return errors


ABSTRACT_MAX_WORDS = 250


def check_terminology() -> list[str]:
    """D-63 wording rules (comments ignored):
    - no 'preregistered' / 'pre-registered' / 'preregistration' claims (the plan was internally pre-specified);
    - the retired \\farns macro is not used;
    - a literal FAR@95 appears only as the oracle iso-sensitivity label (the word 'oracle' earlier on the line,
      or the \\faroracle definition), never for frozen-threshold values;
    - \\faroracle is always introduced as 'oracle' or 'iso-sensitivity';
    - the abstract stays within ABSTRACT_MAX_WORDS words."""
    errors = []
    for f in tex_files():
        rel = f.relative_to(MS)
        prev = ""
        for i, raw in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            line = strip_comments(raw)
            ctx_prev, prev = prev, line          # qualifier may sit at the end of the previous source line
            if re.search(r"pre-?regist", line, re.I):
                errors.append(f"{rel}:{i}: 'preregist*' wording (use 'internally pre-specified', D-63)")
            if "\\farns" in line:
                errors.append(f"{rel}:{i}: retired macro \\farns (use \\fartau or \\faroracle, D-63)")
            for m in re.finditer(r"FAR\}?@95", line):
                if "\\newcommand{\\faroracle}" not in line and not re.search(r"oracle", line[:m.start()], re.I):
                    errors.append(f"{rel}:{i}: FAR@95 label without 'oracle' (frozen thresholds = FAR_tau95)")
            for m in re.finditer(r"\\faroracle\b", line):
                if line.startswith("\\newcommand"):
                    continue
                before = (ctx_prev.rstrip() + " " + line[:m.start()])[-40:]
                if not re.search(r"oracle|iso-sensitivity", before, re.I):
                    errors.append(f"{rel}:{i}: \\faroracle not introduced as oracle / iso-sensitivity")
    abstract = (MS / "sections" / "00_abstract.tex").read_text(encoding="utf-8")
    body = abstract.split("\\begin{abstract}", 1)[-1].split("\\end{abstract}", 1)[0]
    n = word_count(body)
    if n > ABSTRACT_MAX_WORDS:
        errors.append(f"sections/00_abstract.tex: abstract has {n} words (> {ABSTRACT_MAX_WORDS})")
    return errors


def word_count(text: str) -> int:
    t = strip_comments(text)
    t = re.sub(r"\\(label|ref|cite|input|includegraphics)(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", " ", t, flags=re.S)
    t = re.sub(r"\\[a-zA-Z]+\*?", " ", t)
    t = re.sub(r"[{}$\\~&_^]", " ", t)
    return len(re.findall(r"[A-Za-z0-9][\w\-.%+/]*", t))


# ---------------------------------------------------------------------------------------------------------------
def run() -> tuple[bool, dict]:
    report: dict = {}
    checks: dict[str, list[str]] = {}
    checks["paths"] = check_paths()
    checks["placeholders"] = check_placeholders()
    cite_err, cited, todo, unused = check_citations()
    checks["citations"] = cite_err
    checks["numbers"], report["numbers"] = check_numbers()
    checks["sync"] = check_sync()
    checks["static_latex"] = [e for f in tex_files() for e in check_static(f)]
    checks["ascii"] = check_ascii()
    checks["author_placeholders"] = check_author_placeholders()
    checks["seal"] = check_seal()
    # Phase 8C: every bibliography entry must be verified; any remaining TODO_VERIFY_BIB flag fails the audit
    checks["unverified_bib"] = [f"references.bib: {k} still flagged TODO_VERIFY_BIB" for k in sorted(todo)]
    # Phase 9A (D-63): FAR terminology and pre-specification wording; abstract length
    checks["terminology"] = check_terminology()
    # Phase 9B.2 (D-65): Georgia external seal and live GitHub URLs
    checks["external_seal"] = check_external_seal()
    checks["urls"] = check_urls()
    report["checks"] = checks
    report["cited_keys"] = cited
    report["todo_verify_bib"] = todo
    report["unused_bib_keys"] = unused
    report["word_counts"] = {p.name: word_count(p.read_text(encoding="utf-8"))
                             for p in sorted((MS / "sections").glob("*.tex"))}
    main_text = (MS / "main.tex").read_text(encoding="utf-8")
    report["author_placeholders"] = sorted(set(AUTHOR_PLACEHOLDER_RE.findall(main_text)))
    text = strip_comments(" ".join(p.read_text(encoding="utf-8") for p in tex_files()))
    report["figures"] = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", text)))
    report["tables"] = sorted(set(m for m in re.findall(r"\\input\{(tables/[^}]*)\}", text)))
    ok = not any(checks.values())
    return ok, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, help="also write the full report as JSON")
    args = ap.parse_args(argv)
    ok, rep = run()
    for name, errs in rep["checks"].items():
        print(f"[{'PASS' if not errs else 'FAIL'}] {name}" + ("" if not errs else f" ({len(errs)})"))
        for e in errs:
            print(f"    - {e}")
    n = rep["numbers"]
    print(f"\nheadline values reconciled with MANUSCRIPT_NUMBERS.md: "
          f"{sum(r['in_manuscript'] and r['in_MANUSCRIPT_NUMBERS'] for r in n['headlines'])}/{len(n['headlines'])}")
    print(f"prose numbers traced to a source artifact: {n['prose_numbers_traced']} "
          f"(untraced {len(n['untraced'])})")
    for s, c in sorted(n["by_source"].items(), key=lambda x: -x[1]):
        print(f"    {c:4d}  {s}")
    print("\nword counts (sections, figure captions excluded):")
    for k, v in rep["word_counts"].items():
        print(f"    {v:5d}  {k}")
    print(f"    {sum(rep['word_counts'].values()):5d}  total")
    print(f"\nfigures: {', '.join(rep['figures'])}")
    print(f"tables:  {', '.join(rep['tables'])}")
    print(f"\ncited keys: {len(rep['cited_keys'])}; unused bib entries: {rep['unused_bib_keys'] or 'none'}")
    print(f"TODO_VERIFY_BIB entries ({len(rep['todo_verify_bib'])}):")
    for k, v in rep["todo_verify_bib"].items():
        print(f"    {k}: {v}")
    print(f"\nauthor-metadata placeholders in main.tex: {', '.join(rep['author_placeholders'])}")
    if args.json:
        args.json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nAUDIT " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

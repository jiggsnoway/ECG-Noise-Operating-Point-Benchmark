"""External-cohort seal (Phase 9B, draft D-64). Separate from, and never touching, the PTB-XL Fold-10 seal.

Any code path that reads external (e.g. Georgia G12EC) waveforms or labels for evaluation must first call
`begin_external_session(allow, dataset, context)`:
  - `allow` must be exactly True (from the explicit CLI flag --allow-external-eval);
  - the git working tree must be clean (provenance; the frozen protocol commit must be what runs);
  - exactly ONE line is appended to logs/external_eval_audit.log per evaluation invocation.
logs/test_unlock_audit.log (the Fold-10 unlock record) is never opened by this module.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_AUDIT_LOG = ROOT / "logs" / "external_eval_audit.log"
FOLD10_AUDIT_LOG = ROOT / "logs" / "test_unlock_audit.log"


class ExternalSealError(PermissionError):
    pass


_SESSION = {"active": False, "dataset": None}


def _git() -> dict:
    from src.utils.run_io import git_info
    return git_info()


def begin_external_session(allow: bool, dataset: str, context: str = "", audit_log: Path | None = None,
                           git: dict | None = None) -> dict:
    """Open one audited external-evaluation session. Returns the git info that was logged."""
    if allow is not True:
        raise ExternalSealError(f"external dataset '{dataset}' is sealed: pass --allow-external-eval explicitly "
                                f"(context: {context or 'unspecified'})")
    log = Path(audit_log) if audit_log is not None else EXTERNAL_AUDIT_LOG
    if log.resolve() == FOLD10_AUDIT_LOG.resolve():
        raise ExternalSealError("the external audit log must not be the Fold-10 test-unlock log")
    g = git if git is not None else _git()
    if g.get("dirty") is not False or g.get("commit") in (None, "", "unknown"):
        raise ExternalSealError(f"external evaluation needs a clean git tree at a known commit (got {g})")
    if _SESSION["active"]:
        raise ExternalSealError("an external evaluation session is already active in this process")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{_dt.datetime.now().isoformat(timespec='seconds')}\tcommit={g['commit']}\tdataset={dataset}"
                f"\t{context}\n")
    _SESSION.update(active=True, dataset=dataset)
    return g


def require_external_access(dataset: str) -> None:
    if not (_SESSION["active"] and _SESSION["dataset"] == dataset):
        raise ExternalSealError(f"no active external evaluation session for '{dataset}'")


def end_external_session() -> None:
    _SESSION.update(active=False, dataset=None)

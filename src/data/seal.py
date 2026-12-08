"""Fold 10 (held-out test) seal.

Any code path that would materialise Fold 10 data must call `require_test_access(allow)`.
`allow` must come from the explicit CLI flag `--allow-sealed-test` (default False). Every allowed
access is appended to logs/test_unlock_audit.log with a timestamp and git commit.

Phase 6 (D-60): `begin_test_session(allow, context)` writes ONE audit entry for a whole evaluation invocation;
while the session is active, further `require_test_access(True, ...)` calls (one per Fold-10 dataset instance)
are allowed without appending more lines. `allow` must still be exactly True on every call.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT_LOG = ROOT / "logs" / "test_unlock_audit.log"
SEALED_FOLDS = (10,)


class SealedTestError(PermissionError):
    pass


_SESSION = {"active": False, "context": None}


def _git_commit() -> str:
    from src.utils.run_io import git_info
    return git_info()["commit"]


def require_test_access(allow: bool, context: str = "") -> None:
    if allow is not True:
        raise SealedTestError(
            "Fold 10 is sealed. Pass --allow-sealed-test explicitly to evaluate on it "
            f"(context: {context or 'unspecified'}).")
    if _SESSION["active"]:
        return
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_LOG, "a", encoding="utf-8") as f:
        f.write(f"{_dt.datetime.now().isoformat(timespec='seconds')}\tcommit={_git_commit()}\t{context}\n")


def begin_test_session(allow: bool, context: str) -> None:
    """One audited unlock for a whole Phase 6 evaluation invocation (writes exactly one audit line)."""
    require_test_access(allow, context=f"SESSION {context}")
    _SESSION.update(active=True, context=context)


def end_test_session() -> None:
    _SESSION.update(active=False, context=None)


def session_active() -> bool:
    return bool(_SESSION["active"])

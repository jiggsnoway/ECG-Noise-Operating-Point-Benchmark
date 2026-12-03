"""Keep Windows from idle-sleeping / entering Modern Standby while long jobs run (zero dependencies).

Phase 3A-2 showed Modern Standby (Kernel-Power 506/507) suspending a training batch for up to ~53 min.
`SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` tells the OS the system is in use until the
flag is cleared; the display may still turn off. It does not override a user-initiated sleep (lid close
with that policy, power button, Start > Sleep). No-op on non-Windows platforms.

Usage:
    with keep_awake("final runs"):
        ...
"""
from __future__ import annotations

import sys
from contextlib import contextmanager

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _set_state(flags: int) -> bool:
    """Returns True if the call succeeded (non-zero previous state), False otherwise / on non-Windows."""
    if sys.platform != "win32":
        return False
    import ctypes
    fn = ctypes.windll.kernel32.SetThreadExecutionState
    fn.restype = ctypes.c_uint32
    fn.argtypes = [ctypes.c_uint32]
    return fn(flags) != 0


@contextmanager
def keep_awake(reason: str = "", verbose: bool = True):
    active = _set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    if verbose:
        state = "active" if active else ("unavailable" if sys.platform == "win32" else "no-op (non-Windows)")
        print(f"[keep_awake] {state}{f' ({reason})' if reason else ''}", flush=True)
    try:
        yield active
    finally:
        if active:
            _set_state(ES_CONTINUOUS)
            if verbose:
                print("[keep_awake] released", flush=True)

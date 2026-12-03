"""keep_awake guard: correct SetThreadExecutionState flags, always released, no-op off Windows."""
from __future__ import annotations

import sys

import pytest

from src.utils import keep_awake as ka


def test_flags_set_and_released(monkeypatch):
    calls = []
    monkeypatch.setattr(ka, "_set_state", lambda f: calls.append(f) or True)
    with ka.keep_awake("test", verbose=False) as active:
        assert active
        assert calls == [0x80000001]
    assert calls == [0x80000001, 0x80000000]


def test_released_on_exception(monkeypatch):
    calls = []
    monkeypatch.setattr(ka, "_set_state", lambda f: calls.append(f) or True)
    with pytest.raises(RuntimeError):
        with ka.keep_awake(verbose=False):
            raise RuntimeError("boom")
    assert calls[-1] == ka.ES_CONTINUOUS


def test_no_release_when_unavailable(monkeypatch):
    calls = []
    monkeypatch.setattr(ka, "_set_state", lambda f: calls.append(f) or False)
    with ka.keep_awake(verbose=False) as active:
        assert not active
    assert calls == [0x80000001]


def test_noop_off_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert ka._set_state(ka.ES_CONTINUOUS | ka.ES_SYSTEM_REQUIRED) is False


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only API")
def test_real_call_on_windows():
    with ka.keep_awake(verbose=False) as active:
        assert active

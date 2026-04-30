"""Tests for core.text_to_traj — empty input, custom backend, concurrent lazy init."""
from __future__ import annotations

import threading

import pytest

from claude_text2traj import core
from claude_text2traj.backends import BackendInterface


KF = {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8}


class _StubBackend(BackendInterface):
    """A backend that returns a fixed payload and counts calls."""

    instances: int = 0

    def __init__(self):
        type(self).instances += 1
        self.calls: int = 0

    @property
    def name(self) -> str:
        return "stub:test"

    def generate(self, text: str) -> list[dict]:
        self.calls += 1
        return [dict(KF)]


def test_empty_text_raises_value_error():
    with pytest.raises(ValueError):
        core.text_to_traj("")


def test_whitespace_text_raises_value_error():
    with pytest.raises(ValueError):
        core.text_to_traj("   \n\t  ")


def test_non_string_raises_value_error():
    with pytest.raises(ValueError):
        core.text_to_traj(None)  # type: ignore[arg-type]


def test_explicit_backend_used():
    stub = _StubBackend()
    out = core.text_to_traj("hello", backend=stub)
    assert out == [KF]
    assert stub.calls == 1


def test_lazy_default_backend_singleton(monkeypatch):
    """Monkey-patch ClaudeBackend with the stub; concurrent first calls produce ONE instance."""
    core._reset_default_backend_for_tests()
    _StubBackend.instances = 0

    # Patch the lazy import path
    import claude_text2traj.backends.claude as claude_mod
    monkeypatch.setattr(claude_mod, "ClaudeBackend", _StubBackend)

    results: list = []
    errors: list = []

    def worker():
        try:
            results.append(core.text_to_traj("a cat purrs"))
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f"unexpected errors: {errors}"
    assert len(results) == 4
    assert _StubBackend.instances == 1, f"expected 1 backend instance, got {_StubBackend.instances}"

    # Cleanup so other tests aren't sticky.
    core._reset_default_backend_for_tests()


def test_prompt_version_constant_present():
    assert core._PROMPT_VERSION == "2"
    # docstring documents bump triggers
    assert "SYSTEM_PROMPT" in (core.__doc__ or "")
    assert "FEW_SHOT_EXAMPLES" in (core.__doc__ or "")

"""LocalBackend stub — Phase 2 placeholder, raises NotImplementedError on generate."""
from __future__ import annotations

import pytest

from claude_text2traj.backends import BackendInterface
from claude_text2traj.backends.local import LocalBackend


def test_local_backend_implements_interface():
    b = LocalBackend(model_path="/tmp/none")
    assert isinstance(b, BackendInterface)


def test_local_backend_name():
    assert LocalBackend("/tmp/foo").name.startswith("local:")


def test_local_backend_generate_raises():
    with pytest.raises(NotImplementedError):
        LocalBackend("/tmp/none").generate("anything")


def test_local_backend_signature_matches_claude_backend():
    from claude_text2traj.backends.claude import ClaudeBackend
    # Both expose `generate(text)` and `name` per the BackendInterface contract.
    assert hasattr(ClaudeBackend, "generate")
    assert hasattr(ClaudeBackend, "name")
    assert hasattr(LocalBackend, "generate")
    assert hasattr(LocalBackend, "name")

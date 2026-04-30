"""CLI tests — exit codes, stdout JSON purity, error routing."""
from __future__ import annotations

import io
import json

import pytest

from claude_text2traj import core
from claude_text2traj.__main__ import main
from claude_text2traj.backends import BackendInterface
from claude_text2traj.errors import BackendError, SchemaValidationError


KF = {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8}


class _OkStub(BackendInterface):
    @property
    def name(self) -> str:
        return "stub:ok"

    def generate(self, text: str) -> list[dict]:
        return [dict(KF)]


class _AuthFailStub(BackendInterface):
    @property
    def name(self) -> str:
        return "stub:auth-fail"

    def generate(self, text: str) -> list[dict]:
        raise BackendError("Anthropic API error: AuthenticationError: bad key")


class _BackendFailStub(BackendInterface):
    @property
    def name(self) -> str:
        return "stub:backend-fail"

    def generate(self, text: str) -> list[dict]:
        raise BackendError("malformed shape: no tool_use block")


class _SchemaFailStub(BackendInterface):
    @property
    def name(self) -> str:
        return "stub:schema-fail"

    def generate(self, text: str) -> list[dict]:
        raise SchemaValidationError("post-retry: still invalid")


@pytest.fixture(autouse=True)
def _reset_default():
    core._reset_default_backend_for_tests()
    yield
    core._reset_default_backend_for_tests()


def _patch_default(monkeypatch, backend):
    """Force the lazy default-backend lookup to return `backend`."""
    monkeypatch.setattr(core, "_get_default_backend", lambda: backend)


def test_no_args_returns_usage_exit_1(capsys):
    rc = main([])
    captured = capsys.readouterr()
    assert rc == 1
    assert "usage" in captured.err.lower()
    assert captured.out == ""


def test_empty_text_returns_exit_1(capsys):
    rc = main([""])
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""


def test_success_emits_only_json_to_stdout(capsys, monkeypatch):
    _patch_default(monkeypatch, _OkStub())
    rc = main(["a cat purrs"])
    captured = capsys.readouterr()
    assert rc == 0
    # stdout must round-trip through json.loads
    parsed = json.loads(captured.out)
    assert parsed == [KF]


def test_auth_failure_routed_to_exit_3(capsys, monkeypatch):
    _patch_default(monkeypatch, _AuthFailStub())
    rc = main(["any text"])
    captured = capsys.readouterr()
    assert rc == 3
    assert captured.out == ""
    assert "auth" in captured.err.lower()


def test_other_backend_error_routed_to_exit_2(capsys, monkeypatch):
    _patch_default(monkeypatch, _BackendFailStub())
    rc = main(["any text"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""


def test_schema_error_after_retry_routed_to_exit_2(capsys, monkeypatch):
    _patch_default(monkeypatch, _SchemaFailStub())
    rc = main(["any text"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""

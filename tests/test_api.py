"""Phase 4a — FastAPI server tests.

All tests mock LocalBackend so no GPU / model weights are needed.
"""
from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from claude_text2traj.errors import BackendError, SchemaValidationError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_client(adapter_path: str = ""):
    """Return a TestClient with a fresh app instance (env-controlled lifespan)."""
    env = {}
    if adapter_path:
        env["T2T_ADAPTER_PATH"] = adapter_path

    # Import here so the module is fresh-ish; env is read at lifespan startup
    from claude_text2traj.api.server import app

    with patch.dict(os.environ, env, clear=False):
        client = TestClient(app, raise_server_exceptions=False)
        return client


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_health_no_backend():
    """GET /health when T2T_ADAPTER_PATH is not set → 200 with backend=null."""
    env_patch = {k: v for k, v in os.environ.items() if k != "T2T_ADAPTER_PATH"}
    from claude_text2traj.api.server import app

    with patch.dict(os.environ, env_patch, clear=True):
        with TestClient(app) as client:
            resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["backend"] is None


def test_generate_no_backend_503():
    """POST /generate when backend not loaded → 503."""
    env_patch = {k: v for k, v in os.environ.items() if k != "T2T_ADAPTER_PATH"}
    from claude_text2traj.api.server import app

    with patch.dict(os.environ, env_patch, clear=True):
        with TestClient(app) as client:
            resp = client.post("/generate", json={"text": "a car passes left"})
    assert resp.status_code == 503


def test_generate_ok():
    """POST /generate with mocked backend → 200 with sources key."""
    fake_sources = [{"label": "test", "keyframes": [{"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8}]}]

    mock_backend = MagicMock()
    mock_backend.generate_sources.return_value = fake_sources
    mock_backend.name = "local:mock"

    from claude_text2traj.api.server import app

    with patch.dict(os.environ, {"T2T_ADAPTER_PATH": "/fake/path"}, clear=False):
        with patch("claude_text2traj.api.server.LocalBackend", return_value=mock_backend):
            with TestClient(app) as client:
                resp = client.post("/generate", json={"text": "a car passes left"})

    assert resp.status_code == 200
    data = resp.json()
    assert "sources" in data
    assert data["sources"] == fake_sources


def test_generate_bad_request_400():
    """POST /generate when generate_sources raises SchemaValidationError → 400."""
    mock_backend = MagicMock()
    mock_backend.generate_sources.side_effect = SchemaValidationError("bad")
    mock_backend.name = "local:mock"

    from claude_text2traj.api.server import app

    with patch.dict(os.environ, {"T2T_ADAPTER_PATH": "/fake/path"}, clear=False):
        with patch("claude_text2traj.api.server.LocalBackend", return_value=mock_backend):
            with TestClient(app) as client:
                resp = client.post("/generate", json={"text": "anything"})

    assert resp.status_code == 400


def test_generate_backend_error_400():
    """POST /generate when generate_sources raises BackendError → 400."""
    mock_backend = MagicMock()
    mock_backend.generate_sources.side_effect = BackendError("fail")
    mock_backend.name = "local:mock"

    from claude_text2traj.api.server import app

    with patch.dict(os.environ, {"T2T_ADAPTER_PATH": "/fake/path"}, clear=False):
        with patch("claude_text2traj.api.server.LocalBackend", return_value=mock_backend):
            with TestClient(app) as client:
                resp = client.post("/generate", json={"text": "anything"})

    assert resp.status_code == 400

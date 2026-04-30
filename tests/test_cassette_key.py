"""Cassette key parity — bumping _PROMPT_VERSION must change the lookup hash.

The cassette key is sha256(text || _PROMPT_VERSION || tool_def_version())[:16] (see
backends/recorded.py). _PROMPT_VERSION is bumped whenever SYSTEM_PROMPT or
FEW_SHOT_EXAMPLES change, and that bump MUST invalidate every existing cassette so
stale recordings cannot silently satisfy a new prompt surface.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from claude_text2traj import core
from claude_text2traj.backends.recorded import RecordedBackend, cassette_key
from claude_text2traj.errors import BackendError


TEXT = "a dog barks twice on the right"
KF = {"t": 0.0, "az": 0.5, "el": 0.0, "dist": 0.5, "gain": 0.8}


def test_prompt_version_bump_changes_cassette_key(monkeypatch):
    key_v1 = cassette_key(TEXT)
    monkeypatch.setattr(core, "_PROMPT_VERSION", "3")
    key_v2 = cassette_key(TEXT)
    assert key_v1 != key_v2, "bumping _PROMPT_VERSION must change the cassette key"


def test_prompt_version_bump_invalidates_existing_cassette(tmp_path: pathlib.Path, monkeypatch):
    # Record a cassette under the current prompt version.
    h_old = cassette_key(TEXT)
    (tmp_path / f"{h_old}.json").write_text(
        json.dumps({"recorded_at": "2026-04-27T12:00:00Z", "text": TEXT, "keyframes": [KF]})
    )
    backend = RecordedBackend(tmp_path)
    assert backend.generate(TEXT) == [KF]

    # Bump prompt version → lookup hash changes → no cassette match → BackendError.
    monkeypatch.setattr(core, "_PROMPT_VERSION", "3")
    h_new = cassette_key(TEXT)
    assert h_old != h_new
    with pytest.raises(BackendError):
        backend.generate(TEXT)


def test_cassette_key_stable_for_same_inputs():
    # Sanity: same text + same prompt-version + same tool-def-version → same key.
    assert cassette_key(TEXT) == cassette_key(TEXT)


def test_cassette_key_differs_per_text():
    assert cassette_key("text A") != cassette_key("text B")

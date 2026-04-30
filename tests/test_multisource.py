"""Tests for Phase 1.2 — multi-source schema, validation, and backends."""
from __future__ import annotations

import json
import math
import pathlib

import pytest

from claude_text2traj.backends import BackendInterface
from claude_text2traj.backends.recorded import RecordedBackend, cassette_key
from claude_text2traj.core import text_to_sources
from claude_text2traj.errors import MonotonicityError, NonFiniteValueError, SchemaValidationError
from claude_text2traj.schema import sources_validation_schema, tool_def_version
from claude_text2traj.validate import validate_sources

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_GOOD_SOURCE = {
    "label": "car",
    "keyframes": [
        {"t": 0.0, "az": -1.4, "el": 0.0, "dist": 0.4, "gain": 0.7},
        {"t": 2.0, "az": 1.4, "el": 0.0, "dist": 0.4, "gain": 0.7},
    ],
}

_GOOD_SOURCE_2 = {
    "label": "bird",
    "keyframes": [
        {"t": 0.0, "az": 0.524, "el": 1.047, "dist": 0.4, "gain": 0.5},
    ],
}

_GOOD_PAYLOAD = {"sources": [_GOOD_SOURCE, _GOOD_SOURCE_2]}


# ---------------------------------------------------------------------------
# Schema acceptance
# ---------------------------------------------------------------------------

def test_sources_validation_schema_accepts_two_sources():
    """sources_validation_schema accepts a well-formed 2-source payload."""
    result = validate_sources(_GOOD_PAYLOAD)
    assert result is _GOOD_PAYLOAD


def test_sources_validation_schema_rejects_extra_field_on_source():
    """Extra fields on a source object must be rejected."""
    bad = {
        "sources": [
            {**_GOOD_SOURCE, "extra_field": "oops"},
        ]
    }
    with pytest.raises(SchemaValidationError):
        validate_sources(bad)


def test_sources_validation_schema_rejects_extra_field_on_keyframe():
    """Extra fields on a keyframe inside a source must be rejected."""
    bad_kf = {**_GOOD_SOURCE["keyframes"][0], "surprise": 99}
    bad = {
        "sources": [
            {"label": "x", "keyframes": [bad_kf]},
        ]
    }
    with pytest.raises(SchemaValidationError):
        validate_sources(bad)


# ---------------------------------------------------------------------------
# Keyframe-level validation inside sources
# ---------------------------------------------------------------------------

def test_sources_validation_rejects_monotonicity_violation():
    bad_src = {
        "label": "drone",
        "keyframes": [
            {"t": 3.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.5},
            {"t": 1.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.5},  # t goes backwards
        ],
    }
    with pytest.raises(MonotonicityError):
        validate_sources({"sources": [bad_src]})


def test_sources_validation_rejects_nan():
    bad_src = {
        "label": "echo",
        "keyframes": [
            {"t": 0.0, "az": float("nan"), "el": 0.0, "dist": 0.5, "gain": 0.5},
        ],
    }
    with pytest.raises((NonFiniteValueError, SchemaValidationError)):
        validate_sources({"sources": [bad_src]})


def test_sources_validation_rejects_out_of_range_az():
    """az > pi must fail schema."""
    bad_src = {
        "label": "x",
        "keyframes": [
            {"t": 0.0, "az": 4.0, "el": 0.0, "dist": 0.5, "gain": 0.5},  # > pi
        ],
    }
    with pytest.raises(SchemaValidationError):
        validate_sources({"sources": [bad_src]})


# ---------------------------------------------------------------------------
# text_to_sources API surface
# ---------------------------------------------------------------------------

def test_text_to_sources_raises_on_empty():
    with pytest.raises(ValueError):
        text_to_sources("")


def test_text_to_sources_raises_on_whitespace():
    with pytest.raises(ValueError):
        text_to_sources("   ")


def test_text_to_sources_calls_backend_generate_sources():
    """text_to_sources must delegate to backend.generate_sources and return its result."""
    calls: list[str] = []

    class StubBackend(BackendInterface):
        @property
        def name(self) -> str:
            return "stub"

        def generate(self, text: str) -> list[dict]:
            raise AssertionError("generate() must not be called")

        def generate_sources(self, text: str) -> list[dict]:
            calls.append(text)
            return [_GOOD_SOURCE]

    result = text_to_sources("something", backend=StubBackend())
    assert calls == ["something"]
    assert result == [_GOOD_SOURCE]


# ---------------------------------------------------------------------------
# RecordedBackend.generate_sources (cassette fixture)
# ---------------------------------------------------------------------------

def test_recorded_backend_generate_sources_roundtrip(tmp_path: pathlib.Path):
    """RecordedBackend.generate_sources replays a {sources:[...]} cassette correctly."""
    text = "a car passes while a bird sings"
    key = cassette_key(text)
    cassette_data = {"sources": [_GOOD_SOURCE, _GOOD_SOURCE_2]}
    (tmp_path / f"{key}.json").write_text(json.dumps(cassette_data))

    backend = RecordedBackend(tmp_path)
    result = backend.generate_sources(text)
    assert len(result) == 2
    assert result[0]["label"] == "car"
    assert result[1]["label"] == "bird"


def test_recorded_backend_generate_sources_legacy_list(tmp_path: pathlib.Path):
    """RecordedBackend.generate_sources also accepts a top-level list of source dicts."""
    text = "legacy format test"
    key = cassette_key(text)
    (tmp_path / f"{key}.json").write_text(json.dumps([_GOOD_SOURCE]))

    backend = RecordedBackend(tmp_path)
    result = backend.generate_sources(text)
    assert result == [_GOOD_SOURCE]


# ---------------------------------------------------------------------------
# tool_def_version stability
# ---------------------------------------------------------------------------

def test_tool_def_version_is_stable_and_12_chars():
    v1 = tool_def_version()
    v2 = tool_def_version()
    assert v1 == v2
    assert len(v1) == 12

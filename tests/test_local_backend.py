"""Offline tests for LocalBackend (Phase 5c §0).

All tests run without torch/transformers by using FakeModel stubs.
Replaces the old Phase-2 placeholder test (NotImplementedError checks).
"""
from __future__ import annotations

import builtins
import importlib
import json
import sys
import types

import pytest

from claude_text2traj.backends import BackendInterface
from claude_text2traj.backends.local import LocalBackend


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

class _FakeTensor:
    def __init__(self, data, shape=None):
        self._data = data
        self.shape = shape or (1, len(data) if isinstance(data, list) else 1)

    def to(self, device):
        return self

    def __getitem__(self, idx):
        return self


class _FakeTokenizer:
    pad_token = "<pad>"
    eos_token = "<eos>"
    eos_token_id = 0
    _output: str = ""

    def __call__(self, text, return_tensors=None, truncation=False, max_length=512):
        ids = list(range(min(len(text.split()), max_length)))
        return {
            "input_ids": _FakeTensor(ids, shape=(1, len(ids))),
            "attention_mask": _FakeTensor([1] * len(ids), shape=(1, len(ids))),
        }

    def decode(self, tokens, skip_special_tokens=False):
        return self._output

    def set_output(self, text: str) -> None:
        self._output = text


def _no_grad_ctx():
    class _Ctx:
        def __enter__(self): return self
        def __exit__(self, *_): pass
    return _Ctx()


def _make_backend(outputs: list[str]):
    """Return LocalBackend wired to fake model without loading torch."""
    backend = LocalBackend.__new__(LocalBackend)
    backend._adapter_path = ""
    backend._base_model_id = "fake"
    backend._max_new_tokens = 64
    backend._device_map = "cpu"
    backend._torch = types.SimpleNamespace(no_grad=_no_grad_ctx)

    tok = _FakeTokenizer()
    tok.set_output(outputs[0])
    backend._tokenizer = tok

    call_count = [0]

    def _gen(prompt):
        out = outputs[min(call_count[0], len(outputs) - 1)]
        call_count[0] += 1
        return out

    backend._generate_text = _gen
    backend._call_count = call_count
    backend._model = object()  # non-None sentinel
    return backend


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------

SOURCES_PAYLOAD = {
    "sources": [
        {
            "label": "bell",
            "keyframes": [
                {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8},
                {"t": 2.0, "az": 0.5, "el": 0.1, "dist": 0.4, "gain": 0.9},
            ],
        }
    ]
}

KF_PAYLOAD = [
    {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8},
    {"t": 2.0, "az": 0.5, "el": 0.1, "dist": 0.4, "gain": 0.9},
]


def test_implements_backend_interface():
    assert isinstance(LocalBackend(), BackendInterface)


def test_generate_sources_returns_list():
    b = _make_backend([json.dumps(SOURCES_PAYLOAD)])
    result = b.generate_sources("a bell rings")
    assert isinstance(result, list)
    assert result[0]["label"] == "bell"
    assert len(result[0]["keyframes"]) == 2


def test_generate_returns_keyframes():
    b = _make_backend([json.dumps(SOURCES_PAYLOAD)])
    result = b.generate("a bell rings")
    assert isinstance(result, list)
    assert result[0]["t"] == 0.0


def test_bare_keyframe_list_wrapped_as_source():
    b = _make_backend([json.dumps(KF_PAYLOAD)])
    result = b.generate_sources("static ping")
    assert result[0]["label"] == "source_0"
    assert len(result[0]["keyframes"]) == 2


def test_json_embedded_in_prose():
    prose = f"Here is the result: {json.dumps(SOURCES_PAYLOAD)} done."
    b = _make_backend([prose])
    result = b.generate_sources("bell")
    assert result[0]["label"] == "bell"


# ---------------------------------------------------------------------------
# Retry tests
# ---------------------------------------------------------------------------

BAD_PAYLOAD = {"sources": [{"label": "x", "keyframes": [
    {"t": 0.0, "az": 999.0, "el": 0.0, "dist": 0.5, "gain": 0.5},
]}]}

GOOD_PAYLOAD = {"sources": [{"label": "x", "keyframes": [
    {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8},
]}]}


def test_retry_on_invalid_first_output():
    b = _make_backend([json.dumps(BAD_PAYLOAD), json.dumps(GOOD_PAYLOAD)])
    result = b.generate_sources("test")
    assert result[0]["keyframes"][0]["az"] == 0.0
    assert b._call_count[0] == 2


BAD_KF_PAYLOAD = [
    {"t": 0.0, "az": 999.0, "el": 0.0, "dist": 0.5, "gain": 0.5},
]

GOOD_KF_PAYLOAD = [
    {"t": 0.0, "az": 1.0, "el": 0.0, "dist": 0.5, "gain": 0.8},
    {"t": 2.0, "az": 1.5, "el": 0.0, "dist": 0.4, "gain": 0.9},
]


def test_retry_bare_keyframe_list_uses_validated_kfs():
    """R-LB-2 regression: retry bare-list wrap must use validated retry kfs, not original bad payload."""
    b = _make_backend([json.dumps(BAD_KF_PAYLOAD), json.dumps(GOOD_KF_PAYLOAD)])
    result = b.generate_sources("test")
    assert result[0]["label"] == "source_0"
    assert result[0]["keyframes"][0]["az"] == 1.0  # retry payload, NOT az=999
    assert b._call_count[0] == 2


def test_retry_twice_raises_validation_error():
    from claude_text2traj.errors import SchemaValidationError, MonotonicityError, NonFiniteValueError
    b = _make_backend([json.dumps(BAD_PAYLOAD), json.dumps(BAD_PAYLOAD)])
    with pytest.raises((SchemaValidationError, MonotonicityError, NonFiniteValueError)):
        b.generate_sources("test")
    assert b._call_count[0] == 2


def test_no_json_raises_backend_error():
    from claude_text2traj.errors import BackendError
    b = _make_backend(["I cannot generate that."])
    with pytest.raises(BackendError, match="no JSON"):
        b.generate_sources("test")


def test_no_json_on_retry_raises_backend_error():
    from claude_text2traj.errors import BackendError
    b = _make_backend([json.dumps(BAD_PAYLOAD), "sorry no JSON"])
    with pytest.raises(BackendError, match="retry"):
        b.generate_sources("test")


# ---------------------------------------------------------------------------
# _extract_json unit tests
# ---------------------------------------------------------------------------

def test_extract_json_object():
    from claude_text2traj.backends.local import _extract_json
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_array():
    from claude_text2traj.backends.local import _extract_json
    assert _extract_json('[1, 2]') == [1, 2]


def test_extract_json_no_json_raises():
    from claude_text2traj.backends.local import _extract_json
    with pytest.raises(ValueError):
        _extract_json("no json here")


def test_extract_json_with_surrounding_text():
    from claude_text2traj.backends.local import _extract_json
    result = _extract_json('prefix {"x": 42} suffix')
    assert result == {"x": 42}


# ---------------------------------------------------------------------------
# name property
# ---------------------------------------------------------------------------

def test_name_with_adapter():
    b = LocalBackend(adapter_path="/tmp/adapters/run1")
    assert "run1" in b.name
    assert b.name.startswith("local:")


def test_name_without_adapter():
    b = LocalBackend()
    assert b.name == "local:Qwen/Qwen2.5-1.5B-Instruct@base"


# ---------------------------------------------------------------------------
# Import-guard (no torch)
# ---------------------------------------------------------------------------

def test_sampling_params_stored():
    b = LocalBackend(do_sample=True, temperature=0.3, top_p=0.9)
    assert b._do_sample is True
    assert b._temperature == 0.3
    assert b._top_p == 0.9


def test_local_backend_importable_without_torch():
    saved = {k: v for k, v in sys.modules.items() if k.startswith("torch")}
    for k in list(sys.modules):
        if k.startswith("torch"):
            del sys.modules[k]
    if "claude_text2traj.backends.local" in sys.modules:
        del sys.modules["claude_text2traj.backends.local"]

    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError(f"Mocked: {name}")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = mock_import
    try:
        importlib.import_module("claude_text2traj.backends.local")
    finally:
        builtins.__import__ = real_import
        for k in list(sys.modules):
            if k.startswith("torch"):
                del sys.modules[k]
        sys.modules.update(saved)

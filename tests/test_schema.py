"""Tests for schema.py — both lenient (tool input) and strict (validation) views."""
from __future__ import annotations

import jsonschema

from claude_text2traj.schema import (
    TOOL_NAME,
    tool_def_version,
    tool_input_schema,
    validation_schema,
)


def _kf(t=0.0, az=0.0, el=0.0, dist=0.5, gain=0.8):
    return {"t": t, "az": az, "el": el, "dist": dist, "gain": gain}


def test_tool_name_constant():
    assert TOOL_NAME == "emit_keyframes"


def test_lenient_and_strict_agree_on_properties_and_required():
    lenient_kf = tool_input_schema()["properties"]["keyframes"]["items"]
    strict_kf = validation_schema()["items"]
    assert lenient_kf["properties"] == strict_kf["properties"]
    assert lenient_kf["required"] == strict_kf["required"]


def test_lenient_does_not_set_additional_properties_false():
    lenient_kf = tool_input_schema()["properties"]["keyframes"]["items"]
    assert "additionalProperties" not in lenient_kf or lenient_kf["additionalProperties"] is True


def test_strict_rejects_additional_properties():
    payload = [_kf() | {"comment": "hello"}]
    with __import__("pytest").raises(jsonschema.ValidationError):
        jsonschema.validate(payload, validation_schema())


def test_lenient_accepts_additional_properties():
    payload = {"keyframes": [_kf() | {"comment": "hello"}]}
    jsonschema.validate(payload, tool_input_schema())


def test_strict_accepts_canonical_payload():
    payload = [_kf()]
    jsonschema.validate(payload, validation_schema())


def test_tool_def_version_is_stable_within_run():
    assert tool_def_version() == tool_def_version()
    assert len(tool_def_version()) == 12


# Phase 1.1 — optional lpf_hz field

def test_lpf_hz_is_optional_in_required():
    strict = validation_schema()["items"]
    assert "lpf_hz" not in strict["required"]
    assert "lpf_hz" in strict["properties"]


def test_strict_accepts_keyframe_with_lpf_hz():
    payload = [_kf() | {"lpf_hz": 4000.0}]
    jsonschema.validate(payload, validation_schema())


def test_strict_accepts_keyframe_without_lpf_hz():
    payload = [_kf()]  # baseline; lpf_hz omitted
    jsonschema.validate(payload, validation_schema())


def test_strict_rejects_lpf_hz_below_audible_range():
    payload = [_kf() | {"lpf_hz": 10.0}]
    with __import__("pytest").raises(jsonschema.ValidationError):
        jsonschema.validate(payload, validation_schema())


def test_strict_rejects_lpf_hz_above_nyquist_ceiling():
    payload = [_kf() | {"lpf_hz": 30000.0}]
    with __import__("pytest").raises(jsonschema.ValidationError):
        jsonschema.validate(payload, validation_schema())


# Phase 5a hardening — schema absorbs ±1e-3 over on az/el for model 4-decimal rounding.

def test_strict_accepts_az_at_pi_plus_eps():
    import math
    payload = [_kf(az=math.pi + 1e-3)]
    jsonschema.validate(payload, validation_schema())


def test_strict_rejects_az_well_beyond_eps():
    import math
    payload = [_kf(az=math.pi + 1e-2)]
    with __import__("pytest").raises(jsonschema.ValidationError):
        jsonschema.validate(payload, validation_schema())


def test_strict_accepts_el_at_half_pi_plus_eps():
    import math
    payload = [_kf(el=-(math.pi / 2.0) - 1e-3)]
    jsonschema.validate(payload, validation_schema())

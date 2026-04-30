"""Property-based invariant: every payload that passes the strict validator MUST also
pass the lenient (tool input) validator.

Closes Architect iter-3 R6 finding — without this, the two-view schema split could drift
silently. Hypothesis fuzzes finite-numeric keyframe payloads in the strict ranges and
asserts strict.is_valid(p) ⇒ lenient.is_valid(p).
"""
from __future__ import annotations

import math

import jsonschema
from hypothesis import given, settings
from hypothesis import strategies as st

from claude_text2traj.schema import tool_input_schema, validation_schema

_PI = math.pi
_HALF_PI = math.pi / 2.0

_keyframe = st.fixed_dictionaries(
    {
        "t": st.floats(min_value=0.0, max_value=600.0, allow_nan=False, allow_infinity=False),
        "az": st.floats(min_value=-_PI, max_value=_PI, allow_nan=False, allow_infinity=False),
        "el": st.floats(min_value=-_HALF_PI, max_value=_HALF_PI, allow_nan=False, allow_infinity=False),
        "dist": st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        "gain": st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    }
)
_keyframe_list = st.lists(_keyframe, min_size=1, max_size=10)


@given(payload=_keyframe_list)
@settings(max_examples=150, deadline=2000)
def test_strict_pass_implies_lenient_pass(payload):
    strict = jsonschema.Draft202012Validator(validation_schema())
    lenient_top = jsonschema.Draft202012Validator(tool_input_schema())
    if strict.is_valid(payload):
        # Wrap in the lenient top-level shape `{"keyframes": [...]}`
        assert lenient_top.is_valid({"keyframes": payload})


@given(payload=_keyframe_list, extra_key=st.text(min_size=1, max_size=8))
@settings(max_examples=50, deadline=2000)
def test_lenient_accepts_extra_keys_strict_rejects(payload, extra_key):
    """Concrete behavioral asymmetry: lenient permits unknown fields, strict does not."""
    if extra_key in {"t", "az", "el", "dist", "gain"}:
        return  # noise — skip
    polluted = [dict(kf, **{extra_key: 0}) for kf in payload]
    lenient_top = jsonschema.Draft202012Validator(tool_input_schema())
    strict = jsonschema.Draft202012Validator(validation_schema())
    assert lenient_top.is_valid({"keyframes": polluted})
    assert not strict.is_valid(polluted)

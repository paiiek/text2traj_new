"""Strict validation of keyframe payloads.

The contract: a `list[dict]` payload passes only if it survives all four checks:
  1. Strict JSON Schema (validation_schema) — types, required fields, ranges
     (with a small ±1e-3 pad on az/el to absorb model 4-decimal rounding).
  2. Numerical clamp:        az/el clamped to exact [-π, π] / [-π/2, π/2] in-place
     so downstream code (renderers, dsp) sees canonical values.
  3. Monotonic time:        all `t` values are non-decreasing.
  4. Finite numerics:       all numeric fields satisfy `math.isfinite`.

Note: Python's `json.loads` accepts NaN/Infinity by default, AND `jsonschema` numeric
validation passes `Infinity` (Infinity > 0 is True). So `math.isfinite` is the actual
finiteness gate — not the schema.
"""
from __future__ import annotations

import math
from typing import Any

import jsonschema

from claude_text2traj.errors import (
    MonotonicityError,
    NonFiniteValueError,
    SchemaValidationError,
)
from claude_text2traj.schema import (
    _KEYFRAME_OPTIONAL_NUMERIC,
    _KEYFRAME_REQUIRED,
    sources_validation_schema,
    validation_schema,
)

_NUMERIC_FIELDS = tuple(_KEYFRAME_REQUIRED)  # all required keyframe fields are numeric
_PI = math.pi
_HALF_PI = math.pi / 2.0


def _clamp_angles(kf: dict) -> None:
    """Clamp az/el to canonical [-π, π] and [-π/2, π/2] in-place.

    Schema admits ±1e-3 over to absorb model rounding; this collapses those
    over-range values so downstream code sees exact bounds.
    """
    az = kf["az"]
    if az > _PI:
        kf["az"] = _PI
    elif az < -_PI:
        kf["az"] = -_PI
    el = kf["el"]
    if el > _HALF_PI:
        kf["el"] = _HALF_PI
    elif el < -_HALF_PI:
        kf["el"] = -_HALF_PI


def validate_keyframes(payload: Any) -> list[dict]:
    """Validate the keyframe-list payload. Returns it unchanged on success.

    Raises SchemaValidationError, MonotonicityError, or NonFiniteValueError on failure.
    """
    try:
        jsonschema.validate(payload, validation_schema())
    except jsonschema.ValidationError as e:
        raise SchemaValidationError(f"schema: {e.message}") from e

    for kf in payload:
        _clamp_angles(kf)

    # 2) monotonic t (non-decreasing)
    prev_t = None
    for i, kf in enumerate(payload):
        t = kf["t"]
        if prev_t is not None and t < prev_t:
            raise MonotonicityError(
                f"keyframe[{i}].t={t} < keyframe[{i-1}].t={prev_t} (must be non-decreasing)"
            )
        prev_t = t

    # 3) finite numerics — schema does NOT reject NaN/Infinity, this is the actual gate.
    for i, kf in enumerate(payload):
        for field in _NUMERIC_FIELDS:
            v = kf[field]
            if not math.isfinite(v):
                raise NonFiniteValueError(f"keyframe[{i}].{field}={v!r} is not finite")
        for field in _KEYFRAME_OPTIONAL_NUMERIC:
            if field in kf and not math.isfinite(kf[field]):
                raise NonFiniteValueError(f"keyframe[{i}].{field}={kf[field]!r} is not finite")

    return payload


def validate_sources(payload: Any) -> dict:
    """Validate a multi-source payload {sources: [{label, keyframes: [...]}, ...]}.

    Runs strict JSON Schema, then validates each source's keyframes via the existing
    monotonicity + finite-numerics logic.

    Raises SchemaValidationError, MonotonicityError, or NonFiniteValueError on failure.
    """
    try:
        jsonschema.validate(payload, sources_validation_schema())
    except jsonschema.ValidationError as e:
        raise SchemaValidationError(f"schema: {e.message}") from e

    for src in payload["sources"]:
        for kf in src["keyframes"]:
            _clamp_angles(kf)

    for src_idx, src in enumerate(payload["sources"]):
        kfs = src["keyframes"]
        prev_t = None
        for i, kf in enumerate(kfs):
            t = kf["t"]
            if prev_t is not None and t < prev_t:
                raise MonotonicityError(
                    f"sources[{src_idx}].keyframes[{i}].t={t} < keyframes[{i-1}].t={prev_t}"
                )
            prev_t = t
        for i, kf in enumerate(kfs):
            for field in _NUMERIC_FIELDS:
                v = kf[field]
                if not math.isfinite(v):
                    raise NonFiniteValueError(
                        f"sources[{src_idx}].keyframes[{i}].{field}={v!r} is not finite"
                    )
            for field in _KEYFRAME_OPTIONAL_NUMERIC:
                if field in kf and not math.isfinite(kf[field]):
                    raise NonFiniteValueError(
                        f"sources[{src_idx}].keyframes[{i}].{field}={kf[field]!r} is not finite"
                    )

    return payload


__all__ = ["validate_keyframes", "validate_sources"]

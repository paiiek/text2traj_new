"""Strict validation of keyframe payloads.

The contract: a `list[dict]` payload passes only if it survives all three checks:
  1. Strict JSON Schema (validation_schema) — types, required fields, ranges.
  2. Monotonic time:        all `t` values are non-decreasing.
  3. Finite numerics:       all numeric fields satisfy `math.isfinite`.

Note: Python's `json.loads` accepts NaN/Infinity by default, AND `jsonschema` numeric
validation passes `Infinity` (Infinity > 0 is True). So `math.isfinite` is the actual
finiteness gate — not the schema. Order of checks matters: schema → monotonic → finite.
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


def validate_keyframes(payload: Any) -> list[dict]:
    """Validate the keyframe-list payload. Returns it unchanged on success.

    Raises SchemaValidationError, MonotonicityError, or NonFiniteValueError on failure.
    """
    try:
        jsonschema.validate(payload, validation_schema())
    except jsonschema.ValidationError as e:
        raise SchemaValidationError(f"schema: {e.message}") from e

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

"""JSON Schema definitions for the keyframe array.

Two intentional views (deliberately NOT a single source of truth):
- `tool_input_schema()`  — lenient view for the Anthropic tool input schema. NO
  `additionalProperties: false`, since the model occasionally emits auxiliary fields
  (`comment`, `reasoning`) and rejecting them inflates retry rate.
- `validation_schema()`  — strict view used by `validate.py` as the actual contract.
  `additionalProperties: false`. This is the gate.

Property-based test `tests/test_schema_invariant.py` enforces `strict ⇒ lenient`.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

TOOL_NAME = "emit_keyframes"
MULTI_TOOL_NAME = "emit_sources"

_PI = math.pi
_HALF_PI = math.pi / 2.0
# Numerical-precision pad for az/el bounds. Models commonly emit 4-decimal values
# like ``-3.1416`` which is ~1e-4 outside the exact ±π. Without padding this
# triggers a SchemaValidationError that retry can't recover from. ε must stay
# small enough that hard out-of-range values (e.g. ±2π) are still rejected.
_PI_EPS = 1e-3

_KEYFRAME_PROPERTIES: dict[str, dict[str, Any]] = {
    "t": {"type": "number", "minimum": 0.0, "description": "Time in seconds, must be non-decreasing across keyframes."},
    "az": {"type": "number", "minimum": -(_PI + _PI_EPS), "maximum": _PI + _PI_EPS, "description": "Azimuth in radians; right=+, range (-pi, pi]."},
    "el": {"type": "number", "minimum": -(_HALF_PI + _PI_EPS), "maximum": _HALF_PI + _PI_EPS, "description": "Elevation in radians; up=+, range [-pi/2, pi/2]."},
    "dist": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Normalized distance; 0=very close, 1=very far."},
    "gain": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Linear gain; 0=silent, 1=unity."},
    # Optional (v1, Phase 1.1): per-keyframe lowpass cutoff. When omitted the renderer derives
    # it from `dist` via dsp.distance_to_lpf. Bounds chosen for audible-range LPF only.
    "lpf_hz": {"type": "number", "minimum": 20.0, "maximum": 24000.0, "description": "Optional LPF cutoff in Hz; if omitted, derived from dist."},
}
_KEYFRAME_REQUIRED = ["t", "az", "el", "dist", "gain"]
# Optional numeric fields the renderer/validator must still check for finiteness when present.
_KEYFRAME_OPTIONAL_NUMERIC = ("lpf_hz",)


def _keyframe_object(strict: bool) -> dict[str, Any]:
    obj: dict[str, Any] = {
        "type": "object",
        "properties": dict(_KEYFRAME_PROPERTIES),
        "required": list(_KEYFRAME_REQUIRED),
    }
    if strict:
        obj["additionalProperties"] = False
    return obj


def tool_input_schema() -> dict[str, Any]:
    """Lenient schema sent to Anthropic as the tool input_schema.

    Top-level: object with `keyframes` array of keyframe objects.
    Keyframe objects do NOT enforce additionalProperties.
    """
    return {
        "type": "object",
        "properties": {
            "keyframes": {
                "type": "array",
                "minItems": 1,
                "items": _keyframe_object(strict=False),
            }
        },
        "required": ["keyframes"],
    }


def validation_schema() -> dict[str, Any]:
    """Strict schema used by validate.py as the actual contract.

    Same structure as tool_input_schema but with `additionalProperties: false` on each
    keyframe object. This is the gate the `list[dict]` payload must pass.
    """
    return {
        "type": "array",
        "minItems": 1,
        "items": _keyframe_object(strict=True),
    }


_SOURCE_PROPERTIES: dict[str, Any] = {
    "label": {"type": "string", "description": "Human-readable source label, e.g. 'car' or 'bird'."},
    "keyframes": {
        "type": "array",
        "minItems": 1,
        "items": _keyframe_object(strict=False),
    },
}


def sources_tool_input_schema() -> dict[str, Any]:
    """Lenient schema for the emit_sources tool input.

    Top-level: {sources: [{label, keyframes: [...]}, ...]}.
    No additionalProperties:false so the model can emit auxiliary fields.
    """
    return {
        "type": "object",
        "properties": {
            "sources": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": _SOURCE_PROPERTIES,
                    "required": ["label", "keyframes"],
                },
            }
        },
        "required": ["sources"],
    }


def sources_validation_schema() -> dict[str, Any]:
    """Strict schema used by validate_sources. additionalProperties:false on source AND keyframe."""
    return {
        "type": "object",
        "properties": {
            "sources": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "label": _SOURCE_PROPERTIES["label"],
                        "keyframes": {
                            "type": "array",
                            "minItems": 1,
                            "items": _keyframe_object(strict=True),
                        },
                    },
                    "required": ["label", "keyframes"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["sources"],
        "additionalProperties": False,
    }


def tool_def_version() -> str:
    """Stable hex prefix derived from the tool definition surface.

    Used in cache + cassette keys so prompt-surface (schema) edits invalidate stale entries.
    """
    surface = {
        "tool_name": TOOL_NAME,
        "tool_input_schema": tool_input_schema(),
        "multi_tool_name": MULTI_TOOL_NAME,
        "sources_tool_input_schema": sources_tool_input_schema(),
    }
    encoded = json.dumps(surface, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:12]


__all__ = [
    "TOOL_NAME",
    "MULTI_TOOL_NAME",
    "tool_input_schema",
    "validation_schema",
    "sources_tool_input_schema",
    "sources_validation_schema",
    "tool_def_version",
    "_KEYFRAME_REQUIRED",
    "_KEYFRAME_OPTIONAL_NUMERIC",
    "_SOURCE_PROPERTIES",
]

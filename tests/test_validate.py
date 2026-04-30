"""Tests for validate.py — schema, monotonic, finite gates."""
from __future__ import annotations

import math

import pytest

from claude_text2traj.errors import (
    MonotonicityError,
    NonFiniteValueError,
    SchemaValidationError,
)
from claude_text2traj.validate import validate_keyframes


def _kf(t=0.0, az=0.0, el=0.0, dist=0.5, gain=0.8):
    return {"t": t, "az": az, "el": el, "dist": dist, "gain": gain}


def test_valid_single_keyframe_returned_unchanged():
    payload = [_kf()]
    assert validate_keyframes(payload) is payload


def test_valid_multi_keyframe():
    payload = [_kf(t=0.0), _kf(t=0.5), _kf(t=1.0)]
    assert validate_keyframes(payload) == payload


def test_empty_list_fails_schema():
    with pytest.raises(SchemaValidationError):
        validate_keyframes([])


def test_missing_field_fails_schema():
    bad = [{"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5}]  # no gain
    with pytest.raises(SchemaValidationError):
        validate_keyframes(bad)


def test_az_out_of_range_fails_schema():
    with pytest.raises(SchemaValidationError):
        validate_keyframes([_kf(az=4.0)])


def test_dist_out_of_range_fails_schema():
    with pytest.raises(SchemaValidationError):
        validate_keyframes([_kf(dist=1.5)])


def test_negative_t_fails_schema():
    with pytest.raises(SchemaValidationError):
        validate_keyframes([_kf(t=-0.1)])


def test_additional_property_fails_schema():
    with pytest.raises(SchemaValidationError):
        validate_keyframes([_kf() | {"foo": 1}])


def test_non_monotonic_t_fails():
    with pytest.raises(MonotonicityError):
        validate_keyframes([_kf(t=1.0), _kf(t=0.5)])


def test_equal_t_is_allowed():
    # non-decreasing, not strictly increasing
    validate_keyframes([_kf(t=0.5), _kf(t=0.5)])


def test_nan_fails_finite_check():
    with pytest.raises(NonFiniteValueError):
        validate_keyframes([_kf(gain=math.nan)])


def test_inf_fails_finite_check_on_unbounded_field():
    # `t` has minimum=0 but no maximum, so Infinity passes the schema bounds (`inf > 0` is True).
    # Demonstrates the explicit need for math.isfinite — jsonschema does NOT reject Infinity here.
    with pytest.raises(NonFiniteValueError):
        validate_keyframes([_kf(t=math.inf)])


# Phase 1.1 — optional lpf_hz field

def test_lpf_hz_present_and_valid_passes():
    validate_keyframes([_kf() | {"lpf_hz": 4000.0}])


def test_lpf_hz_omitted_passes():
    # baseline: keyframe without lpf_hz must continue to validate (backward-compat with v0)
    validate_keyframes([_kf()])


def test_lpf_hz_nan_fails_finite_check():
    with pytest.raises(NonFiniteValueError):
        validate_keyframes([_kf() | {"lpf_hz": math.nan}])


def test_lpf_hz_out_of_range_fails_schema():
    with pytest.raises(SchemaValidationError):
        validate_keyframes([_kf() | {"lpf_hz": 5.0}])


# Phase 5a hardening — model 4-decimal rounding (e.g. -3.1416, 1.5708) overshoots
# the exact ±π / ±π/2 bounds. Schema admits a ±1e-3 pad; validate then clamps in-place.

def test_az_just_over_pi_within_eps_is_accepted_and_clamped():
    payload = [_kf(az=-3.1416)]  # |az| - π ≈ 7.3e-5
    out = validate_keyframes(payload)
    assert out[0]["az"] == -math.pi


def test_az_at_eps_boundary_is_accepted_and_clamped():
    payload = [_kf(az=math.pi + 1e-3)]
    out = validate_keyframes(payload)
    assert out[0]["az"] == math.pi


def test_az_well_beyond_eps_still_rejected():
    with pytest.raises(SchemaValidationError):
        validate_keyframes([_kf(az=math.pi + 1e-2)])


def test_el_just_over_half_pi_within_eps_is_accepted_and_clamped():
    payload = [_kf(el=1.5708)]  # |el| - π/2 ≈ 3.5e-5
    out = validate_keyframes(payload)
    assert out[0]["el"] == math.pi / 2.0


def test_el_well_beyond_eps_still_rejected():
    with pytest.raises(SchemaValidationError):
        validate_keyframes([_kf(el=-(math.pi / 2.0) - 1e-2)])


def test_in_range_az_el_unchanged_by_clamp():
    payload = [_kf(az=0.5, el=-0.3)]
    out = validate_keyframes(payload)
    assert out[0]["az"] == 0.5
    assert out[0]["el"] == -0.3


# validate_sources also clamps every keyframe across every source.

def test_validate_sources_clamps_overshoot_in_each_source():
    from claude_text2traj.validate import validate_sources

    payload = {
        "sources": [
            {
                "label": "car",
                "keyframes": [
                    {"t": 0.0, "az": -3.1416, "el": 0.0, "dist": 0.4, "gain": 0.7},
                    {"t": 1.0, "az": 1.4, "el": 1.5708, "dist": 0.4, "gain": 0.7},
                ],
            },
            {
                "label": "bird",
                "keyframes": [
                    {"t": 0.0, "az": math.pi + 1e-3, "el": 0.0, "dist": 0.5, "gain": 0.5},
                ],
            },
        ]
    }
    out = validate_sources(payload)
    assert out["sources"][0]["keyframes"][0]["az"] == -math.pi
    assert out["sources"][0]["keyframes"][1]["el"] == math.pi / 2.0
    assert out["sources"][1]["keyframes"][0]["az"] == math.pi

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

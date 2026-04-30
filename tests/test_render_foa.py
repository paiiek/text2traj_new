"""Tests for FOA encoder — AmbiX ACN/SN3D first-order, channel order [W, Y, Z, X]."""
from __future__ import annotations

import math

import numpy as np

from claude_text2traj.render import encode_foa

SQRT2_INV = 1.0 / math.sqrt(2.0)


def _const_traj(az: float, el: float, gain: float = 1.0, dur: float = 1.0):
    return {
        "t": np.array([0.0, dur]),
        "az": np.array([az, az]),
        "el": np.array([el, el]),
        "dist": np.array([0.5, 0.5]),
        "gain": np.array([gain, gain]),
        "lpf_hz": np.array([3000.0, 3000.0]),
    }


def test_encode_foa_front_az0_el0():
    sr = 48000
    mono = np.ones(sr, dtype=np.float64)  # 1 s of DC=1
    out = encode_foa(_const_traj(0.0, 0.0), mono, sample_rate=sr)
    assert out.shape == (sr, 4)
    # W = mono / sqrt(2); Y, Z = 0; X = mono * 1 * 1 = mono
    np.testing.assert_allclose(out[:, 0], mono * SQRT2_INV, atol=1e-6)
    np.testing.assert_allclose(out[:, 1], 0.0, atol=1e-6)
    np.testing.assert_allclose(out[:, 2], 0.0, atol=1e-6)
    np.testing.assert_allclose(out[:, 3], mono, atol=1e-6)


def test_encode_foa_pipeline_left_yields_positive_y():
    # Project: az = -π/2 = LEFT.  After theta = -az = +π/2, sin(theta) = +1 → Y > 0.
    sr = 48000
    mono = np.ones(sr // 2, dtype=np.float64)
    out = encode_foa(_const_traj(-math.pi / 2, 0.0), mono, sample_rate=sr)
    np.testing.assert_allclose(out[:, 1], mono, atol=1e-6)   # Y ≈ +mono
    np.testing.assert_allclose(out[:, 3], 0.0, atol=1e-6)   # X ≈ 0


def test_encode_foa_pipeline_right_yields_negative_y():
    # Project: az = +π/2 = RIGHT.  After theta = -π/2, sin(theta) = -1 → Y < 0.
    sr = 48000
    mono = np.ones(sr // 2, dtype=np.float64)
    out = encode_foa(_const_traj(math.pi / 2, 0.0), mono, sample_rate=sr)
    np.testing.assert_allclose(out[:, 1], -mono, atol=1e-6)
    np.testing.assert_allclose(out[:, 3], 0.0, atol=1e-6)


def test_encode_foa_overhead_yields_z():
    sr = 48000
    mono = np.ones(sr // 4, dtype=np.float64)
    out = encode_foa(_const_traj(0.0, math.pi / 2), mono, sample_rate=sr)
    np.testing.assert_allclose(out[:, 2], mono, atol=1e-6)   # Z ≈ +mono
    np.testing.assert_allclose(out[:, 1], 0.0, atol=1e-6)
    np.testing.assert_allclose(out[:, 3], 0.0, atol=1e-6)


def test_encode_foa_w_invariant_under_rotation():
    sr = 48000
    mono = np.ones(sr // 4, dtype=np.float64)
    for az in [-math.pi, -math.pi / 3, 0.0, math.pi / 5, math.pi - 0.01]:
        for el in [-math.pi / 4, 0.0, math.pi / 3]:
            out = encode_foa(_const_traj(az, el), mono, sample_rate=sr)
            np.testing.assert_allclose(out[:, 0], mono * SQRT2_INV, atol=1e-6)


def test_encode_foa_gain_scales_output():
    sr = 48000
    mono = np.ones(sr // 4, dtype=np.float64)
    out_full = encode_foa(_const_traj(0.0, 0.0, gain=1.0), mono, sample_rate=sr)
    out_half = encode_foa(_const_traj(0.0, 0.0, gain=0.5), mono, sample_rate=sr)
    np.testing.assert_allclose(out_half, out_full * 0.5, atol=1e-6)


def test_encode_foa_shape_dtype():
    sr = 48000
    mono = np.zeros(sr, dtype=np.float64)
    out = encode_foa(_const_traj(0.0, 0.0), mono, sample_rate=sr)
    assert out.shape == (sr, 4)
    assert out.dtype == np.float32


def test_encode_foa_deterministic():
    sr = 48000
    rng = np.random.default_rng(42)
    mono = rng.standard_normal(sr).astype(np.float64)
    out1 = encode_foa(_const_traj(0.5, -0.3), mono, sample_rate=sr)
    out2 = encode_foa(_const_traj(0.5, -0.3), mono, sample_rate=sr)
    assert np.array_equal(out1, out2)


def test_encode_foa_zero_input_zero_output():
    sr = 48000
    mono = np.zeros(sr // 4, dtype=np.float64)
    out = encode_foa(_const_traj(0.7, 0.2), mono, sample_rate=sr)
    np.testing.assert_allclose(out, 0.0, atol=1e-12)


def test_encode_foa_empty_mono_returns_empty():
    out = encode_foa(_const_traj(0.0, 0.0), np.array([]), sample_rate=48000)
    assert out.shape == (0, 4)

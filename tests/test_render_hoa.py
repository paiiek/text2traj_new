"""Tests for HOA encoder — AmbiX ACN/SN3D, arbitrary order.

Key acceptance: order=1 channel output matches encode_foa within 1e-6
(roadmap Phase 3c).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from claude_text2traj.render import encode_foa, encode_hoa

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


# -- Order = 1 reduces to FOA exactly --------------------------------------------------


@pytest.mark.parametrize(
    "az, el",
    [
        (0.0, 0.0),
        (math.pi / 2, 0.0),
        (-math.pi / 2, 0.0),
        (math.pi / 4, math.pi / 6),
        (-2.0, -0.4),
        (math.pi - 0.01, math.pi / 3),
    ],
)
def test_hoa_order1_matches_foa(az, el):
    sr = 48000
    rng = np.random.default_rng(11)
    mono = rng.standard_normal(sr // 4).astype(np.float64)
    traj = _const_traj(az, el)
    foa = encode_foa(traj, mono, sample_rate=sr)
    hoa1 = encode_hoa(traj, mono, order=1, sample_rate=sr)
    assert hoa1.shape == foa.shape == (mono.size, 4)
    # Byte-identity lock: encode_foa and encode_hoa(order=1) must match exactly
    # in float32. If a future refactor in either file rearranges operand order
    # at a level that breaks ULP-equality, this assertion should be loosened to
    # `np.testing.assert_allclose(hoa1, foa, atol=1e-6)` *with* a roadmap entry
    # documenting why the byte-equality property was retired.
    assert np.array_equal(hoa1, foa)


def test_hoa_order1_matches_foa_with_moving_traj():
    sr = 48000
    M = sr // 2
    rng = np.random.default_rng(7)
    mono = rng.standard_normal(M).astype(np.float64)
    traj = {
        "t": np.array([0.0, 0.5]),
        "az": np.array([-1.0, 1.0]),
        "el": np.array([0.0, 0.3]),
        "dist": np.array([0.4, 0.7]),
        "gain": np.array([0.6, 0.9]),
        "lpf_hz": np.array([2000.0, 6000.0]),
    }
    foa = encode_foa(traj, mono, sample_rate=sr)
    hoa1 = encode_hoa(traj, mono, order=1, sample_rate=sr)
    np.testing.assert_allclose(hoa1, foa, atol=1e-6)


def test_hoa_at_north_pole_only_zonal_nonzero():
    """At el=+π/2, all sectoral/tesseral channels (m≠0) are zero by symmetry.
    Only zonal channels (m=0): ACN0 (n=0), ACN2 (n=1), ACN6 (n=2), ACN12 (n=3) survive.
    """
    sr = 48000
    mono = np.ones(sr // 8, dtype=np.float64)
    out = encode_hoa(_const_traj(0.5, math.pi / 2), mono, order=3, sample_rate=sr)
    zonal_acns = {0, 2, 6, 12}
    for n in range(4):
        for m in range(-n, n + 1):
            acn = n * (n + 1) + m
            if acn in zonal_acns:
                continue
            np.testing.assert_allclose(
                out[:, acn], 0.0, atol=1e-6,
                err_msg=f"non-zonal ACN{acn} (n={n}, m={m}) should vanish at north pole",
            )


def test_hoa_at_south_pole_only_zonal_nonzero():
    sr = 48000
    mono = np.ones(sr // 8, dtype=np.float64)
    out = encode_hoa(_const_traj(0.7, -math.pi / 2), mono, order=3, sample_rate=sr)
    zonal_acns = {0, 2, 6, 12}
    for n in range(4):
        for m in range(-n, n + 1):
            acn = n * (n + 1) + m
            if acn in zonal_acns:
                continue
            np.testing.assert_allclose(
                out[:, acn], 0.0, atol=1e-6,
                err_msg=f"non-zonal ACN{acn} (n={n}, m={m}) should vanish at south pole",
            )


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("az,el", [(0.7, 0.4), (-2.1, -0.8), (0.0, 0.0), (math.pi - 0.05, 0.5)])
def test_hoa_sn3d_per_order_unit_squared_sum(n, az, el):
    """Schmidt semi-normalized real SH at any direction sum-of-squares to 1:
        Σ_m (Y_n^m(az, el))² = 1   (SN3D normalization)
    The corresponding N3D form would sum to (2n+1); we use SN3D, so the
    invariant is 1.0. With g_mono = mono*gain = 1, the channel power sum across
    a single n-band must equal 1.0. This locks the normalization choice and
    catches any factorial-arithmetic regression in `_sn3d_norm` immediately.
    """
    sr = 48000
    mono = np.ones(64, dtype=np.float64)
    out = encode_hoa(_const_traj(az, el), mono, order=n, sample_rate=sr)
    acn_lo = n * (n + 1) - n
    acn_hi = n * (n + 1) + n
    sq = float((out[0, acn_lo : acn_hi + 1] ** 2).sum())
    np.testing.assert_allclose(
        sq, 1.0, rtol=1e-5, atol=1e-5,
        err_msg=f"SN3D unit-power sum broken at order {n}, (az,el)=({az},{el}): got {sq}",
    )


# -- Shape / dtype ---------------------------------------------------------------------


@pytest.mark.parametrize("order, expected_ch", [(0, 1), (1, 4), (2, 9), (3, 16), (4, 25)])
def test_hoa_shape_dtype(order, expected_ch):
    sr = 48000
    mono = np.zeros(sr // 8, dtype=np.float64)
    out = encode_hoa(_const_traj(0.0, 0.0), mono, order=order, sample_rate=sr)
    assert out.shape == (mono.size, expected_ch)
    assert out.dtype == np.float32


def test_hoa_order0_returns_only_w():
    sr = 48000
    mono = np.ones(sr // 8, dtype=np.float64)
    out = encode_hoa(_const_traj(0.0, 0.0, gain=1.0), mono, order=0, sample_rate=sr)
    np.testing.assert_allclose(out[:, 0], mono * SQRT2_INV, atol=1e-6)


# -- Order=2 sanity (ACN6 = Y_2^0 = (3 sin²(el) − 1)/2) -------------------------------


def test_hoa_order2_overhead_acn6():
    """Source overhead (el=π/2): Y_2^0 = (3·1−1)/2 = 1, so ACN6 ≈ mono."""
    sr = 48000
    mono = np.ones(sr // 8, dtype=np.float64)
    out = encode_hoa(_const_traj(0.0, math.pi / 2), mono, order=2, sample_rate=sr)
    np.testing.assert_allclose(out[:, 6], mono, atol=1e-6)


def test_hoa_order2_horizon_acn6():
    """Source on horizon (el=0): Y_2^0 = (0−1)/2 = −1/2, so ACN6 ≈ −0.5·mono."""
    sr = 48000
    mono = np.ones(sr // 8, dtype=np.float64)
    out = encode_hoa(_const_traj(0.5, 0.0), mono, order=2, sample_rate=sr)
    np.testing.assert_allclose(out[:, 6], -0.5 * mono, atol=1e-6)


def test_hoa_order2_acn4_left_quadrant_positive():
    """ACN4 = Y_2^{-2} = sqrt(3)/2 · cos²(el) · sin(2·az_ambix). At az_pipeline=-π/4
    (LEFT), el=0: sin(2·π/4) = sin(π/2) = 1 → ACN4 = sqrt(3)/2 · mono."""
    sr = 48000
    mono = np.ones(sr // 8, dtype=np.float64)
    out = encode_hoa(_const_traj(-math.pi / 4, 0.0), mono, order=2, sample_rate=sr)
    expected = (math.sqrt(3.0) / 2.0) * mono
    np.testing.assert_allclose(out[:, 4], expected, atol=1e-6)


# -- W invariance + gain scaling ------------------------------------------------------


def test_hoa_w_invariant_under_rotation():
    sr = 48000
    mono = np.ones(sr // 8, dtype=np.float64)
    for az in [-math.pi, -math.pi / 3, 0.0, math.pi / 5, math.pi - 0.01]:
        for el in [-math.pi / 4, 0.0, math.pi / 3]:
            for order in [1, 2, 3]:
                out = encode_hoa(_const_traj(az, el), mono, order=order, sample_rate=sr)
                np.testing.assert_allclose(out[:, 0], mono * SQRT2_INV, atol=1e-6)


def test_hoa_gain_scales_output_linearly():
    sr = 48000
    mono = np.ones(sr // 8, dtype=np.float64)
    out_full = encode_hoa(_const_traj(0.4, 0.2, gain=1.0), mono, order=2, sample_rate=sr)
    out_half = encode_hoa(_const_traj(0.4, 0.2, gain=0.5), mono, order=2, sample_rate=sr)
    np.testing.assert_allclose(out_half, out_full * 0.5, atol=1e-6)


# -- Determinism / edge cases ---------------------------------------------------------


def test_hoa_deterministic():
    sr = 48000
    rng = np.random.default_rng(42)
    mono = rng.standard_normal(sr // 4).astype(np.float64)
    out1 = encode_hoa(_const_traj(0.5, -0.3), mono, order=2, sample_rate=sr)
    out2 = encode_hoa(_const_traj(0.5, -0.3), mono, order=2, sample_rate=sr)
    assert np.array_equal(out1, out2)


def test_hoa_zero_input_zero_output():
    sr = 48000
    mono = np.zeros(sr // 8, dtype=np.float64)
    out = encode_hoa(_const_traj(0.7, 0.2), mono, order=3, sample_rate=sr)
    np.testing.assert_allclose(out, 0.0, atol=1e-12)


def test_hoa_empty_mono_returns_empty_with_correct_channels():
    out = encode_hoa(_const_traj(0.0, 0.0), np.array([]), order=2, sample_rate=48000)
    assert out.shape == (0, 9)


def test_hoa_negative_order_raises():
    mono = np.zeros(100, dtype=np.float64)
    with pytest.raises(ValueError, match="non-negative"):
        encode_hoa(_const_traj(0.0, 0.0), mono, order=-1)

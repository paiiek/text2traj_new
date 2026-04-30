"""Tests for claude_text2traj.dsp — Phase 2 DSP model.

All tests are pure numpy; no API calls, no audio I/O.
"""
from __future__ import annotations

import math

import numpy as np
import numpy.testing as npt
import pytest

from claude_text2traj.dsp import (
    densify,
    distance_to_gain,
    distance_to_lpf,
    smooth_one_pole,
    unwrap_az,
    wrap_to_pi,
)
from claude_text2traj.errors import NonFiniteValueError


# ── distance_to_gain ─────────────────────────────────────────────────────────

def test_distance_to_gain_endpoints():
    # d=0 → gain = gmin + (1-gmin)*1^k = 1.0
    npt.assert_allclose(distance_to_gain(0.0), 1.0, atol=1e-12)
    # d=1 → gain = gmin + (1-gmin)*0^k = gmin
    npt.assert_allclose(distance_to_gain(1.0), 0.10, atol=1e-12)


def test_distance_to_gain_monotonic():
    d = np.linspace(0.0, 1.0, 100)
    g = distance_to_gain(d)
    diffs = np.diff(g)
    assert np.all(diffs < 0), "gain must be strictly decreasing in d"


def test_distance_to_gain_vectorized():
    d = np.linspace(0.0, 1.0, 5)
    g = distance_to_gain(d)
    assert g.shape == (5,)


# ── distance_to_lpf ──────────────────────────────────────────────────────────

def test_distance_to_lpf_endpoints():
    npt.assert_allclose(distance_to_lpf(0.0), 6000.0, atol=1e-9)
    npt.assert_allclose(distance_to_lpf(1.0), 1200.0, atol=1e-9)


def test_distance_to_lpf_linear_midpoint():
    npt.assert_allclose(distance_to_lpf(0.5), (1200.0 + 6000.0) / 2, atol=1e-9)


# ── unwrap_az ────────────────────────────────────────────────────────────────

def test_unwrap_az_continuous():
    # Values that wrap near +π: differences across the wrap should be < π
    az = np.array([3.0, 3.1, -3.1, -3.0])
    out = unwrap_az(az)
    diffs = np.abs(np.diff(out))
    assert np.all(diffs < np.pi), f"unwrapped diffs not < π: {diffs}"
    # Should be monotonically increasing (ascending sequence)
    assert np.all(np.diff(out) > 0), "unwrapped sequence should be monotonic"


# ── wrap_to_pi ───────────────────────────────────────────────────────────────

def test_wrap_to_pi_in_range_idempotent():
    rng = np.random.default_rng(42)
    # generate samples strictly in (-π, π)
    samples = rng.uniform(-np.pi + 1e-6, np.pi - 1e-6, 200)
    out = wrap_to_pi(samples)
    npt.assert_allclose(out, samples, atol=1e-12)


def test_wrap_to_pi_out_of_range():
    npt.assert_allclose(wrap_to_pi(4.0), 4.0 - 2 * np.pi, atol=1e-12)
    npt.assert_allclose(wrap_to_pi(-4.0), -4.0 + 2 * np.pi, atol=1e-12)


# ── smooth_one_pole ──────────────────────────────────────────────────────────

def test_smooth_one_pole_first_sample_equals_input():
    x = np.array([0.5, 0.3, 0.8, 0.1])
    y = smooth_one_pole(x)
    assert y[0] == x[0]


def test_smooth_one_pole_steady_state():
    # Constant input: output should converge to within 1% within 5*attack*fs samples
    attack = 0.7
    fs = 30.0
    n_converge = math.ceil(5 * attack * fs)
    x = np.ones(n_converge + 50)
    y = smooth_one_pole(x, attack=attack, fs=fs)
    # After n_converge samples, output should be within 1% of 1.0
    assert y[n_converge] >= 0.99, f"y[{n_converge}]={y[n_converge]:.4f} not within 1% of 1.0"


def test_smooth_one_pole_step_attack_slower_than_release():
    # 30 samples of 1s (attack phase) then 30 samples of 0s (release phase)
    n = 30
    x = np.concatenate([np.ones(n), np.zeros(n)])
    y = smooth_one_pole(x, attack=0.7, release=0.2, fs=30.0)

    # Time to reach >= 0.9 during attack (start from i=1; y[0]=x[0]=1 by definition)
    # Measure from a zero-init context: prepend a zero so y starts at 0, then step to 1.
    x_attack = np.concatenate([np.zeros(1), np.ones(n)])
    y_attack = smooth_one_pole(x_attack, attack=0.7, release=0.2, fs=30.0)
    attack_time = None
    for i in range(1, n + 1):
        if y_attack[i] >= 0.9:
            attack_time = i
            break
    if attack_time is None:
        attack_time = n  # didn't reach 0.9 in the window

    # Time to reach <= 0.1 during release: prepend ones so y starts at 1, then step to 0.
    x_release = np.concatenate([np.ones(1), np.zeros(n)])
    y_release = smooth_one_pole(x_release, attack=0.7, release=0.2, fs=30.0)
    release_time = None
    for i in range(1, n + 1):
        if y_release[i] <= 0.1:
            release_time = i
            break
    if release_time is None:
        release_time = n

    assert attack_time > release_time, (
        f"attack should be slower than release: attack_time={attack_time}, "
        f"release_time={release_time}"
    )


# ── densify ──────────────────────────────────────────────────────────────────

def _make_kf(t, az, el=0.0, dist=0.5, gain=0.8, lpf_hz=None):
    kf = {"t": t, "az": az, "el": el, "dist": dist, "gain": gain}
    if lpf_hz is not None:
        kf["lpf_hz"] = lpf_hz
    return kf


def test_densify_constant_one_keyframe():
    kf = _make_kf(0.0, az=0.5)
    out = densify([kf], fps=30)
    for key in ("t", "az", "el", "dist", "gain", "lpf_hz"):
        assert len(out[key]) == 1, f"expected length 1 for key={key}"
    npt.assert_allclose(out["az"][0], 0.5, atol=1e-12)
    npt.assert_allclose(out["dist"][0], 0.5, atol=1e-12)


def test_densify_linear_az_no_wrap():
    kf0 = _make_kf(0.0, az=0.0)
    kf1 = _make_kf(2.0, az=np.pi / 2)
    out = densify([kf0, kf1], fps=30)
    # 2s @ 30fps → 61 samples
    assert len(out["t"]) == 61
    # At t=1s (sample 30), az should be π/4
    idx = np.argmin(np.abs(out["t"] - 1.0))
    npt.assert_allclose(out["az"][idx], np.pi / 4, atol=0.5 * np.pi / 180)  # 0.5°


def test_densify_az_unwrap_through_pi():
    # Trajectory crossing ±π: should go the short way (~0.2 rad), not the long way (~2π-0.2)
    kf0 = _make_kf(0.0, az=np.pi - 0.1)
    kf1 = _make_kf(1.0, az=-np.pi + 0.1)
    out = densify([kf0, kf1], fps=30)
    # No sample-to-sample jump should exceed (π/2)/fps
    max_jump = np.max(np.abs(np.diff(unwrap_az(out["az"]))))
    assert max_jump < (np.pi / 2) / 30, (
        f"az jump {max_jump:.4f} rad is too large (wrap-through-π failed)"
    )


def test_densify_lpf_falls_back_to_distance_when_all_missing():
    kf0 = _make_kf(0.0, az=0.0, dist=0.2)
    kf1 = _make_kf(1.0, az=0.1, dist=0.8)
    out = densify([kf0, kf1], fps=30)
    expected = distance_to_lpf(out["dist"])
    npt.assert_allclose(out["lpf_hz"], expected, atol=1e-9)


def test_densify_lpf_uses_explicit_when_all_present():
    kf0 = _make_kf(0.0, az=0.0, lpf_hz=4000.0)
    kf1 = _make_kf(1.0, az=0.1, lpf_hz=4000.0)
    out = densify([kf0, kf1], fps=30)
    npt.assert_allclose(out["lpf_hz"], 4000.0, atol=1e-9)


def test_densify_validates_input():
    # NaN gain should raise NonFiniteValueError
    bad_kf = [{"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": float("nan")}]
    with pytest.raises(NonFiniteValueError):
        densify(bad_kf)

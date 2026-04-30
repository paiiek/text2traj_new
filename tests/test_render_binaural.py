"""Tests for the binaural renderer — KEMAR SOFA + per-block FFT-convolve + overlap-add.

Skips gracefully when the SOFA fixture is absent (license: do not redistribute).
"""
from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from claude_text2traj.dsp import densify

SOFA_PATH = pathlib.Path("/home/seung/mmhoa/text2hoa/renderer/hrtf/kemar.sofa")
_HAS_SOFA = SOFA_PATH.exists()


def test_render_binaural_raises_when_sofa_missing(tmp_path):
    from claude_text2traj.render import render_binaural
    bogus = tmp_path / "no_such.sofa"
    traj = densify([{"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8}], fps=30.0)
    mono = np.zeros(48000, dtype=np.float64)
    with pytest.raises(FileNotFoundError):
        render_binaural(traj, mono, bogus, sample_rate=48000)


@pytest.mark.skipif(not _HAS_SOFA, reason="KEMAR SOFA fixture absent")
def test_render_binaural_zero_input_zero_output():
    from claude_text2traj.render import render_binaural
    traj = densify([{"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8}], fps=30.0)
    mono = np.zeros(24000, dtype=np.float64)  # 0.5 s of silence
    out = render_binaural(traj, mono, SOFA_PATH, sample_rate=48000)
    assert out.shape == (24000, 2)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, 0.0, atol=1e-12)


@pytest.mark.skipif(not _HAS_SOFA, reason="KEMAR SOFA fixture absent")
def test_render_binaural_pan_left_to_right_swaps_energy():
    from claude_text2traj.render import render_binaural
    sr = 48000
    dur = 4.0
    M = int(dur * sr)
    rng = np.random.default_rng(7)
    mono = rng.standard_normal(M).astype(np.float64) * 0.2  # white noise

    # 4-second sweep: full project-LEFT (az=-π/2) → full project-RIGHT (az=+π/2)
    traj = densify([
        {"t": 0.0, "az": -math.pi / 2, "el": 0.0, "dist": 0.5, "gain": 1.0},
        {"t": dur, "az":  math.pi / 2, "el": 0.0, "dist": 0.5, "gain": 1.0},
    ], fps=30.0)
    out = render_binaural(traj, mono, SOFA_PATH, sample_rate=sr)
    assert out.shape == (M, 2)
    q = M // 4

    rms = lambda x: float(np.sqrt(np.mean(np.square(x))) + 1e-30)
    rms_l_first = rms(out[:q, 0])
    rms_r_first = rms(out[:q, 1])
    rms_l_last = rms(out[-q:, 0])
    rms_r_last = rms(out[-q:, 1])

    # First quarter: project-LEFT → L louder than R
    assert rms_l_first > rms_r_first, (rms_l_first, rms_r_first)
    # Last quarter: project-RIGHT → R louder than L
    assert rms_r_last > rms_l_last, (rms_r_last, rms_l_last)
    # The L/R energy ratio must actually swap sign across the sweep
    assert (rms_l_first > rms_r_first) and (rms_r_last > rms_l_last)


@pytest.mark.skipif(not _HAS_SOFA, reason="KEMAR SOFA fixture absent")
def test_render_binaural_deterministic():
    from claude_text2traj.render import render_binaural
    sr = 48000
    rng = np.random.default_rng(11)
    mono = rng.standard_normal(sr).astype(np.float64) * 0.1
    traj = densify([
        {"t": 0.0, "az": 0.3, "el": -0.1, "dist": 0.5, "gain": 0.8},
        {"t": 1.0, "az": -0.5, "el": 0.2, "dist": 0.5, "gain": 0.8},
    ], fps=30.0)
    out1 = render_binaural(traj, mono, SOFA_PATH, sample_rate=sr)
    out2 = render_binaural(traj, mono, SOFA_PATH, sample_rate=sr)
    assert np.array_equal(out1, out2)


@pytest.mark.skipif(not _HAS_SOFA, reason="KEMAR SOFA fixture absent")
def test_render_binaural_rejects_sample_rate_mismatch():
    from claude_text2traj.render import render_binaural
    traj = densify([{"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.8}], fps=30.0)
    mono = np.zeros(8000, dtype=np.float64)
    with pytest.raises(ValueError, match="HRIR resampling"):
        render_binaural(traj, mono, SOFA_PATH, sample_rate=44100)


@pytest.mark.skipif(not _HAS_SOFA, reason="KEMAR SOFA fixture absent")
def test_render_binaural_loader_returns_expected_shapes():
    from claude_text2traj.render._sofa import load_kemar_hrirs
    sofa = load_kemar_hrirs(SOFA_PATH)
    assert sofa["hrirs"].ndim == 3
    assert sofa["hrirs"].shape[1] == 2  # (M, 2_ears, N_taps)
    assert sofa["hrirs"].shape[2] > 0   # IR length > 0
    assert sofa["fs"] > 0
    assert sofa["az_rad"].shape == (sofa["hrirs"].shape[0],)
    assert sofa["el_rad"].shape == (sofa["hrirs"].shape[0],)

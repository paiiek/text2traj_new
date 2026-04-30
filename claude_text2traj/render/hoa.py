"""HOA encoder — AmbiX (ACN/SN3D) up to arbitrary order.

Pure numpy + ``scipy.special.lpmv`` (associated Legendre). Requires the
``[binaural]`` or ``[hoa]`` extras for scipy.

Channel ordering (ACN): ACN(n, m) = n*(n+1) + m, m ∈ [-n, n]. Total channels =
``(order + 1) ** 2``. For order=1 the output is ``[W, Y, Z, X]`` exactly as
``encode_foa``: this module's order=1 path matches ``encode_foa`` within 1e-6 in
float32 (Phase 3c AC) and is commonly bitwise identical for typical inputs;
``test_render_hoa.py`` locks the byte-identity invariant via ``np.array_equal``.

Convention boundary
-------------------
Project pipeline uses ``az > 0 = RIGHT``; AmbiX uses ``az > 0 = LEFT``. We negate
az exactly once at the encode boundary, mirroring ``foa.encode_foa`` (project
memory: vid2spatial pipeline._render_spatial_audio() L/R inversion 2026-02-25).

Normalization
-------------
Real SN3D spherical harmonics, no Condon-Shortley phase:

    Y_n^m(az, el) = N_n^|m| · P_n^|m|(sin el) · trig_m(az)

with N_n^|m| = sqrt((2 - δ_{m0}) · (n - |m|)! / (n + |m|)!) and
trig_m(az) = sin(|m|·az) for m<0, 1 for m=0, cos(m·az) for m>0.

The W channel (ACN0) carries an extra 1/√2 factor so that order=1 reduces to
the project's existing FOA encoder exactly. This is a documented
project-internal convention (FuMa-style W reduction on top of SN3D); higher-order
m=0 channels are pure SN3D.

scipy 1.17 note: ``scipy.special.sph_harm`` was removed and replaced by
``sph_harm_y`` with a different argument order. We sidestep that surface entirely
by computing real SH directly via ``lpmv`` + trig.
"""
from __future__ import annotations

import math

import numpy as np

_SQRT2_INV = 1.0 / math.sqrt(2.0)


def _sn3d_norm(n: int, m: int) -> float:
    """Schmidt semi-normalized factor N_n^|m| (no Condon-Shortley)."""
    abs_m = abs(m)
    if abs_m > n:
        raise ValueError(f"|m| ({abs_m}) must be ≤ n ({n})")
    if abs_m == 0:
        return 1.0
    return math.sqrt(2.0 * math.factorial(n - abs_m) / math.factorial(n + abs_m))


def _real_sh_sn3d(n: int, m: int, az: np.ndarray, el: np.ndarray) -> np.ndarray:
    """Vectorized real SN3D spherical harmonic Y_n^m(az, el).

    az: array of azimuth in AmbiX convention (LEFT=+), radians.
    el: array of elevation, radians.
    """
    from scipy.special import lpmv  # local import → keeps `[binaural]` extra optional

    abs_m = abs(m)
    # lpmv(|m|, n, sin(el)) returns the associated Legendre WITH Condon-Shortley
    # phase (-1)^|m| baked in; SN3D real-SH convention drops the phase, so divide.
    P = lpmv(abs_m, n, np.sin(el)) / ((-1.0) ** abs_m)
    N = _sn3d_norm(n, m)
    if m > 0:
        return N * P * np.cos(m * az)
    if m < 0:
        return N * P * np.sin(abs_m * az)
    return N * P


def encode_hoa(
    traj_dict: dict,
    mono: np.ndarray,
    order: int,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Encode mono signal + densified trajectory into ``(M, (order+1)**2)`` HOA.

    Parameters
    ----------
    traj_dict : dict from ``dsp.densify`` with arrays ``t, az, el, gain``.
    mono      : 1-D numpy array of audio samples at ``sample_rate``.
    order     : ambisonic order (≥ 0). Total channels = (order+1)**2.
    sample_rate : audio sample rate (Hz). Trajectory is resampled to this rate
                  via np.interp.

    Returns
    -------
    np.ndarray of shape ``(M, (order+1)**2)``, dtype float32, ACN channel order.
    """
    if not isinstance(order, int) or order < 0:
        raise ValueError(f"order must be a non-negative int, got {order!r}")

    n_channels = (order + 1) ** 2
    mono = np.asarray(mono, dtype=np.float64).reshape(-1)
    M = mono.shape[0]
    if M == 0:
        return np.zeros((0, n_channels), dtype=np.float32)

    t_traj = np.asarray(traj_dict["t"], dtype=np.float64)
    az_traj = np.asarray(traj_dict["az"], dtype=np.float64)
    el_traj = np.asarray(traj_dict["el"], dtype=np.float64)
    gain_traj = np.asarray(traj_dict["gain"], dtype=np.float64)

    if t_traj.size == 0:
        raise ValueError("trajectory is empty")

    if t_traj.size == 1 or float(t_traj[-1]) <= float(t_traj[0]):
        az = np.full(M, float(az_traj[0]))
        el = np.full(M, float(el_traj[0]))
        gain = np.full(M, float(gain_traj[0]))
    else:
        sample_t = np.linspace(float(t_traj[0]), float(t_traj[-1]), M)
        az = np.interp(sample_t, t_traj, az_traj)
        el = np.interp(sample_t, t_traj, el_traj)
        gain = np.interp(sample_t, t_traj, gain_traj)

    az_ambix = -az  # pipeline RIGHT=+ → AmbiX LEFT=+
    g_mono = mono * gain

    out = np.empty((M, n_channels), dtype=np.float64)
    for n in range(order + 1):
        for m in range(-n, n + 1):
            acn = n * (n + 1) + m
            sh = _real_sh_sn3d(n, m, az_ambix, el)
            if n == 0 and m == 0:
                # W channel: project-internal FuMa-style sqrt(2) reduction so that
                # order=1 reduces to encode_foa exactly.
                sh = sh * _SQRT2_INV
            out[:, acn] = g_mono * sh

    return out.astype(np.float32)


__all__ = ["encode_hoa"]

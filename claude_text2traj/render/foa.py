"""FOA (First-Order Ambisonics) encoder — AmbiX ACN/SN3D, channel order [W, Y, Z, X].

Pure numpy. No SOFA, no audio I/O.

Convention boundary
-------------------
Project pipeline uses ``az > 0 = RIGHT`` (right-of-image-positive). AmbiX SN3D uses
``az > 0 = LEFT`` (counter-clockwise from front, standard ambisonics). We negate az
exactly once at the encode boundary — see project memory for the long history of
sign-convention bugs (vid2spatial pipeline._render_spatial_audio() 2026-02-25).

Encoding (SN3D-normalized, first-order):
    theta = -az_pipeline,  phi = el
    W = mono / sqrt(2)
    Y = mono * cos(phi) * sin(theta)
    Z = mono * sin(phi)
    X = mono * cos(phi) * cos(theta)
"""
from __future__ import annotations

import numpy as np

_SQRT2_INV = 1.0 / np.sqrt(2.0)


def encode_foa(
    traj_dict: dict,
    mono: np.ndarray,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Encode a mono signal + densified trajectory into 4-channel AmbiX FOA.

    Parameters
    ----------
    traj_dict : dict from ``dsp.densify``, with arrays ``t, az, el, gain`` (and others).
    mono      : 1-D numpy array of audio samples at ``sample_rate``.
    sample_rate : audio sample rate (Hz). Trajectory is resampled to this rate via np.interp.

    Returns
    -------
    np.ndarray of shape ``(M, 4)``, dtype float32, channel order ``[W, Y, Z, X]``.
    """
    mono = np.asarray(mono, dtype=np.float64).reshape(-1)
    M = mono.shape[0]
    if M == 0:
        return np.zeros((0, 4), dtype=np.float32)

    t_traj = np.asarray(traj_dict["t"], dtype=np.float64)
    az_traj = np.asarray(traj_dict["az"], dtype=np.float64)
    el_traj = np.asarray(traj_dict["el"], dtype=np.float64)
    gain_traj = np.asarray(traj_dict["gain"], dtype=np.float64)

    if t_traj.size == 0:
        raise ValueError("trajectory is empty")

    # Resample trajectory to audio sample rate.
    if t_traj.size == 1 or float(t_traj[-1]) <= float(t_traj[0]):
        az = np.full(M, float(az_traj[0]))
        el = np.full(M, float(el_traj[0]))
        gain = np.full(M, float(gain_traj[0]))
    else:
        sample_t = np.linspace(float(t_traj[0]), float(t_traj[-1]), M)
        az = np.interp(sample_t, t_traj, az_traj)
        el = np.interp(sample_t, t_traj, el_traj)
        gain = np.interp(sample_t, t_traj, gain_traj)

    theta = -az  # AmbiX-convention boundary; see module docstring.
    phi = el

    g_mono = mono * gain

    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    W = g_mono * _SQRT2_INV
    Y = g_mono * cos_phi * sin_theta
    Z = g_mono * sin_phi
    X = g_mono * cos_phi * cos_theta

    return np.stack([W, Y, Z, X], axis=1).astype(np.float32)


__all__ = ["encode_foa"]

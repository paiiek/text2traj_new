"""Binaural HRTF renderer — KEMAR SOFA, per-block FFT convolution + overlap-add.

Inputs
------
- traj_dict : output of dsp.densify, with arrays t, az, el, gain (and others).
- mono      : 1-D numpy array of audio samples at sample_rate.
- sofa_path : path to a SimpleFreeFieldHRIR SOFA file (KEMAR-compatible).

Output
------
np.ndarray shape (M, 2), float32 — stereo binaural signal.

Conventions
-----------
Project pipeline uses ``az > 0 = RIGHT``. SOFA SimpleFreeFieldHRIR uses
``az > 0 = LEFT`` (CCW positive). We negate at the lookup boundary exactly once.

Strategy
--------
- Resample (az, el, gain) from trajectory rate to audio rate.
- Split mono into blocks of size `block_size` (default = sample_rate // 30 ≈ 1600 @ 48k).
- For each block: pick the nearest HRIR for the block's mid-sample (az, el),
  fftconvolve(mono_block_with_gain, hrir[ear]) for each ear.
- Overlap-add the (block + N_taps - 1) tails so block boundaries are click-free.
- Single SOFA load per call. Pure numpy + scipy.signal. Deterministic.
"""
from __future__ import annotations

import pathlib

import numpy as np
from scipy.signal import fftconvolve

from claude_text2traj.render._sofa import load_kemar_hrirs


def _build_lookup(az_rad: np.ndarray, el_rad: np.ndarray) -> dict[tuple[int, int], int]:
    """Build a 1°-resolution (az_deg mod 360, el_deg) → row-index map."""
    az_deg = np.degrees(az_rad) % 360.0
    el_deg = np.degrees(el_rad)
    lookup: dict[tuple[int, int], int] = {}
    for i in range(az_rad.shape[0]):
        key = (int(round(az_deg[i])) % 360, int(round(el_deg[i])))
        lookup.setdefault(key, i)
    return lookup


def _nearest_idx(
    lookup: dict[tuple[int, int], int],
    az_rad: float,
    el_rad: float,
) -> int:
    """Nearest-neighbor lookup — pipeline (az>0=RIGHT) → SOFA (az>0=LEFT) at this boundary."""
    az_sofa_deg = (-np.degrees(az_rad)) % 360.0
    el_sofa_deg = float(np.clip(np.degrees(el_rad), -89.0, 90.0))
    az_int = int(round(az_sofa_deg)) % 360
    el_int = int(round(el_sofa_deg))
    if (az_int, el_int) in lookup:
        return lookup[(az_int, el_int)]

    el_avail = sorted({k[1] for k in lookup if k[0] == az_int})
    if not el_avail:
        # No measurements at this az — fall back to nearest azimuth on the unit circle.
        az_avail = sorted({k[0] for k in lookup})
        az_int = min(az_avail, key=lambda a: min(abs(a - az_int), 360 - abs(a - az_int)))
        el_avail = sorted({k[1] for k in lookup if k[0] == az_int})
    el_pick = min(el_avail, key=lambda e: abs(e - el_int))
    return lookup[(az_int, el_pick)]


def render_binaural(
    traj_dict: dict,
    mono: np.ndarray,
    sofa_path: str | pathlib.Path,
    sample_rate: int = 48000,
    block_size: int | None = None,
) -> np.ndarray:
    """Render a stereo binaural signal from a densified trajectory + mono audio."""
    mono = np.asarray(mono, dtype=np.float64).reshape(-1)
    M = mono.shape[0]
    if M == 0:
        return np.zeros((0, 2), dtype=np.float32)

    sofa = load_kemar_hrirs(sofa_path)
    if int(sofa["fs"]) != int(sample_rate):
        raise ValueError(
            f"sample_rate ({sample_rate}) != SOFA fs ({sofa['fs']}); "
            "HRIR resampling is not supported in v1 — render at the SOFA's native rate."
        )

    hrirs = sofa["hrirs"]
    n_taps = int(hrirs.shape[2])
    lookup = _build_lookup(sofa["az_rad"], sofa["el_rad"])

    if block_size is None:
        block_size = max(sample_rate // 30, 1)

    t_traj = np.asarray(traj_dict["t"], dtype=np.float64)
    az_traj = np.asarray(traj_dict["az"], dtype=np.float64)
    el_traj = np.asarray(traj_dict["el"], dtype=np.float64)
    gain_traj = np.asarray(traj_dict["gain"], dtype=np.float64)
    if t_traj.size == 0:
        raise ValueError("trajectory is empty")

    if t_traj.size == 1 or float(t_traj[-1]) <= float(t_traj[0]):
        sample_az = np.full(M, float(az_traj[0]))
        sample_el = np.full(M, float(el_traj[0]))
        sample_gain = np.full(M, float(gain_traj[0]))
    else:
        sample_t = np.linspace(float(t_traj[0]), float(t_traj[-1]), M)
        sample_az = np.interp(sample_t, t_traj, az_traj)
        sample_el = np.interp(sample_t, t_traj, el_traj)
        sample_gain = np.interp(sample_t, t_traj, gain_traj)

    output = np.zeros((M + n_taps - 1, 2), dtype=np.float64)
    pre_gain_mono = mono * sample_gain

    for start in range(0, M, block_size):
        end = min(start + block_size, M)
        mid = (start + end) // 2
        idx = _nearest_idx(lookup, float(sample_az[mid]), float(sample_el[mid]))
        hrir = hrirs[idx]  # (2, N_taps)
        block = pre_gain_mono[start:end]
        if block.size == 0:
            continue
        l = fftconvolve(block, hrir[0])
        r = fftconvolve(block, hrir[1])
        output[start:start + l.size, 0] += l
        output[start:start + r.size, 1] += r

    return output[:M].astype(np.float32)


__all__ = ["render_binaural"]

"""Distance-to-DSP-parameter mappings.

Both functions accept scalar or array inputs (via np.asarray) and return the
same shape.  The normalised distance *d* is expected in [0, 1] where
  d = 0  →  source at the listener (closest / loudest / brightest)
  d = 1  →  source at maximum range (farthest / quietest / darkest)
Values outside [0, 1] are clipped before the formula is applied.

Defaults are taken directly from the vid2spatial_v2 final confirmed parameters
(memory: "vid2spatial_v2 Final Setting 2026-03-01, CONFIRMED"):
  gain_k=1.5, gain_min=0.10
  lpf_fmin=1200 Hz, lpf_fmax=6000 Hz
"""
from __future__ import annotations

import numpy as np


def distance_to_gain(
    d: "float | np.ndarray",
    k: float = 1.5,
    gmin: float = 0.10,
) -> "float | np.ndarray":
    """Convert normalised distance to amplitude gain.

    Formula::
        gain = gmin + (1.0 - gmin) * (1.0 - clip(d, 0, 1)) ** k

    Parameters
    ----------
    d    : normalised distance in [0, 1].  Clipped if outside.
    k    : roll-off exponent (>0).  Default 1.5.
    gmin : minimum gain floor (>0, ≤1).  Default 0.10.

    Returns
    -------
    Amplitude gain in [gmin, 1.0], same shape as *d*.
    """
    d_arr = np.asarray(d, dtype=float)
    d_clipped = np.clip(d_arr, 0.0, 1.0)
    gain = gmin + (1.0 - gmin) * (1.0 - d_clipped) ** k
    # Return scalar when input was scalar
    return float(gain) if d_arr.ndim == 0 else gain


def distance_to_lpf(
    d: "float | np.ndarray",
    fmin: float = 1200.0,
    fmax: float = 6000.0,
) -> "float | np.ndarray":
    """Convert normalised distance to LPF cutoff frequency (Hz).

    Formula::
        lpf = fmin + (fmax - fmin) * (1.0 - clip(d, 0, 1))

    So d=0 → fmax (closest = full bandwidth), d=1 → fmin (farthest = dark).

    Parameters
    ----------
    d    : normalised distance in [0, 1].  Clipped if outside.
    fmin : cutoff at maximum distance (Hz).  Default 1200.
    fmax : cutoff at minimum distance (Hz).  Default 6000.

    Returns
    -------
    LPF cutoff in [fmin, fmax] Hz, same shape as *d*.
    """
    d_arr = np.asarray(d, dtype=float)
    d_clipped = np.clip(d_arr, 0.0, 1.0)
    lpf = fmin + (fmax - fmin) * (1.0 - d_clipped)
    return float(lpf) if d_arr.ndim == 0 else lpf

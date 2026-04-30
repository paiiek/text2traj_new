"""Azimuth angle unwrapping and wrapping utilities.

These functions mirror the fix applied in vid2spatial (memory: "az wrap-around
2026-02-25"): linear interpolation must be done on the *unwrapped* (continuous)
signal to avoid spurious shortcuts through 0 when the true trajectory passes
through ±π.
"""
from __future__ import annotations

import numpy as np


def unwrap_az(az: "float | np.ndarray") -> np.ndarray:
    """Unwrap azimuth array to remove ±π discontinuities.

    Wraps ``np.unwrap`` with ``discont=π`` and ensures float64 output.
    The result is a *continuous* signal — it is NOT re-folded back into
    (-π, π].  Pass through ``wrap_to_pi`` afterwards if you need that.

    Parameters
    ----------
    az : azimuth angles in radians (scalar or array).

    Returns
    -------
    Continuous (unwrapped) azimuth as a 1-D float64 ndarray.
    """
    return np.unwrap(np.asarray(az, dtype=float), discont=np.pi)


def wrap_to_pi(az: "float | np.ndarray") -> "float | np.ndarray":
    """Fold angles into the half-open interval (-π, π].

    Formula::
        ((az + π) % (2π)) - π

    Parameters
    ----------
    az : azimuth angles in radians (scalar or 1-D array).

    Returns
    -------
    Angles in (-π, π], same shape and type as input.
    """
    az_arr = np.asarray(az, dtype=float)
    wrapped = ((az_arr + np.pi) % (2.0 * np.pi)) - np.pi
    return float(wrapped) if az_arr.ndim == 0 else wrapped

"""Asymmetric one-pole IIR smoother.

Defaults match the vid2spatial_v2 final confirmed parameters
(memory: "vid2spatial_v2 Final Setting 2026-03-01"):
  attack  = 0.7 s  (slow rise — d_rel gain rising)
  release = 0.2 s  (faster fall)
  fs      = 30.0 Hz (trajectory frame rate)
"""
from __future__ import annotations

import math

import numpy as np


def smooth_one_pole(
    x: "np.ndarray",
    attack: float = 0.7,
    release: float = 0.2,
    fs: float = 30.0,
) -> np.ndarray:
    """Asymmetric one-pole IIR smoothing.

    For each sample i ≥ 1:
      - if x[i] > y[i-1]:  y[i] = α_a * y[i-1] + (1 - α_a) * x[i]   (attack)
      - else:               y[i] = α_r * y[i-1] + (1 - α_r) * x[i]   (release)

    where
      α_a = exp(-1 / (attack  * fs))
      α_r = exp(-1 / (release * fs))

    y[0] = x[0]  (initialised to first sample, no transient).

    Parameters
    ----------
    x       : input signal, 1-D array-like.
    attack  : attack time constant in seconds (controls how fast output *rises*).
              Default 0.7.
    release : release time constant in seconds (controls how fast output *falls*).
              Default 0.2.
    fs      : sample rate in Hz.  Default 30 (trajectory fps).

    Returns
    -------
    Smoothed output as a float64 ndarray of the same length as *x*.
    """
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim != 1:
        raise ValueError(f"smooth_one_pole expects 1-D input, got shape {x_arr.shape}")

    alpha_a = math.exp(-1.0 / (attack * fs))
    alpha_r = math.exp(-1.0 / (release * fs))

    y = np.empty_like(x_arr)
    y[0] = x_arr[0]
    for i in range(1, len(x_arr)):
        if x_arr[i] > y[i - 1]:
            y[i] = alpha_a * y[i - 1] + (1.0 - alpha_a) * x_arr[i]
        else:
            y[i] = alpha_r * y[i - 1] + (1.0 - alpha_r) * x_arr[i]
    return y

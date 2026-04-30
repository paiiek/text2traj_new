"""Densify a sparse keyframe list into per-sample arrays.

The pipeline:
  1. Validate keyframes via ``validate_keyframes``.
  2. Build a uniform time grid at *fps* samples/second.
  3. Interpolate each channel:
     - az  : unwrap → linear interp → wrap_to_pi  (avoids ±π shortcut bug)
     - el  : linear interp
     - dist: linear interp
     - gain: linear interp
     - lpf_hz: see below
  4. lpf_hz fallback logic:
     - ALL keyframes have lpf_hz  → interpolate the explicit values.
     - NO  keyframes have lpf_hz  → compute distance_to_lpf(dist) at output samples.
     - MIXED                      → for keyframes without lpf_hz, substitute
                                    distance_to_lpf(kf['dist']) as a stand-in value,
                                    then interpolate those synthesised + explicit values.
"""
from __future__ import annotations

import numpy as np

from claude_text2traj.validate import validate_keyframes
from .distance import distance_to_gain, distance_to_lpf
from .unwrap import unwrap_az, wrap_to_pi


def densify(keyframes: list[dict], fps: float = 30.0) -> dict[str, np.ndarray]:
    """Interpolate a sparse keyframe list into dense per-sample arrays.

    Parameters
    ----------
    keyframes : list of keyframe dicts, each with keys:
                  t (s), az (rad), el (rad), dist (normalised [0,1]), gain ([0,1])
                  and optionally lpf_hz (Hz).
                Validated via ``validate_keyframes`` before any computation.
    fps       : output sample rate in frames/second.  Default 30.

    Returns
    -------
    dict with keys ``t, az, el, dist, gain, lpf_hz``, each a float64 ndarray
    of consistent length N.

    Single-keyframe input
    ---------------------
    Returns length-1 arrays containing exactly the values of that keyframe.
    lpf_hz for a single keyframe with no explicit value is computed via
    ``distance_to_lpf(kf['dist'])``.

    lpf_hz MIXED fallback
    ---------------------
    For keyframes that do NOT specify lpf_hz, ``distance_to_lpf(kf['dist'])``
    is used as a proxy before interpolation.  This keeps the mapping smooth
    even when some keyframes are annotated and others are not.
    """
    validate_keyframes(keyframes)

    # ── single-keyframe shortcut ──────────────────────────────────────────────
    if len(keyframes) == 1:
        kf = keyframes[0]
        lpf_val = kf.get("lpf_hz", distance_to_lpf(float(kf["dist"])))
        return {
            "t":      np.array([float(kf["t"])]),
            "az":     np.array([float(kf["az"])]),
            "el":     np.array([float(kf["el"])]),
            "dist":   np.array([float(kf["dist"])]),
            "gain":   np.array([float(kf["gain"])]),
            "lpf_hz": np.array([float(lpf_val)]),
        }

    # ── extract source arrays ─────────────────────────────────────────────────
    t_kf   = np.array([kf["t"]    for kf in keyframes], dtype=float)
    az_kf  = np.array([kf["az"]   for kf in keyframes], dtype=float)
    el_kf  = np.array([kf["el"]   for kf in keyframes], dtype=float)
    dist_kf = np.array([kf["dist"] for kf in keyframes], dtype=float)
    gain_kf = np.array([kf["gain"] for kf in keyframes], dtype=float)

    # lpf_hz: determine coverage
    has_lpf = [("lpf_hz" in kf) for kf in keyframes]
    all_have = all(has_lpf)
    none_have = not any(has_lpf)

    if all_have:
        lpf_kf = np.array([kf["lpf_hz"] for kf in keyframes], dtype=float)
    else:
        # MIXED or NONE: synthesise missing values from distance proxy
        lpf_kf = np.array([
            kf["lpf_hz"] if "lpf_hz" in kf else distance_to_lpf(float(kf["dist"]))
            for kf in keyframes
        ], dtype=float)

    # ── build output time grid ────────────────────────────────────────────────
    t_start, t_end = t_kf[0], t_kf[-1]
    n_samples = round((t_end - t_start) * fps) + 1
    t_out = np.linspace(t_start, t_end, n_samples)

    # ── interpolate ───────────────────────────────────────────────────────────
    # az: unwrap on the keyframe knots, interp, then re-wrap
    az_unwrapped_kf = unwrap_az(az_kf)
    az_unwrapped_out = np.interp(t_out, t_kf, az_unwrapped_kf)
    az_out = wrap_to_pi(az_unwrapped_out)

    el_out   = np.interp(t_out, t_kf, el_kf)
    dist_out = np.interp(t_out, t_kf, dist_kf)
    gain_out = np.interp(t_out, t_kf, gain_kf)

    if none_have:
        # Compute from dense dist (most accurate fallback)
        lpf_out = distance_to_lpf(dist_out)
    else:
        lpf_out = np.interp(t_out, t_kf, lpf_kf)

    return {
        "t":      t_out,
        "az":     az_out,
        "el":     el_out,
        "dist":   dist_out,
        "gain":   gain_out,
        "lpf_hz": lpf_out,
    }

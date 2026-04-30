"""claude_text2traj.dsp — pure-numpy DSP utilities for dense trajectory processing.

Public API
----------
densify            : interpolate keyframe list → dense per-sample arrays
distance_to_gain   : normalised distance [0,1] → amplitude gain
distance_to_lpf    : normalised distance [0,1] → LPF cutoff Hz
unwrap_az          : continuous az (no ±π discontinuity)
wrap_to_pi         : fold any angle back into (-π, π]
smooth_one_pole    : asymmetric one-pole IIR smoothing
"""
from .densify import densify
from .distance import distance_to_gain, distance_to_lpf
from .unwrap import unwrap_az, wrap_to_pi
from .smooth import smooth_one_pole

__all__ = [
    "densify",
    "distance_to_gain",
    "distance_to_lpf",
    "unwrap_az",
    "wrap_to_pi",
    "smooth_one_pole",
]

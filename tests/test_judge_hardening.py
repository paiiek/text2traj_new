"""Regression tests for Phase 5b §3 gate hardening (az consecutive-jump check).

Tests a–c: unit tests for the new az-jump threshold logic.
Tests d–h: fixture-based regression against actual Phase 5a OOD outputs.
"""
from __future__ import annotations

import math

import pytest

from eval.judge import rule_based_judge

# ---------------------------------------------------------------------------
# Shared fixtures (actual Phase 5a outputs)
# ---------------------------------------------------------------------------

_META_OOD_LONG_04 = {
    "expected_mode": "trajectory",
    "direction": "lateral",
    "min_keyframes": 5,
    "max_keyframes": 14,
}
_OUTPUT_OOD_LONG_04 = [
    {"label": "hummingbird", "keyframes": [
        {"t": 0.0, "az": 1.5, "el": 0.1, "dist": 0.7, "gain": 0.4},
        {"t": 1.0, "az": 1.4, "el": 0.1, "dist": 0.1, "gain": 0.9},
        {"t": 2.5, "az": 1.3, "el": 0.1, "dist": 0.1, "gain": 0.9},
        {"t": 3.5, "az": 0.0, "el": 0.0, "dist": 0.2, "gain": 0.85},
        {"t": 5.0, "az": -3.0, "el": 0.1, "dist": 0.3, "gain": 0.75},
        {"t": 6.5, "az": 3.0, "el": 0.1, "dist": 0.5, "gain": 0.6},
        {"t": 8.0, "az": 0.3, "el": 1.2, "dist": 0.85, "gain": 0.2, "lpf_hz": 3000},
    ]},
]

_META_OOD_KREN_02 = {
    "expected_mode": "trajectory",
    "direction": "lateral",
    "min_keyframes": 4,
    "max_keyframes": 10,
}
_OUTPUT_OOD_KREN_02 = [
    {"label": "helicopter", "keyframes": [
        {"t": 0.0, "az": 0.0, "el": 1.1, "dist": 0.35, "gain": 0.85},
        {"t": 2.0, "az": 1.5708, "el": 1.1, "dist": 0.35, "gain": 0.85},
        {"t": 4.0, "az": 3.1415, "el": 1.1, "dist": 0.35, "gain": 0.85},
        {"t": 6.0, "az": -1.5708, "el": 1.1, "dist": 0.35, "gain": 0.85},
        {"t": 8.0, "az": 0.0, "el": 1.1, "dist": 0.35, "gain": 0.85},
    ]},
]

_META_OOD_META_02 = {
    "expected_mode": "trajectory",
    "direction": "approaching",
    "min_keyframes": 3,
    "max_keyframes": 8,
}
_OUTPUT_OOD_META_02 = [
    {"label": "thunder", "keyframes": [
        {"t": 0.0, "az": -2.8, "el": 0.3, "dist": 0.92, "gain": 0.2, "lpf_hz": 300.0},
        {"t": 3.0, "az": -1.5, "el": 0.6, "dist": 0.6, "gain": 0.5, "lpf_hz": 800.0},
        {"t": 6.0, "az": 0.0, "el": 1.5707963267948966, "dist": 0.08, "gain": 1.0, "lpf_hz": 8000.0},
    ]},
]

_META_OOD_LONG_06 = {
    "expected_mode": "trajectory",
    "direction": "lateral",
    "min_keyframes": 3,
    "max_keyframes": 10,
}
_OUTPUT_OOD_LONG_06 = [
    {"label": "wind chimes left", "keyframes": [
        {"t": 0.0, "az": -1.0, "el": 0.2, "dist": 0.15, "gain": 0.3},
        {"t": 3.0, "az": -1.0, "el": 0.2, "dist": 0.15, "gain": 0.5},
        {"t": 6.0, "az": -0.3, "el": 0.2, "dist": 0.12, "gain": 0.9},
        {"t": 9.0, "az": -0.3, "el": 0.2, "dist": 0.15, "gain": 0.2},
        {"t": 12.0, "az": -1.0, "el": 0.2, "dist": 0.2, "gain": 0.1},
    ]},
    {"label": "wind chimes right", "keyframes": [
        {"t": 0.0, "az": 1.0, "el": 0.2, "dist": 0.25, "gain": 0.05},
        {"t": 3.0, "az": 1.0, "el": 0.2, "dist": 0.2, "gain": 0.15},
        {"t": 6.0, "az": 0.3, "el": 0.2, "dist": 0.12, "gain": 0.9},
        {"t": 9.0, "az": 1.0, "el": 0.2, "dist": 0.15, "gain": 0.6},
        {"t": 12.0, "az": 1.0, "el": 0.2, "dist": 0.15, "gain": 0.75},
    ]},
    {"label": "wind gust", "keyframes": [
        {"t": 4.5, "az": -1.2, "el": 0.1, "dist": 0.3, "gain": 0.0},
        {"t": 6.0, "az": 0.0, "el": 0.1, "dist": 0.2, "gain": 0.6},
        {"t": 7.5, "az": 1.2, "el": 0.1, "dist": 0.3, "gain": 0.0},
    ]},
]

_META_OOD_POET_04 = {
    "expected_mode": "static",
    "direction": "none",
    "min_keyframes": 1,
    "max_keyframes": 1,
}
_OUTPUT_OOD_POET_04 = [
    {"label": "star whisper 1", "keyframes": [
        {"t": 0.0, "az": -2.8, "el": 1.2, "dist": 0.95, "gain": 0.15, "lpf_hz": 3500},
        {"t": 10.0, "az": -2.5, "el": 1.3, "dist": 0.95, "gain": 0.12, "lpf_hz": 3500},
    ]},
    {"label": "star whisper 2", "keyframes": [
        {"t": 0.0, "az": 0.3, "el": 1.5, "dist": 0.92, "gain": 0.18, "lpf_hz": 4000},
        {"t": 10.0, "az": 0.5, "el": 1.4, "dist": 0.93, "gain": 0.15, "lpf_hz": 4000},
    ]},
    {"label": "star whisper 3", "keyframes": [
        {"t": 0.0, "az": 1.9, "el": 1.1, "dist": 0.94, "gain": 0.14, "lpf_hz": 3800},
        {"t": 10.0, "az": 2.1, "el": 1.2, "dist": 0.95, "gain": 0.13, "lpf_hz": 3800},
    ]},
    {"label": "star whisper 4", "keyframes": [
        {"t": 0.0, "az": -1.0, "el": 1.45, "dist": 0.9, "gain": 0.16, "lpf_hz": 4200},
        {"t": 10.0, "az": -0.8, "el": 1.5, "dist": 0.91, "gain": 0.14, "lpf_hz": 4200},
    ]},
    {"label": "star whisper 5", "keyframes": [
        {"t": 0.0, "az": 2.9, "el": 1.0, "dist": 0.93, "gain": 0.13, "lpf_hz": 3600},
        {"t": 10.0, "az": 3.0, "el": 1.1, "dist": 0.94, "gain": 0.12, "lpf_hz": 3600},
    ]},
]


# ---------------------------------------------------------------------------
# a. az jump > π fails structural_validity
# ---------------------------------------------------------------------------

def test_az_jump_over_pi_fails_structural_validity():
    meta = {
        "expected_mode": "trajectory",
        "direction": "lateral",
        "min_keyframes": 2,
        "max_keyframes": 10,
    }
    output = [
        {"t": 0.0, "az": -3.0, "el": 0.0, "dist": 0.5, "gain": 0.5},
        {"t": 1.0, "az": 3.0, "el": 0.0, "dist": 0.5, "gain": 0.5},
    ]
    result = rule_based_judge(meta, output)
    assert result.structural_validity == 0.0
    assert result.total == 0.0


# ---------------------------------------------------------------------------
# b. az jump exactly π passes (threshold is strictly > π)
# ---------------------------------------------------------------------------

def test_az_jump_exactly_pi_passes():
    meta = {
        "expected_mode": "trajectory",
        "direction": "lateral",
        "min_keyframes": 2,
        "max_keyframes": 10,
    }
    output = [
        {"t": 0.0, "az": -1.5707963267948966, "el": 0.0, "dist": 0.5, "gain": 0.5},
        {"t": 1.0, "az": 1.5707963267948966, "el": 0.0, "dist": 0.5, "gain": 0.5},
    ]
    result = rule_based_judge(meta, output)
    assert result.structural_validity == 2.0


# ---------------------------------------------------------------------------
# c. az jump of π + 0.01 fails
# ---------------------------------------------------------------------------

def test_az_jump_at_pi_plus_epsilon_fails():
    meta = {
        "expected_mode": "trajectory",
        "direction": "lateral",
        "min_keyframes": 2,
        "max_keyframes": 10,
    }
    jump = math.pi + 0.01
    output = [
        {"t": 0.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.5},
        {"t": 1.0, "az": jump, "el": 0.0, "dist": 0.5, "gain": 0.5},
    ]
    result = rule_based_judge(meta, output)
    assert result.structural_validity == 0.0
    assert result.total == 0.0


# ---------------------------------------------------------------------------
# d. hummingbird (ood-long-04) fails gate
# ---------------------------------------------------------------------------

def test_hummingbird_trajectory_fails_gate():
    result = rule_based_judge(_META_OOD_LONG_04, _OUTPUT_OOD_LONG_04)
    assert result.structural_validity == 0.0


# ---------------------------------------------------------------------------
# e. helicopter (ood-kren-02) fails gate
# ---------------------------------------------------------------------------

def test_helicopter_trajectory_fails_gate():
    result = rule_based_judge(_META_OOD_KREN_02, _OUTPUT_OOD_KREN_02)
    assert result.structural_validity == 0.0


# ---------------------------------------------------------------------------
# f. ood-meta-02 still passes gate
# ---------------------------------------------------------------------------

def test_meta02_still_passes_gate():
    result = rule_based_judge(_META_OOD_META_02, _OUTPUT_OOD_META_02)
    assert result.structural_validity == 2.0


# ---------------------------------------------------------------------------
# g. ood-long-06 still passes gate
# ---------------------------------------------------------------------------

def test_long06_still_passes_gate():
    result = rule_based_judge(_META_OOD_LONG_06, _OUTPUT_OOD_LONG_06)
    assert result.structural_validity == 2.0


# ---------------------------------------------------------------------------
# h. ood-poet-04 still gives total <= 4.0
# ---------------------------------------------------------------------------

def test_poet04_still_gives_low_total():
    result = rule_based_judge(_META_OOD_POET_04, _OUTPUT_OOD_POET_04)
    assert result.total <= 4.0

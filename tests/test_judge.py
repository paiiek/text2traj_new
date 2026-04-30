"""Tests for eval.rule_based_judge — Phase 5a foundation."""
from __future__ import annotations

import math

import pytest

from eval import JudgeResult, rule_based_judge


# -- Fixture-style prompt metadata -----------------------------------------------------

STATIC = {
    "expected_mode": "static",
    "direction": "none",
    "min_keyframes": 1,
    "max_keyframes": 1,
}
APPROACH = {
    "expected_mode": "trajectory",
    "direction": "approaching",
    "min_keyframes": 2,
    "max_keyframes": 6,
}
RECEDE = {
    "expected_mode": "trajectory",
    "direction": "receding",
    "min_keyframes": 2,
    "max_keyframes": 6,
}
LATERAL = {
    "expected_mode": "trajectory",
    "direction": "lateral",
    "min_keyframes": 2,
    "max_keyframes": 6,
}


def _kf(t, az, el, dist, gain):
    return {"t": t, "az": az, "el": el, "dist": dist, "gain": gain}


# -- Structural validity gate ----------------------------------------------------------


def test_judge_zero_on_empty_output():
    r = rule_based_judge(STATIC, [])
    assert r.total == 0.0
    assert r.structural_validity == 0.0


def test_judge_zero_on_non_monotonic_t():
    out = [_kf(0.0, 0.0, 0.0, 0.5, 0.5), _kf(-0.1, 0.0, 0.0, 0.5, 0.5)]
    r = rule_based_judge(LATERAL, out)
    assert r.total == 0.0


def test_judge_zero_on_nan():
    out = [_kf(0.0, float("nan"), 0.0, 0.5, 0.5)]
    r = rule_based_judge(STATIC, out)
    assert r.total == 0.0


def test_judge_zero_on_az_out_of_range():
    out = [_kf(0.0, 5.0, 0.0, 0.5, 0.5)]
    r = rule_based_judge(STATIC, out)
    assert r.total == 0.0


def test_judge_zero_on_dist_negative():
    out = [_kf(0.0, 0.0, 0.0, -0.1, 0.5)]
    r = rule_based_judge(STATIC, out)
    assert r.total == 0.0


def test_judge_zero_on_unrecognised_shape():
    r = rule_based_judge(STATIC, "not-a-traj")
    assert r.total == 0.0


# -- Static path -----------------------------------------------------------------------


def test_judge_perfect_static():
    out = [_kf(0.0, 0.7, 0.0, 0.6, 0.5)]
    r = rule_based_judge(STATIC, out)
    assert r.total == pytest.approx(10.0)


def test_judge_static_with_two_keyframes_loses_count_band():
    out = [_kf(0.0, 0.7, 0.0, 0.6, 0.5), _kf(1.0, 0.7, 0.0, 0.6, 0.5)]
    r = rule_based_judge(STATIC, out)
    # static + multi-kf: count_in_band, direction_coherence, dynamic_range,
    # envelope_coherence all penalize. SV=2, count_in_band=1 (mn-1=0; mx+1=2 → ±1 grace),
    # others 0.
    assert r.structural_validity == 2.0
    assert r.direction_coherence == 0.0
    assert r.dynamic_range == 0.0
    assert r.envelope_coherence == 0.0


# -- Trajectory: approaching -----------------------------------------------------------


def test_judge_approaching_high_score():
    out = [
        _kf(0.0, 0.0, 0.0, 0.9, 0.2),
        _kf(1.0, 0.0, 0.0, 0.6, 0.5),
        _kf(2.0, 0.0, 0.0, 0.3, 0.9),
    ]
    r = rule_based_judge(APPROACH, out)
    assert r.passed(6.0)
    # No az span → dynamic_range falls back to dist_span (0.6) → full 2.0.
    assert r.dynamic_range == 2.0


def test_judge_approaching_wrong_direction_penalised():
    # gain falls and dist rises — that's "receding"-shaped output for an "approaching" prompt.
    out = [_kf(0.0, 0.0, 0.0, 0.2, 0.9), _kf(1.5, 0.0, 0.0, 0.8, 0.2)]
    r = rule_based_judge(APPROACH, out)
    assert r.direction_coherence == 0.0
    assert r.envelope_coherence < 1.0


# -- Trajectory: receding --------------------------------------------------------------


def test_judge_receding_high_score():
    out = [_kf(0.0, 0.0, 0.0, 0.2, 0.9), _kf(2.0, 0.0, 0.0, 0.7, 0.3)]
    r = rule_based_judge(RECEDE, out)
    assert r.passed(6.0)


# -- Trajectory: lateral ---------------------------------------------------------------


def test_judge_lateral_high_score():
    # az sweeps left to right; dist + gain hold steady (typical of "passes by").
    out = [
        _kf(0.0, -math.pi / 3, 0.0, 0.5, 0.7),
        _kf(1.0, 0.0, 0.0, 0.4, 0.85),
        _kf(2.0, math.pi / 3, 0.0, 0.5, 0.7),
    ]
    r = rule_based_judge(LATERAL, out)
    assert r.passed(6.0)
    assert r.direction_coherence == 2.0  # span > 0.5


def test_judge_lateral_no_az_movement_penalised():
    out = [_kf(0.0, 0.0, 0.0, 0.5, 0.5), _kf(1.0, 0.05, 0.0, 0.5, 0.5)]
    r = rule_based_judge(LATERAL, out)
    assert r.direction_coherence == 0.0  # span < 0.2


# -- Sources payload (Phase 1) ---------------------------------------------------------


def test_judge_sources_aggregate_mean():
    payload = {
        "sources": [
            {"label": "a", "keyframes": [_kf(0.0, 0.0, 0.0, 0.5, 0.5)]},
            {"label": "b", "keyframes": [_kf(0.0, 0.7, 0.0, 0.6, 0.4)]},
        ]
    }
    r = rule_based_judge(STATIC, payload)
    assert r.total == pytest.approx(10.0)


def test_judge_sources_one_bad_one_good():
    payload = {
        "sources": [
            {"label": "good", "keyframes": [_kf(0.0, 0.0, 0.0, 0.5, 0.5)]},
            {"label": "bad", "keyframes": []},
        ]
    }
    r = rule_based_judge(STATIC, payload)
    assert 0.0 < r.total < 10.0


# -- Threshold helper ------------------------------------------------------------------


def test_judge_passed_threshold_default():
    r = JudgeResult(6.0, 2.0, 2.0, 2.0, 0.0, 0.0)
    assert r.passed()
    r2 = JudgeResult(5.99, 2.0, 2.0, 2.0, 0.0, 0.0)
    assert not r2.passed()


# -- Peak-based direction (regression: review HIGH 2026-04-30) ------------------------


def test_judge_approaching_with_fade_back_to_far():
    """Thunder rolls in, breaks overhead, then fades behind. Naive start-vs-end
    deltas would zero this out; peak-based comparison must credit the approach.
    """
    out = [
        _kf(0.0, 0.0, 0.0, 0.95, 0.15),   # far + quiet
        _kf(1.5, 0.0, 0.0, 0.20, 0.95),   # peak
        _kf(3.0, math.pi / 4, 0.0, 0.85, 0.30),  # fading away
    ]
    r = rule_based_judge(APPROACH, out)
    assert r.direction_coherence == 2.0  # min(dist) < start-0.1 AND max(gain) > start+0.05


def test_judge_receding_with_initial_lull():
    """Boat lingers a moment then recedes. Peak-based: max(dist) > start, min(gain) < start."""
    out = [
        _kf(0.0, 0.0, 0.0, 0.30, 0.80),   # close + loud
        _kf(0.5, 0.0, 0.0, 0.32, 0.78),
        _kf(2.5, 0.0, 0.0, 0.85, 0.20),
    ]
    r = rule_based_judge(RECEDE, out)
    assert r.direction_coherence == 2.0


# -- Lateral with overhead vertical-arc (regression: review MEDIUM 2026-04-30) ---------


def test_judge_lateral_overhead_arc_through_el():
    """Drone climbs from horizon to overhead and down — purely vertical lateral."""
    out = [
        _kf(0.0, 0.0, 0.0, 0.5, 0.6),
        _kf(1.0, 0.0, math.pi / 2 - 0.1, 0.5, 0.7),
        _kf(2.0, 0.0, 0.0, 0.5, 0.6),
    ]
    r = rule_based_judge(LATERAL, out)
    assert r.direction_coherence == 2.0  # 2*el_span > 0.5


# -- Sources shape variants (regression: actual ClaudeBackend.generate_sources output) -


def test_judge_recognises_v1_text_to_sources_top_level_list():
    """text_to_sources returns ``list[{label, keyframes}]`` — not wrapped in
    ``{"sources": ...}``. The judge must distinguish that from a plain v0
    keyframe list."""
    out = [
        {"label": "thunder", "keyframes": [_kf(0.0, 0.0, math.pi / 4, 0.4, 0.7)]},
        {"label": "rain", "keyframes": [_kf(0.0, 0.7, 0.0, 0.5, 0.5)]},
    ]
    r = rule_based_judge(STATIC, out)
    assert r.total == pytest.approx(10.0)


def test_judge_recognises_dict_keyframes_shape():
    """Defensive: a raw v0 schema payload ``{"keyframes": [...]}`` should also work."""
    out = {"keyframes": [_kf(0.0, 0.7, 0.0, 0.5, 0.5)]}
    r = rule_based_judge(STATIC, out)
    assert r.total == pytest.approx(10.0)


def test_judge_v0_list_unaffected_by_shape_disambiguation():
    """A bare list of keyframes (no `label` key) must still be parsed as a single source."""
    out = [_kf(0.0, 0.7, 0.0, 0.5, 0.5)]
    r = rule_based_judge(STATIC, out)
    assert r.total == pytest.approx(10.0)


# -- Lateral envelope rebalance (review MEDIUM) ---------------------------------------


def test_judge_lateral_flat_gain_partial_credit():
    """Lateral with dead-flat gain — not wrong, but uninformative envelope."""
    out = [
        _kf(0.0, -1.0, 0.0, 0.5, 0.5),
        _kf(1.0, 0.0, 0.0, 0.5, 0.5),
        _kf(2.0, 1.0, 0.0, 0.5, 0.5),
    ]
    r = rule_based_judge(LATERAL, out)
    assert r.envelope_coherence == 1.0


def test_judge_lateral_natural_pass_by_envelope_full_credit():
    """Lateral with gentle loudness bump (close-at-peak) → full envelope credit."""
    out = [
        _kf(0.0, -1.0, 0.0, 0.6, 0.4),
        _kf(1.0, 0.0, 0.0, 0.4, 0.7),
        _kf(2.0, 1.0, 0.0, 0.6, 0.4),
    ]
    r = rule_based_judge(LATERAL, out)
    assert r.envelope_coherence == 2.0


def test_judge_lateral_cliff_jump_penalised():
    """A 0.95-gain cliff is implausible for a lateral pass-by → 0.5 envelope."""
    out = [
        _kf(0.0, -1.0, 0.0, 0.5, 0.05),
        _kf(0.5, 0.0, 0.0, 0.5, 0.99),
        _kf(1.5, 1.0, 0.0, 0.5, 0.05),
    ]
    r = rule_based_judge(LATERAL, out)
    assert r.envelope_coherence == 0.5

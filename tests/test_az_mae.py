"""Tests for ``eval.az_mae`` — Phase 5b §2 az MAE benchmark.

Pure-python, offline. Verifies identity, wrap-aware angular distance,
multi-source pairing, time-overlap handling, v0/v1 shape acceptance, and
aggregate skip-and-count semantics.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from eval.az_mae import AggregateMAE, aggregate_az_mae, pairwise_az_mae


def _kfs(*az_t: tuple[float, float]) -> list[dict]:
    """Build a keyframe list at constant el/dist/gain from (az, t) pairs."""
    return [
        {"t": t, "az": az, "el": 0.0, "dist": 0.5, "gain": 0.5}
        for az, t in az_t
    ]


def _src(label: str, kfs: list[dict]) -> dict:
    return {"label": label, "keyframes": kfs}


# --- pairwise basics ---------------------------------------------------------


def test_identical_outputs_yield_zero():
    a = [_src("x", _kfs((-0.5, 0.0), (0.5, 4.0)))]
    b = [_src("x", _kfs((-0.5, 0.0), (0.5, 4.0)))]
    assert pairwise_az_mae(a, b) == pytest.approx(0.0, abs=1e-9)


def test_constant_offset_pi_over_2():
    a = [_src("x", _kfs((0.0, 0.0), (0.0, 4.0)))]
    b = [_src("x", _kfs((math.pi / 2, 0.0), (math.pi / 2, 4.0)))]
    assert pairwise_az_mae(a, b) == pytest.approx(math.pi / 2, abs=1e-9)


def test_constant_offset_pi_is_max():
    """Two angles π apart sit at the boundary; |wrap_to_pi(π)| == π."""
    a = [_src("x", _kfs((0.0, 0.0), (0.0, 2.0)))]
    b = [_src("x", _kfs((math.pi, 0.0), (math.pi, 2.0)))]
    assert pairwise_az_mae(a, b) == pytest.approx(math.pi, abs=1e-9)


def test_wrap_around_uses_short_arc():
    """π-ε vs -π+ε should be 2ε, not 2π-2ε — verifies wrap-aware distance."""
    eps = 0.01
    a = [_src("x", _kfs((math.pi - eps, 0.0), (math.pi - eps, 2.0)))]
    b = [_src("x", _kfs((-math.pi + eps, 0.0), (-math.pi + eps, 2.0)))]
    assert pairwise_az_mae(a, b) == pytest.approx(2 * eps, abs=1e-9)


# --- shape acceptance --------------------------------------------------------


def test_v0_plain_keyframe_list_shape():
    a = _kfs((0.0, 0.0), (1.0, 4.0))
    b = _kfs((0.0, 0.0), (1.0, 4.0))
    assert pairwise_az_mae(a, b) == pytest.approx(0.0, abs=1e-9)


def test_v1_sources_dict_shape():
    a = {"sources": [_src("x", _kfs((0.0, 0.0), (1.0, 4.0)))]}
    b = {"sources": [_src("x", _kfs((0.0, 0.0), (1.0, 4.0)))]}
    assert pairwise_az_mae(a, b) == pytest.approx(0.0, abs=1e-9)


def test_keyframes_dict_shape():
    a = {"keyframes": _kfs((0.5, 0.0), (0.5, 2.0))}
    b = {"keyframes": _kfs((0.5, 0.0), (0.5, 2.0))}
    assert pairwise_az_mae(a, b) == pytest.approx(0.0, abs=1e-9)


def test_empty_outputs_return_nan():
    assert math.isnan(pairwise_az_mae([], [_src("x", _kfs((0.0, 0.0), (0.0, 1.0)))]))
    assert math.isnan(pairwise_az_mae({}, {}))
    assert math.isnan(pairwise_az_mae([], []))


# --- multi-source ------------------------------------------------------------


def test_multi_source_averages_per_source():
    a = [
        _src("a1", _kfs((0.0, 0.0), (0.0, 2.0))),
        _src("a2", _kfs((0.0, 0.0), (0.0, 2.0))),
    ]
    # Source 0 differs by π/2 throughout; source 1 differs by 0 throughout.
    # Per-source MAEs are π/2 and 0; their mean is π/4.
    b = [
        _src("b1", _kfs((math.pi / 2, 0.0), (math.pi / 2, 2.0))),
        _src("b2", _kfs((0.0, 0.0), (0.0, 2.0))),
    ]
    assert pairwise_az_mae(a, b) == pytest.approx(math.pi / 4, abs=1e-9)


def test_extra_sources_on_one_side_are_ignored():
    a = [_src("a1", _kfs((0.0, 0.0), (0.0, 2.0)))]
    b = [
        _src("b1", _kfs((0.0, 0.0), (0.0, 2.0))),
        _src("b2", _kfs((math.pi, 0.0), (math.pi, 2.0))),
    ]
    # Only the first pair contributes; trailing source is ignored.
    assert pairwise_az_mae(a, b) == pytest.approx(0.0, abs=1e-9)


# --- time overlap ------------------------------------------------------------


def test_non_overlapping_time_returns_nan():
    a = [_src("x", _kfs((0.0, 0.0), (0.0, 2.0)))]
    b = [_src("x", _kfs((0.0, 5.0), (0.0, 7.0)))]
    assert math.isnan(pairwise_az_mae(a, b))


def test_partial_overlap_uses_only_overlapping_segment():
    # a runs [0, 4], b runs [2, 6]; overlap is [2, 4].
    # Inside overlap: a's az at t=3 is interpolated to 0.5;
    # b is constant 1.0; mean abs diff over overlap should match.
    a = [_src("x", _kfs((0.0, 0.0), (1.0, 4.0)))]
    b = [_src("x", _kfs((1.0, 2.0), (1.0, 6.0)))]
    mae = pairwise_az_mae(a, b)
    assert math.isfinite(mae)
    # On [2, 4] az_a goes 0.5 → 1.0 linearly; az_b is constant 1.0.
    # Mean |a-b| = mean of (0.5..0.0) = 0.25 in radians.
    assert mae == pytest.approx(0.25, abs=0.01)


def test_single_keyframe_outputs_compared_at_shared_point():
    a = [_src("x", [{"t": 1.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.5}])]
    b = [_src("x", [{"t": 1.0, "az": 0.5, "el": 0.0, "dist": 0.5, "gain": 0.5}])]
    assert pairwise_az_mae(a, b) == pytest.approx(0.5, abs=1e-9)


def test_single_keyframe_at_different_times_returns_nan():
    a = [_src("x", [{"t": 1.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.5}])]
    b = [_src("x", [{"t": 5.0, "az": 0.0, "el": 0.0, "dist": 0.5, "gain": 0.5}])]
    assert math.isnan(pairwise_az_mae(a, b))


# --- aggregate ---------------------------------------------------------------


def test_aggregate_skips_nan_pairs_and_counts():
    a_list = [
        [_src("x", _kfs((0.0, 0.0), (0.0, 2.0)))],          # pair 0: identical → 0
        [_src("x", _kfs((0.0, 0.0), (math.pi / 2, 2.0)))],   # pair 1: linear → ~π/4
        [],                                                  # pair 2: skipped (empty)
    ]
    b_list = [
        [_src("x", _kfs((0.0, 0.0), (0.0, 2.0)))],
        [_src("x", _kfs((0.0, 0.0), (0.0, 2.0)))],
        [_src("x", _kfs((0.0, 0.0), (0.0, 2.0)))],
    ]
    agg = aggregate_az_mae(a_list, b_list)
    assert isinstance(agg, AggregateMAE)
    assert agg.n == 3
    assert agg.n_skipped == 1
    assert math.isfinite(agg.mean_mae)
    assert math.isfinite(agg.median_mae)
    assert agg.max_mae >= agg.median_mae
    assert agg.p95_mae >= agg.median_mae


def test_aggregate_all_skipped_returns_nan_stats():
    a_list = [[]]
    b_list = [[]]
    agg = aggregate_az_mae(a_list, b_list)
    assert agg.n == 1
    assert agg.n_skipped == 1
    assert math.isnan(agg.mean_mae)
    assert math.isnan(agg.median_mae)


def test_aggregate_length_mismatch_raises():
    with pytest.raises(ValueError):
        aggregate_az_mae([[]], [[], []])


def test_aggregate_identical_lists_have_zero_mae():
    one = [_src("x", _kfs((0.0, 0.0), (1.0, 4.0)))]
    a_list = [one, one, one]
    b_list = [one, one, one]
    agg = aggregate_az_mae(a_list, b_list)
    assert agg.n == 3
    assert agg.n_skipped == 0
    assert agg.mean_mae == pytest.approx(0.0, abs=1e-9)
    assert agg.max_mae == pytest.approx(0.0, abs=1e-9)


def test_aggregate_p95_is_at_or_above_mean():
    np.random.seed(0)
    pairs_a, pairs_b = [], []
    for offset in [0.1, 0.2, 0.3, 0.4, 0.5]:
        pairs_a.append([_src("x", _kfs((0.0, 0.0), (0.0, 2.0)))])
        pairs_b.append([_src("x", _kfs((offset, 0.0), (offset, 2.0)))])
    agg = aggregate_az_mae(pairs_a, pairs_b)
    assert agg.p95_mae >= agg.mean_mae
    assert agg.max_mae >= agg.p95_mae


# --- wrap behavior over a full traversal ------------------------------------


def test_traversal_through_pi_does_not_explode():
    """A traj that walks az from π-ε to -π+ε should be a small MAE."""
    eps = 0.05
    a = [_src("x", _kfs((math.pi - eps, 0.0), (math.pi - eps, 2.0)))]
    # b walks the long way (−π+ε constant) — wrap-aware diff should be 2·eps.
    b = [_src("x", _kfs((-math.pi + eps, 0.0), (-math.pi + eps, 2.0)))]
    mae = pairwise_az_mae(a, b)
    assert mae == pytest.approx(2 * eps, abs=1e-9)
    # Sanity: a backend that mistakenly used naive mod-2π distance would
    # report ~2π-2ε ≈ 6.18 here. Lock the upper bound well below that.
    assert mae < 0.2

"""Phase 5b §2 — pairwise / aggregate az MAE benchmark.

Computes the metric the Phase 5b acceptance criterion is written against:
"held-out aggregate az MAE within 1.5× of ``ClaudeBackend``'s aggregate az MAE
on the same OOD slice." Two backend outputs (or two snapshots of the same
backend) are densified via ``claude_text2traj.dsp.densify`` and compared on a
shared time grid. Angular distance is wrap-aware so a step from ``π-ε`` to
``-π+ε`` is reported as ``2·ε`` (not ``2π-2ε``).

Sources are paired by position: ``output_a.sources[i]`` with
``output_b.sources[i]``; per-source MAEs are averaged. Cross-prompt source-
label matching is *not* attempted in v0 — same prompt should produce the same
source order, and a label-matching layer can be slotted later under the same
public surface.

Public API
----------
``pairwise_az_mae(output_a, output_b, *, fps=30.0) -> float``
``aggregate_az_mae(outputs_a, outputs_b, *, fps=30.0) -> AggregateMAE``
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from claude_text2traj.dsp.densify import densify
from claude_text2traj.dsp.unwrap import wrap_to_pi


@dataclass
class AggregateMAE:
    n: int
    n_skipped: int
    mean_mae: float
    median_mae: float
    p95_mae: float
    max_mae: float


def _to_keyframe_lists(output: Any) -> list[list[dict]]:
    """Normalize output to a list of per-source keyframe lists.

    Recognises the same four shapes as ``eval.judge._extract_keyframe_lists``:
      - v0 plain ``list[dict]`` of keyframes
      - v1 ``list[dict]`` of ``{label, keyframes}`` source dicts
      - ``{"sources": [...]}`` raw payload
      - ``{"keyframes": [...]}`` raw payload
    """
    if isinstance(output, dict):
        if isinstance(output.get("sources"), list):
            return [
                src["keyframes"]
                for src in output["sources"]
                if isinstance(src, dict) and isinstance(src.get("keyframes"), list)
            ]
        if isinstance(output.get("keyframes"), list):
            return [output["keyframes"]]
        return []
    if isinstance(output, list):
        if not output:
            return []
        first = output[0]
        if isinstance(first, dict) and "keyframes" in first and "label" in first:
            return [
                src["keyframes"]
                for src in output
                if isinstance(src, dict) and isinstance(src.get("keyframes"), list)
            ]
        return [output]
    return []


def _angular_abs_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-element ``|angle_a - angle_b|`` wrapped into ``[0, π]``."""
    return np.abs(wrap_to_pi(a - b))


def _sample_az(keyframes: list[dict], t: np.ndarray, *, fps: float) -> np.ndarray:
    """Densify ``keyframes`` and read az at the given times.

    Outside the densified range numpy.interp clamps to the nearest endpoint,
    which is the desired behavior here — extending the trajectory past its
    last keyframe with a constant tail.
    """
    dense = densify(keyframes, fps=fps)
    t_kf = dense["t"]
    az_kf = dense["az"]
    if len(t_kf) == 1:
        return np.full_like(t, az_kf[0], dtype=float)
    return np.interp(t, t_kf, az_kf)


def pairwise_az_mae(
    output_a: Any,
    output_b: Any,
    *,
    fps: float = 30.0,
) -> float:
    """Mean absolute angular distance between two outputs on a shared grid.

    Returns ``nan`` when no comparable source can be found, or when the two
    outputs share no overlapping time interval. Otherwise the per-source MAEs
    are averaged into a single float. Sources are paired by position; the
    surplus from the longer side is ignored (no penalty / no bonus).
    """
    sources_a = _to_keyframe_lists(output_a)
    sources_b = _to_keyframe_lists(output_b)
    if not sources_a or not sources_b:
        return math.nan

    n_pairs = min(len(sources_a), len(sources_b))
    per_source_mae: list[float] = []

    for kfs_a, kfs_b in zip(sources_a[:n_pairs], sources_b[:n_pairs]):
        try:
            dense_a = densify(kfs_a, fps=fps)
            dense_b = densify(kfs_b, fps=fps)
        except Exception:  # noqa: BLE001 — malformed keyframes → skip pair
            continue

        t_a, t_b = dense_a["t"], dense_b["t"]
        t_start = max(float(t_a[0]), float(t_b[0]))
        t_end = min(float(t_a[-1]), float(t_b[-1]))
        if t_end < t_start:
            continue

        n = max(int(round((t_end - t_start) * fps)) + 1, 1)
        t = np.linspace(t_start, t_end, n) if n > 1 else np.array([t_start])
        az_a = _sample_az(kfs_a, t, fps=fps)
        az_b = _sample_az(kfs_b, t, fps=fps)
        per_source_mae.append(float(np.mean(_angular_abs_diff(az_a, az_b))))

    if not per_source_mae:
        return math.nan
    return float(np.mean(per_source_mae))


def aggregate_az_mae(
    outputs_a: list[Any],
    outputs_b: list[Any],
    *,
    fps: float = 30.0,
) -> AggregateMAE:
    """Pairwise MAE statistics over two parallel output lists.

    ``outputs_a[i]`` is paired with ``outputs_b[i]``. Pairs whose pairwise MAE
    is ``nan`` (no overlap, empty output, malformed keyframes) are skipped
    and counted in ``n_skipped``. ``mean_mae`` etc. are computed only over
    non-skipped pairs.
    """
    if len(outputs_a) != len(outputs_b):
        raise ValueError(
            f"outputs_a and outputs_b must have equal length "
            f"(got {len(outputs_a)} vs {len(outputs_b)})"
        )
    maes: list[float] = []
    n_skip = 0
    for a, b in zip(outputs_a, outputs_b):
        m = pairwise_az_mae(a, b, fps=fps)
        if math.isnan(m):
            n_skip += 1
        else:
            maes.append(m)
    if not maes:
        return AggregateMAE(
            n=len(outputs_a), n_skipped=n_skip,
            mean_mae=math.nan, median_mae=math.nan,
            p95_mae=math.nan, max_mae=math.nan,
        )
    arr = np.array(maes, dtype=float)
    return AggregateMAE(
        n=len(outputs_a),
        n_skipped=n_skip,
        mean_mae=float(np.mean(arr)),
        median_mae=float(np.median(arr)),
        p95_mae=float(np.percentile(arr, 95)),
        max_mae=float(np.max(arr)),
    )


__all__ = [
    "AggregateMAE",
    "pairwise_az_mae",
    "aggregate_az_mae",
]

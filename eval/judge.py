"""Rule-based judge for Phase 5a OOD eval.

Scores a model output (keyframe list, or ``{"sources": [...]}``) on five
criteria against a fixture entry's expectations:

  1. structural_validity — t monotonic, finite values, ranges in spec
  2. count_in_band       — len(keyframes) within [min, max] (graceful ±1)
  3. direction_coherence — direction hint matches the actual envelope
  4. dynamic_range       — trajectory moves enough; static stays put
  5. envelope_coherence  — gain envelope tracks the direction hint

Each criterion contributes [0.0, 2.0]. Total ∈ [0.0, 10.0]. If
``structural_validity == 0`` the rest of the score is forced to 0 (gate).

For ``sources`` payloads the judge scores every source against the same
expectations and averages — multi-source prompts in Phase 1 share one
fixture entry; per-source labels are not yet checked here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# Acceptable per-keyframe ranges. Mirrors v0 schema/validate semantics.
_AZ_LIMIT = math.pi + 1e-6
_EL_LIMIT = math.pi / 2 + 1e-6
_DIST_LIMIT = 1.0 + 1e-9
_GAIN_LIMIT = 1.0 + 1e-9


@dataclass
class JudgeResult:
    total: float
    structural_validity: float
    count_in_band: float
    direction_coherence: float
    dynamic_range: float
    envelope_coherence: float
    notes: list[str] = field(default_factory=list)

    def passed(self, threshold: float = 6.0) -> bool:
        return self.total >= threshold


def _is_finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _extract_keyframe_lists(output: Any) -> list[list[dict]]:
    """Normalize backend output to a list of per-source keyframe lists.

    Recognised shapes:
      1. ``list[dict]`` with ``t/az/el/dist/gain`` keys      — v0 ``text_to_traj`` return
      2. ``list[dict]`` with ``label`` + ``keyframes`` keys  — v1 ``text_to_sources`` return
      3. ``{"sources": [...]}``                              — Phase 1 raw payload
      4. ``{"keyframes": [...]}``                            — defensive (raw v0 schema)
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
            return [output]  # let structural validity flag emptiness
        # Disambiguate: list-of-source-dicts vs list-of-keyframe-dicts.
        first = output[0]
        if isinstance(first, dict) and "keyframes" in first and "label" in first:
            return [
                src["keyframes"]
                for src in output
                if isinstance(src, dict) and isinstance(src.get("keyframes"), list)
            ]
        return [output]
    return []


def _structural_validity(kfs: list[dict]) -> tuple[float, list[str]]:
    notes: list[str] = []
    if not isinstance(kfs, list) or not kfs:
        return 0.0, ["empty or non-list keyframes"]
    last_t = -math.inf
    for i, kf in enumerate(kfs):
        if not isinstance(kf, dict):
            return 0.0, [f"kf[{i}] not a dict"]
        for key in ("t", "az", "el", "dist", "gain"):
            if key not in kf:
                return 0.0, [f"kf[{i}] missing {key!r}"]
            if not _is_finite(kf[key]):
                return 0.0, [f"kf[{i}].{key} not finite"]
        t = float(kf["t"])
        if t < last_t - 1e-9:
            return 0.0, [f"kf[{i}].t not monotonic ({t} < {last_t})"]
        last_t = t
        if t < -1e-9:
            return 0.0, [f"kf[{i}].t negative ({t})"]
        if abs(float(kf["az"])) > _AZ_LIMIT:
            return 0.0, [f"kf[{i}].az out of [-π, π]"]
        if abs(float(kf["el"])) > _EL_LIMIT:
            return 0.0, [f"kf[{i}].el out of [-π/2, π/2]"]
        d = float(kf["dist"])
        if d < -1e-9 or d > _DIST_LIMIT:
            return 0.0, [f"kf[{i}].dist out of [0,1]"]
        g = float(kf["gain"])
        if g < -1e-9 or g > _GAIN_LIMIT:
            return 0.0, [f"kf[{i}].gain out of [0,1]"]
    # Consecutive az-jump check: large jumps indicate wrap confusion.
    az_values = [float(kf["az"]) for kf in kfs]
    for i in range(len(az_values) - 1):
        jump = abs(az_values[i + 1] - az_values[i])
        if jump > math.pi + 1e-6:
            return 0.0, [f"kf[{i}→{i+1}] az jump > π (likely wrap confusion)"]
    return 2.0, notes


def _count_in_band(n: int, mn: int, mx: int) -> float:
    """Graceful: full credit inside [mn, mx]; half credit at ±1; zero beyond."""
    if mn <= n <= mx:
        return 2.0
    if n == mn - 1 or n == mx + 1:
        return 1.0
    return 0.0


def _direction_coherence(kfs: list[dict], expected_mode: str, direction: str) -> float:
    """Score how well the trajectory's spatial envelope matches ``direction``.

    For approaching/receding we use *peak-based* deltas (closest-point or
    loudest-point vs. start) so prompts like "thunder rolls in, breaks overhead,
    then fades" — which start far, peak nearby, end far again — are not
    misclassified as zero-direction by the naïve start-vs-end comparison.
    """
    if expected_mode == "static":
        # static direction-hint is "none". Reward "didn't wander far": single
        # keyframe with bounded values ≠ trivial count gate (count_in_band
        # already rewards len==1; this rewards being structurally believable).
        if len(kfs) != 1:
            return 0.0
        kf = kfs[0]
        # Penalize improbable static placements: dist == 1.0 (silent-far) and
        # az ~ ±π are usually generation glitches, not honest "static".
        if abs(float(kf["az"])) > math.pi - 0.01:
            return 1.0
        return 2.0
    if not kfs or len(kfs) < 2:
        return 0.0
    az = [float(k["az"]) for k in kfs]
    el = [float(k["el"]) for k in kfs]
    dist = [float(k["dist"]) for k in kfs]
    gain = [float(k["gain"]) for k in kfs]
    az_span = max(az) - min(az)
    el_span = max(el) - min(el)

    if direction == "approaching":
        # closest dist < start, peak gain > start. Captures "approach-then-fade".
        dist_min = min(dist)
        gain_max = max(gain)
        score = 0.0
        if dist_min < dist[0] - 0.1:
            score += 1.0
        if gain_max > gain[0] + 0.05:
            score += 1.0
        return score
    if direction == "receding":
        # max dist > start, min gain < start. Captures "linger-then-recede".
        dist_max = max(dist)
        gain_min = min(gain)
        score = 0.0
        if dist_max > dist[0] + 0.1:
            score += 1.0
        if gain_min < gain[0] - 0.05:
            score += 1.0
        return score
    if direction == "lateral":
        # Lateral motion can be horizontal (az span) or vertical-arc (el span,
        # e.g. "circling overhead", "drifting from the heavens"). Take the
        # larger of the two on a comparable scale; el is half-range, so 2× it.
        span = max(az_span, 2.0 * el_span)
        if span > 0.5:
            return 2.0
        if span > 0.2:
            return 1.0
        return 0.0
    return 0.0


def _dynamic_range(kfs: list[dict], expected_mode: str) -> float:
    if expected_mode == "static":
        if len(kfs) != 1:
            return 0.0
        return 2.0
    if len(kfs) < 2:
        return 0.0
    az = [float(k["az"]) for k in kfs]
    el = [float(k["el"]) for k in kfs]
    dist = [float(k["dist"]) for k in kfs]
    az_span = max(az) - min(az)
    el_span = max(el) - min(el)
    dist_span = max(dist) - min(dist)
    if az_span > 0.3 or el_span > 0.15 or dist_span > 0.15:
        return 2.0
    if az_span > 0.1 or el_span > 0.05 or dist_span > 0.05:
        return 1.0
    return 0.0


def _envelope_coherence(kfs: list[dict], expected_mode: str, direction: str) -> float:
    if expected_mode == "static":
        if len(kfs) != 1:
            return 0.0
        return 2.0
    if len(kfs) < 2:
        return 0.0
    gain = [float(k["gain"]) for k in kfs]
    if direction in ("approaching", "receding"):
        diffs = [gain[i + 1] - gain[i] for i in range(len(gain) - 1)]
        sign = 1 if direction == "approaching" else -1
        consistent = sum(1 for d in diffs if (d * sign) >= -0.02)
        return 2.0 * consistent / len(diffs)
    if direction == "lateral":
        # A lateral pass-by usually has a soft volume bump (closer at peak), and
        # rarely contains hard cliffs. Reward gentle variation; penalize both
        # the dead-flat and the wildly-jumpy ends of the spectrum.
        diffs = [gain[i + 1] - gain[i] for i in range(len(gain) - 1)]
        gain_span = max(gain) - min(gain)
        max_jump = max((abs(d) for d in diffs), default=0.0)
        if max_jump > 0.7:
            return 0.5  # cliff
        if 0.05 <= gain_span <= 0.5:
            return 2.0  # natural pass-by envelope
        if gain_span < 0.05:
            return 1.0  # flat — not wrong, but uninformative
        return 1.0       # 0.5 < span ≤ 0.7: large but not cliff
    return 0.0


def rule_based_judge(prompt_meta: dict, output: Any) -> JudgeResult:
    """Score ``output`` against the expectations encoded in ``prompt_meta``.

    Parameters
    ----------
    prompt_meta : dict
        Fixture entry — must have ``expected_mode``, ``direction``,
        ``min_keyframes``, ``max_keyframes``.
    output : list[dict] | dict
        Either a v0 keyframe list, or a Phase-1 ``{"sources": [...]}`` payload.

    Returns
    -------
    JudgeResult — total score 0–10 plus per-criterion breakdown.
    """
    expected_mode = prompt_meta["expected_mode"]
    direction = prompt_meta["direction"]
    mn = int(prompt_meta["min_keyframes"])
    mx = int(prompt_meta["max_keyframes"])

    kfs_lists = _extract_keyframe_lists(output)
    if not kfs_lists:
        return JudgeResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ["unrecognised output shape"])

    per_source: list[JudgeResult] = []
    for kfs in kfs_lists:
        sv, notes = _structural_validity(kfs)
        if sv == 0.0:
            per_source.append(JudgeResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, notes))
            continue
        cb = _count_in_band(len(kfs), mn, mx)
        dc = _direction_coherence(kfs, expected_mode, direction)
        dr = _dynamic_range(kfs, expected_mode)
        ec = _envelope_coherence(kfs, expected_mode, direction)
        total = sv + cb + dc + dr + ec
        per_source.append(JudgeResult(total, sv, cb, dc, dr, ec, []))

    # Aggregate (mean) across sources.
    n = len(per_source)
    avg = lambda key: sum(getattr(r, key) for r in per_source) / n  # noqa: E731
    return JudgeResult(
        total=avg("total"),
        structural_validity=avg("structural_validity"),
        count_in_band=avg("count_in_band"),
        direction_coherence=avg("direction_coherence"),
        dynamic_range=avg("dynamic_range"),
        envelope_coherence=avg("envelope_coherence"),
        notes=[note for r in per_source for note in r.notes],
    )

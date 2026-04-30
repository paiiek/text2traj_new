"""Phase 5b prep — deterministic prompt-expansion for dataset synthesis.

Pure-python, no API calls, no external deps. Multiplies each OOD seed by a
caller-controlled ``factor`` via a templated paraphrase grid, preserving the
seed's ``direction`` / ``expected_mode`` / ``min_keyframes`` / ``max_keyframes``
metadata so downstream judges (rule-based and LLM) keep working unchanged.

Why deterministic templates instead of LLM-paraphrase?
  - The first round of distillation training data needs to be cheaply
    reproducible across runs (same seed file → same expanded prompts).
  - The expanded prompts are *not* the only diversity source — the LLM
    generator (ClaudeBackend) still varies its sampled output per call.
  - Live LLM-paraphrase can be layered later under the same public API
    without changing call sites.

The Korean-English code-switched (``kr_en``) seeds get Korean filler
templates; other seeds get English filler templates. Preserves the
project's prompt-surface invariants (``_PROMPT_VERSION`` and tool-def
schemas in ``backends/claude.py`` are not touched).

Public surface
--------------
``expand_seed(seed, *, factor)``
    Return ``[seed.v0, seed.v1, ..., seed.v{factor}]`` — the original plus
    ``factor`` deterministic variants. New ``id`` is ``"<orig_id>.v{n}"``.

``expand_seeds(seeds, *, factor)``
    Flat-map ``expand_seed`` over a fixture list.

``available_factor(seed)``
    Maximum non-identity variants a seed can produce (``factor`` upper bound).
"""
from __future__ import annotations

from typing import Any

# Axis definitions. Each entry is (prefix, suffix). Index 0 is identity
# and is reserved as the original prompt — variants are taken from
# ``[1, factor]`` of the cartesian product order below.

_ENGLISH_PREFIXES: tuple[str, ...] = (
    "",
    "I hear ",
    "I can hear ",
    "Listen: ",
    "Imagine ",
)

_ENGLISH_SUFFIXES: tuple[str, ...] = (
    "",
    " in the listening room.",
    " around me.",
)

_KOREAN_PREFIXES: tuple[str, ...] = (
    "",
    "들리는 건 ",
    "지금 ",
    "이제 ",
)

_KOREAN_SUFFIXES: tuple[str, ...] = (
    "",
    " 들린다.",
    " 들려요.",
)


def _axes_for(seed: dict[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if seed.get("category") == "kr_en":
        return _KOREAN_PREFIXES, _KOREAN_SUFFIXES
    return _ENGLISH_PREFIXES, _ENGLISH_SUFFIXES


def _grid(seed: dict[str, Any]) -> list[tuple[str, str]]:
    """Cartesian-ordered (prefix, suffix) grid for a seed.

    Index 0 is always the identity ``("", "")``. Subsequent indices walk
    suffix-fastest, prefix-slowest for stable variant enumeration:
        v0 = ("",  "")
        v1 = ("",  s1)
        v2 = ("",  s2)
        v3 = (p1, "")
        v4 = (p1, s1)
        ...
    """
    prefixes, suffixes = _axes_for(seed)
    return [(p, s) for p in prefixes for s in suffixes]


def available_factor(seed: dict[str, Any]) -> int:
    """Max non-identity variants ``expand_seed`` can produce for this seed."""
    return len(_grid(seed)) - 1


def _apply(prefix: str, base: str, suffix: str) -> str:
    """Concatenate, lowercasing the head if a non-empty prefix is added.

    Avoids "Listen: A whisper..." → keeps "Listen: a whisper..." which reads
    more natural and matches the lowercase-leading style of the original
    seeds. Pure-text transform — no normalization beyond first-letter case.
    """
    if not prefix:
        return base + suffix
    head = base[:1].lower() + base[1:] if base[:1].isupper() else base
    return prefix + head + suffix


def expand_seed(seed: dict[str, Any], *, factor: int) -> list[dict[str, Any]]:
    """Return ``[v0, v1, ..., v{factor}]``: original + ``factor`` variants.

    Each variant copies all metadata from the original except ``id``, which
    is suffixed with ``.v{n}``. ``factor`` must be ``0..available_factor(seed)``;
    raises ``ValueError`` outside that range.
    """
    if not isinstance(seed, dict) or "id" not in seed or "text" not in seed:
        raise ValueError("seed must be a dict with 'id' and 'text' keys")
    grid = _grid(seed)
    max_factor = len(grid) - 1
    if factor < 0 or factor > max_factor:
        raise ValueError(
            f"factor={factor} out of range [0, {max_factor}] for seed {seed['id']!r}"
        )

    base_text = seed["text"]
    out: list[dict[str, Any]] = []
    for n, (prefix, suffix) in enumerate(grid[: factor + 1]):
        variant = dict(seed)
        variant["id"] = f"{seed['id']}.v{n}"
        variant["text"] = _apply(prefix, base_text, suffix)
        variant["_synth_axis"] = n
        out.append(variant)
    return out


def expand_seeds(
    seeds: list[dict[str, Any]], *, factor: int
) -> list[dict[str, Any]]:
    """Flat-map ``expand_seed`` over a list of fixture entries.

    Each input seed contributes ``1 + factor`` entries (the original under
    ``.v0`` plus ``factor`` paraphrases). Order is preserved per seed, then
    by axis index. ``factor`` is clamped per-seed so that seeds with smaller
    grids (none currently, but defensive) cannot raise mid-iteration.
    """
    out: list[dict[str, Any]] = []
    for s in seeds:
        eff = min(factor, available_factor(s))
        out.extend(expand_seed(s, factor=eff))
    return out


__all__ = [
    "expand_seed",
    "expand_seeds",
    "available_factor",
]

"""Tests for ``eval.synth`` — Phase 5b prompt-expansion module.

Pure-python, offline. Verifies:
  - factor=0 returns the original (one entry, ``.v0`` id, text unchanged
    semantically up to lower-cased head if a non-empty prefix were applied)
  - factor=K returns K+1 entries, all with unique IDs, metadata preserved
  - English vs Korean axis routing by ``category == "kr_en"``
  - Determinism across calls
  - ValueError outside [0, available_factor]
  - Cartesian grid ordering is suffix-fastest (locks the public order)
"""
from __future__ import annotations

import json
import pathlib

import pytest

from eval.synth import available_factor, expand_seed, expand_seeds


@pytest.fixture(scope="module")
def fixture_seeds() -> list[dict]:
    p = pathlib.Path(__file__).parent / "fixtures" / "ood_prompts.json"
    return json.loads(p.read_text())


@pytest.fixture
def english_seed() -> dict:
    return {
        "id": "ood-meta-test",
        "category": "metaphor",
        "text": "A whisper crawls along the wall.",
        "expected_mode": "trajectory",
        "direction": "lateral",
        "min_keyframes": 2,
        "max_keyframes": 6,
    }


@pytest.fixture
def korean_seed() -> dict:
    return {
        "id": "ood-kren-test",
        "category": "kr_en",
        "text": "왼쪽에서 오른쪽으로 차가 지나간다",
        "expected_mode": "trajectory",
        "direction": "lateral",
        "min_keyframes": 2,
        "max_keyframes": 6,
    }


def test_factor_zero_returns_only_original(english_seed):
    out = expand_seed(english_seed, factor=0)
    assert len(out) == 1
    assert out[0]["id"] == "ood-meta-test.v0"
    assert out[0]["text"] == english_seed["text"]
    assert out[0]["_synth_axis"] == 0


def test_factor_k_returns_k_plus_one(english_seed):
    out = expand_seed(english_seed, factor=5)
    assert len(out) == 6
    ids = [v["id"] for v in out]
    assert ids == [f"ood-meta-test.v{n}" for n in range(6)]


def test_metadata_preserved(english_seed):
    out = expand_seed(english_seed, factor=4)
    for v in out:
        assert v["category"] == english_seed["category"]
        assert v["expected_mode"] == english_seed["expected_mode"]
        assert v["direction"] == english_seed["direction"]
        assert v["min_keyframes"] == english_seed["min_keyframes"]
        assert v["max_keyframes"] == english_seed["max_keyframes"]


def test_unique_ids(english_seed):
    out = expand_seed(english_seed, factor=available_factor(english_seed))
    ids = [v["id"] for v in out]
    assert len(set(ids)) == len(ids)


def test_unique_texts_for_distinct_axes(english_seed):
    out = expand_seed(english_seed, factor=available_factor(english_seed))
    texts = {v["text"] for v in out}
    # All grid points produce different rendered text for this seed.
    assert len(texts) == len(out)


def test_determinism(english_seed):
    a = expand_seed(english_seed, factor=4)
    b = expand_seed(english_seed, factor=4)
    assert a == b


def test_grid_order_is_suffix_fastest(english_seed):
    # Locks the public ordering: v0=("",""), v1=("",s1), v2=("",s2),
    # v3=(p1,""), v4=(p1,s1), v5=(p1,s2), ...
    out = expand_seed(english_seed, factor=5)
    base = english_seed["text"]
    assert out[0]["text"] == base
    # v1, v2 share the empty prefix; v3..v5 share the first non-empty prefix.
    # Easiest invariant: v1.text starts the same as v0.text (no prefix added).
    assert out[1]["text"].startswith(base)
    # v3 must have a non-empty prefix (head lower-cased version of base).
    assert not out[3]["text"].startswith(base)


def test_korean_uses_korean_axes(korean_seed):
    out = expand_seed(korean_seed, factor=3)
    base = korean_seed["text"]
    # Originals + variants must remain Korean — no English filler should
    # appear in any kr_en variant.
    for v in out:
        assert "I hear" not in v["text"]
        assert "Listen:" not in v["text"]
        assert "listening room" not in v["text"]
    # At least one variant should differ from the base (factor>0 chooses
    # axis indices > 0).
    assert any(v["text"] != base for v in out[1:])


def test_korean_text_uses_korean_filler(korean_seed):
    out = expand_seed(korean_seed, factor=available_factor(korean_seed))
    # At least one variant must contain a known Korean suffix marker.
    assert any("들린다" in v["text"] or "들려요" in v["text"] for v in out)


def test_english_seed_does_not_use_korean_filler(english_seed):
    out = expand_seed(english_seed, factor=available_factor(english_seed))
    for v in out:
        assert "들린다" not in v["text"]
        assert "들려요" not in v["text"]


def test_factor_out_of_range_raises(english_seed):
    with pytest.raises(ValueError):
        expand_seed(english_seed, factor=-1)
    with pytest.raises(ValueError):
        expand_seed(english_seed, factor=available_factor(english_seed) + 1)


def test_invalid_seed_shape_raises():
    with pytest.raises(ValueError):
        expand_seed({"text": "no id"}, factor=1)
    with pytest.raises(ValueError):
        expand_seed({"id": "x"}, factor=1)
    with pytest.raises(ValueError):
        expand_seed("not a dict", factor=1)


def test_available_factor_is_consistent(english_seed, korean_seed):
    en = available_factor(english_seed)
    kr = available_factor(korean_seed)
    # Both must allow at least one paraphrase variant.
    assert en >= 1
    assert kr >= 1
    # English grid is at least as wide as Korean by current design
    # (5 prefixes × 3 suffixes = 15 vs 4 × 3 = 12).
    assert en >= kr


def test_expand_seeds_flat_maps(english_seed, korean_seed):
    seeds = [english_seed, korean_seed]
    out = expand_seeds(seeds, factor=2)
    # Each contributes (1 + factor) = 3 entries → 6 total.
    assert len(out) == 6
    # Order: english first (3), then korean (3)
    assert out[0]["id"].startswith("ood-meta-test.")
    assert out[3]["id"].startswith("ood-kren-test.")


def test_expand_seeds_clamps_per_seed_factor(english_seed):
    # Asking for an oversized factor must clamp instead of raising mid-iteration.
    seeds = [english_seed]
    out = expand_seeds(seeds, factor=10_000)
    expected = 1 + available_factor(english_seed)
    assert len(out) == expected


def test_expand_full_fixture_does_not_raise(fixture_seeds):
    # Smoke: full real fixture survives factor=2 expansion without error
    # and metadata stays intact.
    out = expand_seeds(fixture_seeds, factor=2)
    assert len(out) == len(fixture_seeds) * 3
    # Every variant carries the four expected_mode-related fields.
    for v in out:
        assert "expected_mode" in v
        assert "direction" in v
        assert "min_keyframes" in v
        assert "max_keyframes" in v


def test_expanded_ids_globally_unique(fixture_seeds):
    out = expand_seeds(fixture_seeds, factor=2)
    ids = [v["id"] for v in out]
    assert len(set(ids)) == len(ids)


def test_lowercase_head_after_nonempty_prefix(english_seed):
    # The original seed starts with capital "A"; once a prefix is added the
    # head is lower-cased so the joined text reads naturally.
    out = expand_seed(english_seed, factor=available_factor(english_seed))
    # v3 is the first variant with a non-empty prefix.
    v3 = out[3]
    # The non-prefix portion of v3 should start with lowercase 'a'.
    assert "a whisper" in v3["text"]
    assert "A whisper" not in v3["text"]

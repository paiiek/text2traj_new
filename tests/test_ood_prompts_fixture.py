"""Static checks on the OOD prompt fixture — Phase 5a guarantees its shape."""
from __future__ import annotations

import json
import pathlib

OOD_PATH = pathlib.Path(__file__).parent / "fixtures" / "ood_prompts.json"


def test_ood_fixture_loads():
    data = json.loads(OOD_PATH.read_text())
    assert isinstance(data, list)
    assert len(data) >= 30  # roadmap Phase 5a AC: ≥30 OOD prompts


def test_ood_fixture_unique_ids_and_categories():
    data = json.loads(OOD_PATH.read_text())
    ids = [e["id"] for e in data]
    assert len(ids) == len(set(ids)), "duplicate ids in ood_prompts.json"
    cats = {e["category"] for e in data}
    expected = {"metaphor", "long", "kr_en", "poetic", "edge"}
    assert expected <= cats, f"missing categories: {expected - cats}"


def test_ood_fixture_each_category_has_min_5():
    data = json.loads(OOD_PATH.read_text())
    counts: dict[str, int] = {}
    for e in data:
        counts[e["category"]] = counts.get(e["category"], 0) + 1
    for cat, n in counts.items():
        assert n >= 5, f"category {cat} has only {n} entries (need ≥5)"

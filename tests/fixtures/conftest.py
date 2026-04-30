"""Fixture-file self-consistency validator.

Runs at pytest collection time (module import). Loads each *.json file in this directory
and asserts the entry-shape invariants defined in plan iter3-#12:

  - expected_mode == "static"     ⇒ min_keyframes == max_keyframes == 1
  - expected_mode == "trajectory" ⇒ min_keyframes >= 2 ∧ max_keyframes >= min_keyframes
  - direction ∈ {"approaching", "receding", "lateral", "none"}

A malformed fixture entry fails pytest collection rather than producing confusing
test failures later.
"""
from __future__ import annotations

import json
import pathlib

VALID_DIRECTIONS = {"approaching", "receding", "lateral", "none"}
VALID_MODES = {"static", "trajectory", "ambiguous"}


def _validate_entry(entry: dict, source: str) -> None:
    for key in ("id", "text", "expected_mode", "direction", "min_keyframes", "max_keyframes"):
        assert key in entry, f"{source}: entry missing '{key}': {entry!r}"
    mode = entry["expected_mode"]
    direction = entry["direction"]
    mn = entry["min_keyframes"]
    mx = entry["max_keyframes"]
    assert mode in VALID_MODES, f"{source}/{entry['id']}: bad expected_mode {mode!r}"
    assert direction in VALID_DIRECTIONS, f"{source}/{entry['id']}: bad direction {direction!r}"
    assert isinstance(mn, int) and isinstance(mx, int), f"{source}/{entry['id']}: counts must be int"
    if mode == "static":
        assert mn == 1 and mx == 1, (
            f"{source}/{entry['id']}: static must have min==max==1, got min={mn} max={mx}"
        )
    elif mode == "trajectory":
        assert mn >= 2, f"{source}/{entry['id']}: trajectory min_keyframes must be >= 2, got {mn}"
        assert mx >= mn, f"{source}/{entry['id']}: max < min ({mx} < {mn})"
    else:  # ambiguous — accepts either single-keyframe (static-like) or trajectory
        assert 1 <= mn, f"{source}/{entry['id']}: ambiguous min_keyframes must be >=1, got {mn}"
        assert mx >= mn, f"{source}/{entry['id']}: max < min ({mx} < {mn})"


def _validate_dir() -> None:
    here = pathlib.Path(__file__).parent
    files = sorted(here.glob("*.json"))
    assert files, f"no fixture files in {here}"
    for path in files:
        data = json.loads(path.read_text())
        assert isinstance(data, list), f"{path}: top-level must be a list"
        seen_ids: set[str] = set()
        for entry in data:
            _validate_entry(entry, source=path.name)
            assert entry["id"] not in seen_ids, f"{path}: duplicate id {entry['id']!r}"
            seen_ids.add(entry["id"])


_validate_dir()

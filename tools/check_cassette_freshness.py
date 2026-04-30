"""Cassette freshness gate — fail if any tests/cassettes/*.json is older than 30 days.

A stale cassette silently locks tests to a model + prompt-surface snapshot that no
longer matches what `text_to_traj` actually produces. This gate forces a re-record
inside the TTL.

Exit codes:
  0 — all cassettes are within the TTL (or the directory is absent / empty).
  1 — at least one cassette is stale, missing `recorded_at`, or unparseable.

Stale entries are printed to stderr; stdout is silent (so this is safe to run from CI).

Usage:
    python tools/check_cassette_freshness.py
    python tools/check_cassette_freshness.py path/to/cassettes
"""
from __future__ import annotations

import datetime as _dt
import json
import pathlib
import sys

TTL_DAYS = 30
DEFAULT_DIR = pathlib.Path("tests/cassettes")


def _parse_recorded_at(raw: str) -> _dt.datetime:
    # Accept ISO-8601, including the trailing-Z form Anthropic returns.
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = _dt.datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt


def check(directory: pathlib.Path, now: _dt.datetime | None = None) -> int:
    if not directory.exists():
        return 0
    files = sorted(directory.glob("*.json"))
    if not files:
        return 0

    now = now or _dt.datetime.now(_dt.timezone.utc)
    cutoff = now - _dt.timedelta(days=TTL_DAYS)
    stale: list[str] = []

    for f in files:
        try:
            data = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError) as e:
            stale.append(f"{f.name}: unparseable ({type(e).__name__}: {e})")
            continue
        if not isinstance(data, dict):
            stale.append(f"{f.name}: legacy plain-list cassette (no recorded_at) — re-record")
            continue
        recorded_at_raw = data.get("recorded_at")
        if not isinstance(recorded_at_raw, str):
            stale.append(f"{f.name}: missing or non-string recorded_at")
            continue
        try:
            recorded_at = _parse_recorded_at(recorded_at_raw)
        except ValueError as e:
            stale.append(f"{f.name}: unparseable recorded_at {recorded_at_raw!r}: {e}")
            continue
        if recorded_at < cutoff:
            age_days = (now - recorded_at).days
            stale.append(f"{f.name}: stale ({age_days}d old > {TTL_DAYS}d TTL)")

    if stale:
        print(f"WARN: {len(stale)} stale cassette(s) under {directory}:", file=sys.stderr)
        for line in stale:
            print(f"  - {line}", file=sys.stderr)
        print(
            "Re-record per tests/cassettes/README.md; bump _PROMPT_VERSION if the prompt surface changed.",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    directory = pathlib.Path(args[0]) if args else DEFAULT_DIR
    return check(directory)


if __name__ == "__main__":
    sys.exit(main())

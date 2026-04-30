"""Phase 5b §1 — dataset synthesis runner.

Takes a list of (already-expanded) seed dicts and a ``BackendInterface``-like
object, calls ``backend.generate_sources(text)`` for each, scores the result
with the rule-based gate from Phase 5a §1, and emits:

  - one ``SynthesisRecord`` per seed (kept-or-skipped, with reason)
  - an aggregate ``SynthesisReport`` (counts, pass-rate, by-category)
  - optionally an append-only JSONL of records (resilient to interruption)
  - optionally a directory of replay cassettes (only for kept records),
    keyed by ``RecordedBackend``'s ``cassette_key`` so the existing
    offline-replay path is reused as-is

The synthesis loop is pure — it has no awareness of HTTP, retries, or API
keys; the live backend handles those. Tests pass in ``FakeBackend`` objects
to verify the loop, the quality gate, and the cassette/JSONL write paths
without API access.

Public surface
--------------
``synthesize(seeds, backend, *, judge_threshold=6.0, cassette_dir=None,
             out_jsonl=None, progress=None) -> tuple[SynthesisReport, list[SynthesisRecord]]``
"""
from __future__ import annotations

import json
import pathlib
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from claude_text2traj.backends.recorded import cassette_key
from claude_text2traj.core import _PROMPT_VERSION

from .judge import rule_based_judge


@dataclass
class SynthesisRecord:
    """One (text, output) training-data record with judge verdict and provenance."""

    id: str
    seed_id: str
    axis: int
    category: str
    expected_mode: str
    direction: str
    text: str
    output: list | None = None
    judge_total: float = 0.0
    judge_passed: bool = False
    kept: bool = False
    error: str | None = None
    elapsed_sec: float = 0.0
    prompt_version: str = ""
    recorded_at: str = ""


@dataclass
class SynthesisReport:
    total: int
    kept: int
    failed: int
    skipped_low_quality: int
    pass_rate: float
    mean_score: float
    by_category: dict[str, dict[str, Any]] = field(default_factory=dict)
    wall_clock_sec: float = 0.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_cassette(cassette_dir: pathlib.Path, text: str, sources: list) -> pathlib.Path:
    """Write ``{"recorded_at", "text", "sources"}`` cassette at the v1 hash path."""
    cassette_dir.mkdir(parents=True, exist_ok=True)
    h = cassette_key(text)
    path = cassette_dir / f"{h}.json"
    payload = {
        "recorded_at": _now_iso(),
        "text": text,
        "sources": sources,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return path


def _seed_id_root(seed: dict) -> str:
    sid = seed.get("seed_id")
    if sid:
        return sid
    raw = seed["id"]
    return raw.split(".v", 1)[0]


def synthesize(
    seeds: list[dict],
    backend: Any,
    *,
    judge_threshold: float = 6.0,
    cassette_dir: pathlib.Path | None = None,
    out_jsonl: pathlib.Path | None = None,
    progress: Callable[[int, int, SynthesisRecord], None] | None = None,
) -> tuple[SynthesisReport, list[SynthesisRecord]]:
    """Run ``backend.generate_sources`` over ``seeds``, judge, optionally persist.

    Behavior contract:
      - Every seed produces exactly one ``SynthesisRecord``, even on error.
      - ``out_jsonl``: truncated at start, then one record appended per seed
        before the next call (resilient to crashes mid-run).
      - ``cassette_dir``: written only for ``kept`` records; the directory is
        created lazily (no empty dir if every record fails).
      - ``progress``: invoked as ``progress(i+1, n, record)`` after each seed.
      - ``judge_threshold``: a record is ``kept`` iff
        ``judge.passed(judge_threshold) is True``.
    """
    records: list[SynthesisRecord] = []
    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_text("")  # truncate

    t_start = time.time()
    n = len(seeds)
    for i, seed in enumerate(seeds):
        rec = SynthesisRecord(
            id=seed["id"],
            seed_id=_seed_id_root(seed),
            axis=int(seed.get("_synth_axis", 0)),
            category=seed.get("category", "?"),
            expected_mode=seed.get("expected_mode", "?"),
            direction=seed.get("direction", "?"),
            text=seed["text"],
            prompt_version=_PROMPT_VERSION,
            recorded_at=_now_iso(),
        )
        try:
            t0 = time.time()
            output = backend.generate_sources(seed["text"])
            rec.elapsed_sec = round(time.time() - t0, 3)
            rec.output = output
            j = rule_based_judge(seed, output)
            rec.judge_total = round(j.total, 3)
            rec.judge_passed = j.passed(judge_threshold)
            rec.kept = rec.judge_passed
            if cassette_dir is not None and rec.kept:
                _write_cassette(cassette_dir, seed["text"], output)
        except Exception as e:  # noqa: BLE001 — record + continue
            rec.error = f"{type(e).__name__}: {e}"

        records.append(rec)
        if out_jsonl is not None:
            with out_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        if progress is not None:
            progress(i + 1, n, rec)

    n_total = len(records)
    n_kept = sum(1 for r in records if r.kept)
    n_failed = sum(1 for r in records if r.error is not None)
    n_low = sum(1 for r in records if r.error is None and not r.kept)
    pass_rate = n_kept / n_total if n_total else 0.0
    successful = [r for r in records if r.error is None]
    mean_score = (
        sum(r.judge_total for r in successful) / len(successful)
        if successful
        else 0.0
    )
    by_cat: dict[str, list[SynthesisRecord]] = {}
    for r in records:
        by_cat.setdefault(r.category, []).append(r)
    by_category: dict[str, dict[str, Any]] = {}
    for c in sorted(by_cat):
        rs = by_cat[c]
        ok = [r for r in rs if r.error is None]
        by_category[c] = {
            "n": len(rs),
            "kept": sum(1 for r in rs if r.kept),
            "failed": sum(1 for r in rs if r.error is not None),
            "mean_score": round(
                sum(r.judge_total for r in ok) / len(ok),
                3,
            )
            if ok
            else 0.0,
        }
    report = SynthesisReport(
        total=n_total,
        kept=n_kept,
        failed=n_failed,
        skipped_low_quality=n_low,
        pass_rate=round(pass_rate, 4),
        mean_score=round(mean_score, 3),
        by_category=by_category,
        wall_clock_sec=round(time.time() - t_start, 2),
    )
    return report, records


__all__ = [
    "SynthesisRecord",
    "SynthesisReport",
    "synthesize",
]

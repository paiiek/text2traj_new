"""Phase 5b §1 — dataset synthesis live runner.

Reads ``tests/fixtures/ood_prompts.json``, expands each seed by ``--factor``
paraphrases via ``eval.synth``, then drives ``eval.dataset_synth.synthesize``
through ``ClaudeBackend`` to produce a JSONL training set + replay cassettes.

Usage:
  ANTHROPIC_API_KEY=sk-ant-... python eval/run_synth.py --live --factor=2

Without ``--live`` the runner exits 0 with a hint pointing at the offline
test module. Without an API key it exits 3, matching ``run_phase5a.py``.

New options (Phase 5c §2):
  --limit-per-category N   Stop a category once N records are kept.
  --max-cost-usd FLOAT     Warn+stop if estimated Sonnet cost exceeds FLOAT USD
                           (input $3/Mtok, output $15/Mtok).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OOD_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "ood_prompts.json"
DEFAULT_OUT = REPO_ROOT / "eval" / "synth_dataset.jsonl"
DEFAULT_CASSETTES = REPO_ROOT / "tests" / "cassettes"
DEFAULT_REPORT = REPO_ROOT / "eval" / "synth_report.json"

# Sonnet 3.x pricing (as of 2025-05): $3/Mtok input, $15/Mtok output.
_COST_PER_MTOK_IN = 3.0
_COST_PER_MTOK_OUT = 15.0

# Approximate token counts per synthesis call (heuristic).
_EST_INPUT_TOK = 800
_EST_OUTPUT_TOK = 400


def _est_cost_per_call() -> float:
    """Estimated USD cost for one ClaudeBackend.generate_sources() call."""
    return (
        _EST_INPUT_TOK * _COST_PER_MTOK_IN / 1_000_000
        + _EST_OUTPUT_TOK * _COST_PER_MTOK_OUT / 1_000_000
    )


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5b §1 dataset synthesis runner")
    ap.add_argument("--live", action="store_true",
                    help="Hit the Anthropic API. Without it, prints a hint and exits 0.")
    ap.add_argument("--factor", type=int, default=0,
                    help="Paraphrase factor per seed (0 = original only).")
    ap.add_argument("--limit", type=int, default=0,
                    help="Cap total expanded seeds (0 = no cap).")
    ap.add_argument("--threshold", type=float, default=6.0,
                    help="Rule-based judge threshold for keeping a record.")
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT,
                    help="JSONL output path.")
    ap.add_argument("--cassette-dir", type=pathlib.Path, default=DEFAULT_CASSETTES,
                    help="Where to write replay cassettes for kept records.")
    ap.add_argument("--no-cassettes", action="store_true",
                    help="Skip cassette writing.")
    ap.add_argument("--report", type=pathlib.Path, default=DEFAULT_REPORT,
                    help="Aggregate report JSON path.")
    ap.add_argument("--resample", type=int, default=1,
                    help="Repeat each expanded seed this many times (different API samples).")
    ap.add_argument("--category", default="",
                    help="Comma-separated categories to include (default: all). "
                         "Example: --category kr_en,poetic,edge")
    ap.add_argument("--limit-per-category", type=int, default=0,
                    help="Stop a category once this many records are kept (0 = no cap).")
    ap.add_argument("--max-cost-usd", type=float, default=0.0,
                    help="Warn and stop if estimated Claude API cost exceeds this USD value "
                         "(0 = no limit). Estimate: Sonnet $3/Mtok in, $15/Mtok out.")
    args = ap.parse_args(argv)

    if not args.live:
        print(
            "ERROR: live runs disabled. set ANTHROPIC_API_KEY and pass --live; "
            "for offline coverage run tests/test_dataset_synth.py",
            file=sys.stderr,
        )
        return 0

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not in environment", file=sys.stderr)
        return 3

    sys.path.insert(0, str(REPO_ROOT))
    from claude_text2traj.backends.claude import ClaudeBackend
    from claude_text2traj.backends.recorded import cassette_key
    from claude_text2traj.core import _PROMPT_VERSION
    from eval.dataset_synth import SynthesisRecord, SynthesisReport
    from eval.judge import rule_based_judge
    from eval.synth import expand_seeds

    seeds = json.loads(OOD_FIXTURE.read_text())
    if args.category:
        cats = {c.strip() for c in args.category.split(",") if c.strip()}
        seeds = [s for s in seeds if s.get("category") in cats]
        if not seeds:
            print(f"ERROR: no seeds match --category={args.category!r}", file=sys.stderr)
            return 2
        print(f"  category filter={cats}  seeds_remaining={len(seeds)}", file=sys.stderr)
    expanded = expand_seeds(seeds, factor=args.factor)
    if args.limit > 0:
        expanded = expanded[: args.limit]

    # Replicate each seed args.resample times so the backend samples
    # multiple diverse outputs per prompt (API default temp=1.0).
    if args.resample > 1:
        resampled = []
        for seed in expanded:
            for r in range(args.resample):
                s = dict(seed)
                s["id"] = f"{seed['id']}.r{r}"
                resampled.append(s)
        expanded = resampled

    backend = ClaudeBackend()
    cassette_dir = None if args.no_cassettes else args.cassette_dir

    print(f"Phase 5b §1: synthesizing up to {len(expanded)} prompts via {backend.name}",
          file=sys.stderr)
    print(f"  factor={args.factor}  limit={args.limit}  resample={args.resample}  "
          f"threshold={args.threshold}  limit_per_cat={args.limit_per_category}  "
          f"max_cost_usd={args.max_cost_usd}",
          file=sys.stderr)
    print(f"  out={args.out}  cassettes={cassette_dir}", file=sys.stderr)

    # --- custom synthesis loop with per-category cap + cost guard ---
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("")  # truncate

    records: list[SynthesisRecord] = []
    cat_kept: dict[str, int] = {}
    cat_skipped_limit: dict[str, int] = {}
    total_cost_usd = 0.0
    cost_per_call = _est_cost_per_call()
    stopped_early = False

    n = len(expanded)
    t_start = time.time()
    processed = 0

    for i, seed in enumerate(expanded):
        cat = seed.get("category", "?")

        # Per-category cap: skip remaining seeds in this category if limit reached.
        if args.limit_per_category > 0 and cat_kept.get(cat, 0) >= args.limit_per_category:
            cat_skipped_limit[cat] = cat_skipped_limit.get(cat, 0) + 1
            continue

        # Cost guard: check before calling the API.
        if args.max_cost_usd > 0.0 and total_cost_usd + cost_per_call > args.max_cost_usd:
            print(
                f"WARNING: estimated cost ${total_cost_usd:.4f} + ${cost_per_call:.4f} "
                f"would exceed --max-cost-usd={args.max_cost_usd:.2f}. Stopping early.",
                file=sys.stderr,
            )
            stopped_early = True
            break

        rec = SynthesisRecord(
            id=seed["id"],
            seed_id=seed.get("seed_id") or seed["id"].split(".v", 1)[0],
            axis=int(seed.get("_synth_axis", 0)),
            category=cat,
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
            rec.judge_passed = j.passed(args.threshold)
            rec.kept = rec.judge_passed
            if cassette_dir is not None and rec.kept:
                cassette_dir.mkdir(parents=True, exist_ok=True)
                h = cassette_key(seed["text"])
                cpath = cassette_dir / f"{h}.json"
                cpath.write_text(json.dumps({
                    "recorded_at": _now_iso(),
                    "text": seed["text"],
                    "sources": output,
                }, indent=2, ensure_ascii=False))
        except Exception as e:  # noqa: BLE001
            rec.error = f"{type(e).__name__}: {e}"

        records.append(rec)
        total_cost_usd += cost_per_call
        processed += 1

        if rec.kept:
            cat_kept[cat] = cat_kept.get(cat, 0) + 1

        if args.out is not None:
            with args.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

        # Progress line.
        if rec.error is not None:
            verdict, score = "ERR ", "  ---"
        elif rec.kept:
            verdict, score = "KEEP", f"{rec.judge_total:5.2f}"
        else:
            verdict, score = "SKIP", f"{rec.judge_total:5.2f}"
        print(
            f"  [{processed:3d}/{n:3d}] {rec.id:30s} score={score}  {verdict}"
            f"  cat_kept={cat_kept.get(cat,0)}  cost_est=${total_cost_usd:.3f}",
            file=sys.stderr,
        )

    # --- aggregate report ---
    n_total = len(records)
    n_kept = sum(1 for r in records if r.kept)
    n_failed = sum(1 for r in records if r.error is not None)
    n_low = sum(1 for r in records if r.error is None and not r.kept)
    pass_rate = n_kept / n_total if n_total else 0.0
    successful = [r for r in records if r.error is None]
    mean_score = (
        sum(r.judge_total for r in successful) / len(successful) if successful else 0.0
    )
    by_cat: dict[str, list] = {}
    for r in records:
        by_cat.setdefault(r.category, []).append(r)
    by_category: dict[str, Any] = {}
    for c in sorted(by_cat):
        rs = by_cat[c]
        ok = [r for r in rs if r.error is None]
        by_category[c] = {
            "n": len(rs),
            "kept": sum(1 for r in rs if r.kept),
            "failed": sum(1 for r in rs if r.error is not None),
            "skipped_limit": cat_skipped_limit.get(c, 0),
            "mean_score": round(
                sum(r.judge_total for r in ok) / len(ok), 3
            ) if ok else 0.0,
        }

    wall = round(time.time() - t_start, 2)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({
        "total": n_total,
        "kept": n_kept,
        "failed": n_failed,
        "skipped_low_quality": n_low,
        "pass_rate": round(pass_rate, 4),
        "mean_score": round(mean_score, 3),
        "by_category": by_category,
        "wall_clock_sec": wall,
        "factor": args.factor,
        "limit": args.limit,
        "limit_per_category": args.limit_per_category,
        "threshold": args.threshold,
        "estimated_cost_usd": round(total_cost_usd, 4),
        "stopped_early": stopped_early,
    }, indent=2, ensure_ascii=False))

    print("", file=sys.stderr)
    print("=== Phase 5b §1 synthesis report ===", file=sys.stderr)
    print(f"  total:        {n_total}", file=sys.stderr)
    print(f"  kept:         {n_kept}  (pass_rate {pass_rate * 100:.1f}%)", file=sys.stderr)
    print(f"  low-quality:  {n_low}", file=sys.stderr)
    print(f"  failed:       {n_failed}", file=sys.stderr)
    print(f"  mean score:   {round(mean_score, 3)}", file=sys.stderr)
    print(f"  wall:         {wall}s", file=sys.stderr)
    print(f"  est cost:     ${total_cost_usd:.4f} USD", file=sys.stderr)
    if stopped_early:
        print("  STOPPED EARLY: cost limit reached", file=sys.stderr)
    print(f"  out:          {args.out}", file=sys.stderr)
    print(f"  report:       {args.report}", file=sys.stderr)
    print("  by category:", file=sys.stderr)
    for c, info in by_category.items():
        skl = info.get("skipped_limit", 0)
        print(
            f"    {c:10s}  kept {info['kept']}/{info['n']}  "
            f"mean={info['mean_score']}  skipped_limit={skl}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

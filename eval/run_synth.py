"""Phase 5b §1 — dataset synthesis live runner.

Reads ``tests/fixtures/ood_prompts.json``, expands each seed by ``--factor``
paraphrases via ``eval.synth``, then drives ``eval.dataset_synth.synthesize``
through ``ClaudeBackend`` to produce a JSONL training set + replay cassettes.

Usage:
  ANTHROPIC_API_KEY=sk-ant-... python eval/run_synth.py --live --factor=2

Without ``--live`` the runner exits 0 with a hint pointing at the offline
test module. Without an API key it exits 3, matching ``run_phase5a.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OOD_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "ood_prompts.json"
DEFAULT_OUT = REPO_ROOT / "eval" / "synth_dataset.jsonl"
DEFAULT_CASSETTES = REPO_ROOT / "tests" / "cassettes"
DEFAULT_REPORT = REPO_ROOT / "eval" / "synth_report.json"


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
    from eval.dataset_synth import synthesize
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

    print(f"Phase 5b §1: synthesizing {len(expanded)} prompts via {backend.name}",
          file=sys.stderr)
    print(f"  factor={args.factor}  limit={args.limit}  resample={args.resample}  threshold={args.threshold}",
          file=sys.stderr)
    print(f"  out={args.out}  cassettes={cassette_dir}", file=sys.stderr)

    def _progress(i: int, n: int, rec) -> None:
        if rec.error is not None:
            verdict, score = "ERR ", "  ---"
        elif rec.kept:
            verdict, score = "KEEP", f"{rec.judge_total:5.2f}"
        else:
            verdict, score = "SKIP", f"{rec.judge_total:5.2f}"
        print(f"  [{i:3d}/{n:3d}] {rec.id:30s} score={score}  {verdict}",
              file=sys.stderr)

    report, _ = synthesize(
        expanded, backend,
        judge_threshold=args.threshold,
        cassette_dir=cassette_dir,
        out_jsonl=args.out,
        progress=_progress,
    )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({
        "total": report.total,
        "kept": report.kept,
        "failed": report.failed,
        "skipped_low_quality": report.skipped_low_quality,
        "pass_rate": report.pass_rate,
        "mean_score": report.mean_score,
        "by_category": report.by_category,
        "wall_clock_sec": report.wall_clock_sec,
        "factor": args.factor,
        "limit": args.limit,
        "threshold": args.threshold,
    }, indent=2, ensure_ascii=False))

    print("", file=sys.stderr)
    print("=== Phase 5b §1 synthesis report ===", file=sys.stderr)
    print(f"  total:        {report.total}", file=sys.stderr)
    print(f"  kept:         {report.kept}  (pass_rate {report.pass_rate * 100:.1f}%)",
          file=sys.stderr)
    print(f"  low-quality:  {report.skipped_low_quality}", file=sys.stderr)
    print(f"  failed:       {report.failed}", file=sys.stderr)
    print(f"  mean score:   {report.mean_score}", file=sys.stderr)
    print(f"  wall:         {report.wall_clock_sec}s", file=sys.stderr)
    print(f"  out:          {args.out}", file=sys.stderr)
    print(f"  report:       {args.report}", file=sys.stderr)
    print("  by category:", file=sys.stderr)
    for c, info in report.by_category.items():
        print(f"    {c:10s}  kept {info['kept']}/{info['n']}  mean={info['mean_score']}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

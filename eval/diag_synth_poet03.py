"""v2 Phase 4 §3 C-1 — diagnostic mini-run for synthesizer health on poet-03.

Question: can the unmodified synthesizer produce static (1-keyframe) trajectories
for "the cicadas weaving a curtain of sound around the porch"?

Phase 1 produced only 11 kept records for poet-03 — synthesizer kept generating
multi-keyframe trajectories that violated the `min_keyframes=1, max_keyframes=1`
spec. This diagnostic measures the failure rate quantitatively before deciding
whether to invest in full top-up synthesis (C-2).

Decision criteria:
  PASS (kept-rate ≥ 50% AND all kept have count_in_band == 2.0)
    → synthesizer is healthy; proceed to C-2 full top-up.
  FAIL → synthesizer has a fundamental defect; abandon C and go to A (run7).

Usage:
  ANTHROPIC_API_KEY=... python eval/diag_synth_poet03.py --n 30 --max-cost-usd 0.40
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys
import time
from collections import Counter

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OOD_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "ood_prompts.json"
DEFAULT_OUT = REPO_ROOT / "eval" / "diag_synth_poet03_results.jsonl"
DEFAULT_REPORT = REPO_ROOT / "eval" / "diag_synth_poet03_report.json"

# Sonnet pricing (matches eval/run_synth.py).
_COST_PER_MTOK_IN = 3.0
_COST_PER_MTOK_OUT = 15.0
_EST_INPUT_TOK = 800
_EST_OUTPUT_TOK = 400


def _est_cost_per_call() -> float:
    return (
        _EST_INPUT_TOK * _COST_PER_MTOK_IN / 1_000_000
        + _EST_OUTPUT_TOK * _COST_PER_MTOK_OUT / 1_000_000
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="poet-03 synthesizer diagnostic")
    ap.add_argument("--n", type=int, default=30, help="Number of synthesis attempts")
    ap.add_argument("--max-cost-usd", type=float, default=0.40, help="Hard cost cap")
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--report", type=pathlib.Path, default=DEFAULT_REPORT)
    ap.add_argument(
        "--seed-id",
        default="ood-poet-03",
        help="OOD seed id to target (default: ood-poet-03)",
    )
    args = ap.parse_args(argv)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not in environment", file=sys.stderr)
        return 3

    sys.path.insert(0, str(REPO_ROOT))
    from claude_text2traj.backends.claude import ClaudeBackend
    from eval.judge import rule_based_judge
    from eval.synth import expand_seeds

    seeds = json.loads(OOD_FIXTURE.read_text())
    seed = next((s for s in seeds if s["id"] == args.seed_id), None)
    if seed is None:
        print(f"ERROR: seed {args.seed_id!r} not in fixture", file=sys.stderr)
        return 2

    # Use all paraphrase axes (factor=7 → 8 variants) and resample to fill --n.
    expanded = expand_seeds([seed], factor=7)
    # Repeat the variant list cyclically until we have at least --n entries.
    attempts: list[dict] = []
    i = 0
    while len(attempts) < args.n:
        v = dict(expanded[i % len(expanded)])
        v["id"] = f"{v['id']}.diag{len(attempts):02d}"
        attempts.append(v)
        i += 1
    attempts = attempts[: args.n]

    backend = ClaudeBackend()
    cost_per_call = _est_cost_per_call()
    if cost_per_call * args.n > args.max_cost_usd:
        print(
            f"ABORT: estimated total cost ${cost_per_call * args.n:.4f} > "
            f"--max-cost-usd={args.max_cost_usd}",
            file=sys.stderr,
        )
        return 4

    print(f"=== poet-03 diagnostic synthesis ===", file=sys.stderr)
    print(f"  seed:               {seed['id']}", file=sys.stderr)
    print(f"  text:               {seed['text']}", file=sys.stderr)
    print(f"  expected_mode:      {seed.get('expected_mode')}", file=sys.stderr)
    print(
        f"  min/max keyframes:  {seed.get('min_keyframes')}/{seed.get('max_keyframes')}",
        file=sys.stderr,
    )
    print(f"  attempts:           {args.n}", file=sys.stderr)
    print(f"  budget:             ${args.max_cost_usd:.2f} USD", file=sys.stderr)
    print(file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("")

    records: list[dict] = []
    total_cost = 0.0
    t0 = time.time()
    for i, att in enumerate(attempts, 1):
        if total_cost + cost_per_call > args.max_cost_usd:
            print(
                f"WARN: hit cost cap at attempt {i}/{args.n}; stopping early.",
                file=sys.stderr,
            )
            break
        rec: dict = {
            "id": att["id"],
            "text": att["text"],
            "axis": att["_synth_axis"],
        }
        try:
            t_call = time.time()
            output = backend.generate_sources(att["text"])
            rec["elapsed_sec"] = round(time.time() - t_call, 3)
            rec["output"] = output
            j = rule_based_judge(seed, output)
            rec["judge_total"] = round(j.total, 3)
            rec["structural_validity"] = j.structural_validity
            rec["count_in_band"] = j.count_in_band
            rec["direction_coherence"] = j.direction_coherence
            rec["dynamic_range"] = j.dynamic_range
            rec["envelope_coherence"] = j.envelope_coherence
            # how many keyframes did the model produce?
            try:
                src = output[0] if isinstance(output, list) and output else {}
                rec["n_keyframes"] = len(src.get("keyframes", []))
            except Exception:
                rec["n_keyframes"] = None
            rec["passed_strict"] = (
                j.structural_validity >= 2.0 and j.count_in_band >= 2.0
            )
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        records.append(rec)
        total_cost += cost_per_call
        with args.out.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        verdict = "ERR" if "error" in rec else (
            "PASS" if rec.get("passed_strict") else "FAIL"
        )
        nkf = rec.get("n_keyframes", "?")
        print(
            f"  [{i:2d}/{args.n}] axis={att['_synth_axis']:1d} "
            f"score={rec.get('judge_total','---'):>5} "
            f"n_kf={nkf:>2} {verdict}  cost_est=${total_cost:.4f}",
            file=sys.stderr,
        )

    wall = round(time.time() - t0, 2)

    # Aggregate stats.
    n = len(records)
    n_err = sum(1 for r in records if "error" in r)
    n_strict = sum(1 for r in records if r.get("passed_strict"))
    n_total_score = sum(1 for r in records if "judge_total" in r)
    kf_counts = [r["n_keyframes"] for r in records if r.get("n_keyframes") is not None]
    cib_values = [
        r["count_in_band"] for r in records if "count_in_band" in r
    ]
    scores = [r["judge_total"] for r in records if "judge_total" in r]

    pass_rate_strict = n_strict / n if n else 0.0
    decision = (
        "PASS — synthesizer healthy, proceed to C-2 full top-up"
        if pass_rate_strict >= 0.50 and all(v >= 2.0 for v in cib_values if cib_values)
        else "FAIL — synthesizer has fundamental defect, go to A (run7 on v4)"
    )

    report = {
        "seed_id": seed["id"],
        "seed_text": seed["text"],
        "expected_mode": seed.get("expected_mode"),
        "min_keyframes": seed.get("min_keyframes"),
        "max_keyframes": seed.get("max_keyframes"),
        "n_attempts": n,
        "n_errors": n_err,
        "n_strict_pass": n_strict,
        "strict_pass_rate": round(pass_rate_strict, 4),
        "judge_total": {
            "n": len(scores),
            "mean": round(statistics.mean(scores), 3) if scores else None,
            "min": min(scores) if scores else None,
            "max": max(scores) if scores else None,
        },
        "count_in_band": {
            "n": len(cib_values),
            "mean": round(statistics.mean(cib_values), 3) if cib_values else None,
            "all_full_credit": all(v >= 2.0 for v in cib_values) if cib_values else False,
        },
        "n_keyframes_distribution": dict(Counter(kf_counts)),
        "wall_clock_sec": wall,
        "estimated_cost_usd": round(total_cost, 4),
        "decision": decision,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print("", file=sys.stderr)
    print("=== diagnostic report ===", file=sys.stderr)
    print(f"  attempts:            {n}", file=sys.stderr)
    print(f"  errors:              {n_err}", file=sys.stderr)
    print(f"  strict pass:         {n_strict}/{n} ({pass_rate_strict * 100:.1f}%)", file=sys.stderr)
    print(f"  judge_total mean:    {report['judge_total']['mean']}", file=sys.stderr)
    print(f"  count_in_band mean:  {report['count_in_band']['mean']}", file=sys.stderr)
    print(f"  n_keyframes dist:    {report['n_keyframes_distribution']}", file=sys.stderr)
    print(f"  wall:                {wall}s", file=sys.stderr)
    print(f"  cost:                ${total_cost:.4f} USD", file=sys.stderr)
    print(f"  out:                 {args.out}", file=sys.stderr)
    print(f"  report:              {args.report}", file=sys.stderr)
    print(f"  DECISION:            {decision}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Phase 5a live measurement runner.

Reads ANTHROPIC_API_KEY from env (does not log it). For each OOD prompt in
``tests/fixtures/ood_prompts.json``:
  1. Calls ``text_to_sources(text)``
  2. Scores result with ``rule_based_judge``
  3. Appends per-prompt record to ``eval/results_phase5a.json``

Roadmap acceptance: judge.total ≥ 6.0 on ≥ 80% of OOD prompts.

Usage:
  ANTHROPIC_API_KEY=sk-ant-... python eval/run_phase5a.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
import traceback

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OOD_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "ood_prompts.json"
RESULTS_PATH = REPO_ROOT / "eval" / "results_phase5a.json"


def _judge_dict(j) -> dict:
    return {
        "total": round(j.total, 3),
        "structural_validity": j.structural_validity,
        "count_in_band": j.count_in_band,
        "direction_coherence": j.direction_coherence,
        "dynamic_range": j.dynamic_range,
        "envelope_coherence": j.envelope_coherence,
        "passed": j.passed(6.0),
        "notes": j.notes,
    }


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not in environment", file=sys.stderr)
        return 3

    sys.path.insert(0, str(REPO_ROOT))
    from claude_text2traj import text_to_sources
    from claude_text2traj.errors import ClaudeTextToTrajError
    from eval import rule_based_judge

    prompts = json.loads(OOD_FIXTURE.read_text())
    print(f"Phase 5a: {len(prompts)} OOD prompts → text_to_sources → judge", file=sys.stderr)
    print(f"AC: judge.total ≥ 6.0 on ≥ 80% of prompts", file=sys.stderr)

    results = []
    t_start = time.time()
    for i, p in enumerate(prompts):
        print(f"  [{i + 1:2d}/{len(prompts)}] {p['id']:14s} ({p['category']:8s}) {p['text'][:50]!r}",
              file=sys.stderr)
        rec = {
            "id": p["id"],
            "category": p["category"],
            "expected_mode": p["expected_mode"],
            "direction": p["direction"],
            "text": p["text"],
        }
        try:
            t0 = time.time()
            output = text_to_sources(p["text"])
            dt = time.time() - t0
            j = rule_based_judge(p, output)
            rec["elapsed_sec"] = round(dt, 2)
            rec["output"] = output
            rec["judge"] = _judge_dict(j)
            print(f"        → {dt:5.2f}s  score={j.total:5.2f}  {'PASS' if j.passed(6.0) else 'FAIL'}",
                  file=sys.stderr)
        except ClaudeTextToTrajError as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["judge"] = {"total": 0.0, "passed": False, "notes": [rec["error"]]}
            print(f"        → ERROR {type(e).__name__}: {e}", file=sys.stderr)
        except Exception as e:
            rec["error"] = f"unexpected: {type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()
            rec["judge"] = {"total": 0.0, "passed": False, "notes": [rec["error"]]}
            print(f"        → UNEXPECTED {type(e).__name__}: {e}", file=sys.stderr)
        results.append(rec)

    total_elapsed = time.time() - t_start
    n = len(results)
    n_pass = sum(1 for r in results if r["judge"].get("passed", False))
    pass_rate = n_pass / n if n else 0.0
    by_cat: dict[str, list[bool]] = {}
    by_cat_score: dict[str, list[float]] = {}
    for r in results:
        c = r["category"]
        by_cat.setdefault(c, []).append(r["judge"].get("passed", False))
        by_cat_score.setdefault(c, []).append(r["judge"].get("total", 0.0))

    summary = {
        "total": n,
        "passed": n_pass,
        "pass_rate": round(pass_rate, 4),
        "ac_target": 0.80,
        "ac_met": pass_rate >= 0.80,
        "wall_clock_sec": round(total_elapsed, 1),
        "mean_score": round(sum(r["judge"].get("total", 0.0) for r in results) / max(n, 1), 3),
        "by_category": {
            c: {
                "pass": f"{sum(by_cat[c])}/{len(by_cat[c])}",
                "mean_score": round(sum(by_cat_score[c]) / len(by_cat_score[c]), 2),
            }
            for c in sorted(by_cat)
        },
        "results": results,
    }
    RESULTS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print("", file=sys.stderr)
    print(f"=== Phase 5a result ===", file=sys.stderr)
    print(f"  passed:    {n_pass}/{n} ({pass_rate * 100:.1f}%)", file=sys.stderr)
    print(f"  mean score: {summary['mean_score']}/10", file=sys.stderr)
    print(f"  AC ≥80%:   {'MET' if summary['ac_met'] else 'MISSED'}", file=sys.stderr)
    print(f"  wall:      {total_elapsed:.1f}s", file=sys.stderr)
    print(f"  by category:", file=sys.stderr)
    for c, info in summary["by_category"].items():
        print(f"    {c:8s}  {info['pass']:>5s}  mean={info['mean_score']}", file=sys.stderr)
    print(f"  written: {RESULTS_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

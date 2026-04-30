"""Phase 5a §2 LLM-as-judge runner.

Reuses the model outputs frozen in ``eval/results_phase5a.json`` (does NOT
regenerate). For each successful entry, calls ``llm_judge`` and aggregates.

Acceptance criterion: lower-95-CI of LLM score ≥ 6.5 AND pass_rate@6.0 ≥ 0.80.

Usage:
  ANTHROPIC_API_KEY=sk-ant-... python eval/run_phase5a_llm.py --live

Without ``--live`` the runner exits 0 with a hint pointing at the offline
cassette test in ``tests/test_llm_judge.py``. Without an API key it exits 3,
matching ``run_phase5a.py``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
import traceback

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_PATH = REPO_ROOT / "eval" / "results_phase5a.json"
LLM_RESULTS_PATH = REPO_ROOT / "eval" / "results_phase5a_llm.json"
LLM_SUMMARY_PATH = REPO_ROOT / "eval" / "results_phase5a_llm.summary.md"
OOD_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "ood_prompts.json"


def _result_dict(r) -> dict:
    return {
        "score": round(r.score, 3),
        "structural_validity": r.structural_validity,
        "count_in_band": r.count_in_band,
        "direction_coherence": r.direction_coherence,
        "dynamic_range": r.dynamic_range,
        "envelope_coherence": r.envelope_coherence,
        "rationale": r.rationale,
        "passed": r.passed(6.0),
        "notes": r.notes,
    }


def _fmt_float(x: float) -> str:
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return f"{x:.3f}"


def _summary_md(agg, by_cat_results: dict, per_call: list[dict]) -> str:
    lines: list[str] = []
    lines.append("# Phase 5a §2 — LLM-as-judge summary")
    lines.append("")
    lines.append("## Aggregate")
    lines.append("")
    lines.append(f"- n: {agg.n}")
    lines.append(f"- mean: {_fmt_float(agg.mean)}")
    lines.append(f"- std (sample, ddof=1): {_fmt_float(agg.std)}")
    lines.append(f"- lower 95% CI: {_fmt_float(agg.lower_95_ci)}")
    lines.append(f"- pass@6.0: {agg.n_pass_60}/{agg.n}  (rate {_fmt_float(agg.pass_rate_60)})")
    lines.append(f"- AC (lower-95-CI ≥ 6.5 AND pass_rate ≥ 0.80): {'MET' if agg.ac_met else 'MISSED'}")
    lines.append("")
    lines.append("## By category")
    lines.append("")
    lines.append("| category | n | mean | pass@6.0 |")
    lines.append("|---|---:|---:|---|")
    for cat in sorted(by_cat_results):
        scores = [d["score"] for d in by_cat_results[cat]]
        n_c = len(scores)
        mean_c = sum(scores) / n_c if n_c else 0.0
        n_pass_c = sum(1 for d in by_cat_results[cat] if d["passed"])
        lines.append(f"| {cat} | {n_c} | {mean_c:.3f} | {n_pass_c}/{n_c} |")
    lines.append("")
    lines.append("## Per-call records")
    lines.append("")
    lines.append("| id | category | score | passed | rationale |")
    lines.append("|---|---|---:|---|---|")
    for rec in per_call:
        rid = rec.get("id", "?")
        cat = rec.get("category", "?")
        if "score" in rec:
            score = rec["score"]
            passed = "PASS" if rec["passed"] else "FAIL"
            rationale = rec.get("rationale", "").replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {rid} | {cat} | {score:.2f} | {passed} | {rationale} |")
        else:
            err = rec.get("error", "skipped").replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {rid} | {cat} | — | SKIP | {err} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5a §2 LLM-as-judge runner")
    ap.add_argument("--live", action="store_true",
                    help="Hit the Anthropic API. Without it, prints a hint and exits 0.")
    ap.add_argument("--results", type=pathlib.Path, default=RESULTS_PATH,
                    help="Path to frozen Phase 5a results JSON.")
    args = ap.parse_args(argv)

    if not args.live:
        print(
            "ERROR: live runs disabled. set ANTHROPIC_API_KEY and pass --live; "
            "otherwise use the cassette test in tests/test_llm_judge.py",
            file=sys.stderr,
        )
        return 0

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not in environment", file=sys.stderr)
        return 3

    sys.path.insert(0, str(REPO_ROOT))
    from eval import LLMJudgeResult, aggregate, llm_judge

    if not args.results.exists():
        print(f"ERROR: frozen results not found: {args.results}", file=sys.stderr)
        return 2
    if not OOD_FIXTURE.exists():
        print(f"ERROR: OOD prompt fixture not found: {OOD_FIXTURE}", file=sys.stderr)
        return 2
    fixture_by_id: dict[str, dict] = {
        p["id"]: p for p in json.loads(OOD_FIXTURE.read_text())
    }
    prior = json.loads(args.results.read_text())
    entries = prior.get("results", [])
    print(f"Phase 5a §2: scoring {len(entries)} prior entries via LLM judge", file=sys.stderr)
    print(f"AC: lower-95-CI ≥ 6.5 AND pass_rate@6.0 ≥ 0.80", file=sys.stderr)

    results: list[LLMJudgeResult] = []
    per_call: list[dict] = []
    by_cat_results: dict[str, list[dict]] = {}
    t_start = time.time()

    for i, entry in enumerate(entries):
        entry_id = entry.get("id")
        if entry_id not in fixture_by_id:
            print(
                f"ERROR: result id {entry_id!r} not present in fixture {OOD_FIXTURE}",
                file=sys.stderr,
            )
            return 2
        prompt_meta = fixture_by_id[entry_id]

        rec: dict = {"id": entry.get("id"), "category": entry.get("category")}
        if "error" in entry or "output" not in entry:
            rec["error"] = entry.get("error", "no output to judge")
            print(f"  [{i + 1:2d}/{len(entries)}] {rec['id']:14s} SKIP ({rec['error']})",
                  file=sys.stderr)
            per_call.append(rec)
            continue

        try:
            t0 = time.time()
            r = llm_judge(prompt_meta, entry["output"])
            dt = time.time() - t0
        except Exception as e:  # noqa: BLE001 — record + continue
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()
            print(f"  [{i + 1:2d}/{len(entries)}] {rec['id']:14s} ERROR {type(e).__name__}: {e}",
                  file=sys.stderr)
            per_call.append(rec)
            continue

        results.append(r)
        rec.update(_result_dict(r))
        rec["elapsed_sec"] = round(dt, 2)
        per_call.append(rec)
        by_cat_results.setdefault(entry.get("category", "?"), []).append(rec)
        print(f"  [{i + 1:2d}/{len(entries)}] {rec['id']:14s} score={r.score:5.2f}  "
              f"{'PASS' if r.passed(6.0) else 'FAIL'}", file=sys.stderr)

    total_elapsed = time.time() - t_start
    agg = aggregate(results)

    summary = {
        "n": agg.n,
        "mean": round(agg.mean, 3),
        "std": round(agg.std, 3),
        "lower_95_ci": (round(agg.lower_95_ci, 3) if not math.isnan(agg.lower_95_ci) else None),
        "n_pass_60": agg.n_pass_60,
        "pass_rate_60": round(agg.pass_rate_60, 4),
        "ac_met": agg.ac_met,
        "wall_clock_sec": round(total_elapsed, 1),
        "results": per_call,
    }
    LLM_RESULTS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    LLM_SUMMARY_PATH.write_text(_summary_md(agg, by_cat_results, per_call))

    print("", file=sys.stderr)
    print("=== Phase 5a §2 result ===", file=sys.stderr)
    print(f"  n:          {agg.n}", file=sys.stderr)
    print(f"  mean:       {_fmt_float(agg.mean)}", file=sys.stderr)
    print(f"  lower 95CI: {_fmt_float(agg.lower_95_ci)}", file=sys.stderr)
    print(f"  pass@6.0:   {agg.n_pass_60}/{agg.n}  ({agg.pass_rate_60 * 100:.1f}%)", file=sys.stderr)
    print(f"  AC:         {'MET' if agg.ac_met else 'MISSED'}", file=sys.stderr)
    print(f"  wall:       {total_elapsed:.1f}s", file=sys.stderr)
    print(f"  written:    {LLM_RESULTS_PATH}", file=sys.stderr)
    print(f"  summary:    {LLM_SUMMARY_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

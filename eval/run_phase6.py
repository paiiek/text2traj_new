"""Phase 6 — v2 AC runner.

Metrics emitted:
  - rule_based_pass_rate  — fraction of OOD prompts scoring ≥ 6.0 (AC-1: ≥ 0.80)
  - llm_judge.lower_95_ci — 95% lower CI on mean score (AC-1: ≥ 6.5, optional)
  - kr_en_pass            — count of kr_en prompts passing rule-based ≥ 6.0 (AC-1: ≥ 4/6)
  - az_mae                — report-only (metric retired for AC)

Acceptance criteria (v2):
  - rule_based_pass_rate ≥ 0.80
  - llm_judge.lower_95_ci ≥ 6.5  (requires --llm-judge + ANTHROPIC_API_KEY)
  - kr_en_pass ≥ 4

Usage:
  python eval/run_phase6.py --adapter-path train/adapters/run6/final_epoch3
  python eval/run_phase6.py --adapter-path ... --llm-judge
  python eval/run_phase6.py --adapter-path ... --limit 5   # smoke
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
OOD_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "ood_prompts.json"
RESULTS_PATH = REPO_ROOT / "eval" / "results_phase6.json"
SUMMARY_PATH = REPO_ROOT / "eval" / "results_phase6.summary.md"

_RULE_PASS_THRESHOLD = 6.0
_AC_RULE_PASS_RATE = 0.80
_AC_LLM_CI = 6.5
_AC_KREN_PASS = 4


def _fmt(x: float, digits: int = 3) -> str:
    return "nan" if (x is None or math.isnan(x)) else f"{x:.{digits}f}"


def _summary_md(args, per_call: list[dict], rule_pass_rate: float,
                kr_en_pass: int, kr_en_total: int,
                judge_agg=None, total_elapsed: float = 0.0) -> str:
    lines: list[str] = []
    lines.append("# Phase 6 — v2 AC pass")
    lines.append("")
    lines.append(f"- adapter: `{args.adapter_path or '(none — base model)'}`")
    lines.append(f"- base_model: `{args.base_model}`")
    lines.append(f"- wall: {total_elapsed:.1f}s")
    lines.append("")

    n_total = len(per_call)
    n_pass = sum(1 for r in per_call if r.get("rule_pass", False))

    lines.append("## Rule-based judge (AC-1)")
    lines.append("")
    lines.append(f"- n_total: {n_total}")
    lines.append(f"- n_pass:  {n_pass}")
    lines.append(f"- pass_rate: {rule_pass_rate:.3f}  (target ≥ {_AC_RULE_PASS_RATE})")
    lines.append(f"- kr_en_pass: {kr_en_pass}/{kr_en_total}  (target ≥ {_AC_KREN_PASS})")

    ac1_rule = rule_pass_rate >= _AC_RULE_PASS_RATE
    ac1_kren = kr_en_pass >= _AC_KREN_PASS
    lines.append("")
    lines.append(f"  - rule_based_pass_rate ≥ {_AC_RULE_PASS_RATE}: {'PASS' if ac1_rule else 'FAIL'}")
    lines.append(f"  - kr_en_pass ≥ {_AC_KREN_PASS}: {'PASS' if ac1_kren else 'FAIL'}")
    lines.append("")

    if judge_agg is not None:
        ac1_llm = (not math.isnan(judge_agg.lower_95_ci)
                   and judge_agg.lower_95_ci >= _AC_LLM_CI)
        lines.append("## LLM judge (AC-1 optional)")
        lines.append("")
        lines.append(f"- n:           {judge_agg.n}")
        lines.append(f"- mean:        {_fmt(judge_agg.mean)}")
        lines.append(f"- lower_95_ci: {_fmt(judge_agg.lower_95_ci)}  (target ≥ {_AC_LLM_CI})")
        lines.append(f"- pass@6.0:    {judge_agg.n_pass_60}/{judge_agg.n}")
        lines.append(f"  - lower_95_ci ≥ {_AC_LLM_CI}: {'PASS' if ac1_llm else 'FAIL'}")
        lines.append("")

    # Overall AC verdict
    has_adapter = bool(args.adapter_path)
    if not has_adapter:
        verdict = "DEFERRED"
    else:
        ac_met = ac1_rule and ac1_kren
        if judge_agg is not None:
            ac_met = ac_met and ac1_llm
        verdict = "MET" if ac_met else "MISSED"
    lines.append(f"**AC-1 overall: {verdict}**")
    lines.append("")

    lines.append("## Per-call records")
    lines.append("")
    lines.append("| id | category | rule_score | pass | az_mae |")
    lines.append("|---|---|---:|:---:|---:|")
    for rec in per_call:
        rid = rec.get("id", "?")
        cat = rec.get("category", "?")
        score = rec.get("rule_score")
        passed = "✅" if rec.get("rule_pass") else "❌"
        mae = rec.get("az_mae")
        score_str = f"{score:.2f}" if score is not None else "—"
        mae_str = f"{mae:.3f}" if (mae is not None and not math.isnan(mae)) else "—"
        lines.append(f"| {rid} | {cat} | {score_str} | {passed} | {mae_str} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 6 v2 AC runner")
    ap.add_argument("--adapter-path", default="",
                    help="LoRA adapter directory. Empty = base model (AC DEFERRED).")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--do-sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None,
                    help="Limit to first N prompts (smoke test).")
    ap.add_argument("--llm-judge", action="store_true",
                    help="Also run LLM judge (requires ANTHROPIC_API_KEY).")
    ap.add_argument("--results-ref", type=pathlib.Path,
                    default=REPO_ROOT / "eval" / "results_phase5a.json",
                    help="Frozen claude reference (for az MAE report-only).")
    ap.add_argument("--out", type=pathlib.Path, default=RESULTS_PATH,
                    help="Output JSON path.")
    ap.add_argument("--summary-out", type=pathlib.Path, default=SUMMARY_PATH,
                    help="Output markdown summary path.")
    ap.add_argument("--fixture-path", type=pathlib.Path, default=OOD_FIXTURE,
                    help="Override OOD fixture path (e.g. R1' expansion file).")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(REPO_ROOT))
    from eval.judge import rule_based_judge
    from claude_text2traj.backends.local import LocalBackend

    fixture_path = args.fixture_path
    if not fixture_path.exists():
        print(f"ERROR: OOD fixture not found: {fixture_path}", file=sys.stderr)
        return 2

    fixture: list[dict] = json.loads(fixture_path.read_text())
    fixture_by_id = {p["id"]: p for p in fixture}

    # Load frozen reference for az MAE (report-only)
    ref_by_id: dict[str, dict] = {}
    if args.results_ref.exists():
        ref_data = json.loads(args.results_ref.read_text())
        ref_by_id = {e["id"]: e for e in ref_data.get("results", [])}

    has_adapter = bool(args.adapter_path)
    backend = LocalBackend(
        adapter_path=args.adapter_path,
        base_model_id=args.base_model,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    )

    prompts = fixture
    if args.limit:
        prompts = prompts[: args.limit]

    print(
        f"Phase 6: running {len(prompts)} prompts via {backend.name}",
        file=sys.stderr,
    )

    per_call: list[dict] = []
    t_start = time.time()

    for i, prompt_meta in enumerate(prompts):
        eid = prompt_meta["id"]
        text = prompt_meta["text"]
        cat = prompt_meta.get("category", "?")
        rec: dict = {"id": eid, "category": cat}

        try:
            t0 = time.time()
            local_out = backend.generate_sources(text)
            dt = round(time.time() - t0, 2)
            rec["status"] = "ok"
            rec["elapsed_sec"] = dt
            rec["output"] = local_out

            # Rule-based judge
            jr = rule_based_judge(prompt_meta, local_out)
            rec["rule_score"] = round(jr.total, 3)
            rec["rule_pass"] = jr.total >= _RULE_PASS_THRESHOLD
            rec["rule_breakdown"] = {
                "structural_validity": round(jr.structural_validity, 3),
                "count_in_band": round(jr.count_in_band, 3),
                "direction_coherence": round(jr.direction_coherence, 3),
                "dynamic_range": round(jr.dynamic_range, 3),
                "envelope_coherence": round(jr.envelope_coherence, 3),
            }

            # az MAE vs frozen claude (report-only)
            ref_entry = ref_by_id.get(eid, {})
            claude_out = ref_entry.get("output", None)
            if claude_out is not None:
                try:
                    from eval.az_mae import pairwise_az_mae
                    rec["az_mae"] = pairwise_az_mae(local_out, claude_out)
                except Exception:
                    rec["az_mae"] = None
            else:
                rec["az_mae"] = None

            print(
                f"  [{i+1:2d}/{len(prompts)}] {eid:18s} score={jr.total:.1f} "
                f"{'PASS' if rec['rule_pass'] else 'fail'}  ({dt:.1f}s)",
                file=sys.stderr,
            )
        except Exception as e:  # noqa: BLE001
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()
            rec["rule_score"] = None
            rec["rule_pass"] = False
            rec["az_mae"] = None
            print(
                f"  [{i+1:2d}/{len(prompts)}] {eid:18s} ERROR {type(e).__name__}: {e}",
                file=sys.stderr,
            )

        per_call.append(rec)

    # --- Aggregate rule-based ---
    n_pass = sum(1 for r in per_call if r.get("rule_pass", False))
    n_total = len(per_call)
    rule_pass_rate = n_pass / n_total if n_total > 0 else 0.0

    # kr_en slice
    kr_en_pass = sum(
        1 for r in per_call
        if r.get("category") == "kr_en" and r.get("rule_pass", False)
    )
    kr_en_total = sum(1 for r in per_call if r.get("category") == "kr_en")

    # --- Optional LLM judge ---
    judge_agg = None
    if args.llm_judge:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("ERROR: --llm-judge requires ANTHROPIC_API_KEY", file=sys.stderr)
            return 3
        from eval.llm_judge import llm_judge, aggregate as judge_aggregate
        judge_results = []
        judge_inputs = [
            (fixture_by_id[r["id"]], r["output"])
            for r in per_call
            if r.get("status") == "ok" and r.get("output") is not None
        ]
        print(f"\nRunning llm_judge on {len(judge_inputs)} outputs...", file=sys.stderr)
        for j, (pm, lout) in enumerate(judge_inputs):
            try:
                result = llm_judge(pm, lout)
                judge_results.append(result)
                rec_match = next((x for x in per_call if x["id"] == pm["id"]), None)
                if rec_match is not None:
                    rec_match["judge_score"] = round(result.score, 3)
                    rec_match["judge_pass"] = result.passed(6.0)
                print(
                    f"  [{j+1}/{len(judge_inputs)}] {pm['id']:18s} score={result.score:.2f}",
                    file=sys.stderr,
                )
            except Exception as e:  # noqa: BLE001
                print(f"  [{j+1}/{len(judge_inputs)}] {pm['id']:18s} judge ERROR: {e}",
                      file=sys.stderr)
        judge_agg = judge_aggregate(judge_results)

    total_elapsed = time.time() - t_start

    # --- AC verdict ---
    if not has_adapter:
        ac_status = "DEFERRED"
    else:
        ac1_rule = rule_pass_rate >= _AC_RULE_PASS_RATE
        ac1_kren = kr_en_pass >= _AC_KREN_PASS
        ac_met = ac1_rule and ac1_kren
        if judge_agg is not None:
            ac1_llm = (not math.isnan(judge_agg.lower_95_ci)
                       and judge_agg.lower_95_ci >= _AC_LLM_CI)
            ac_met = ac_met and ac1_llm
        ac_status = "MET" if ac_met else "MISSED"

    # --- Persist results ---
    summary_data: dict = {
        "adapter_path": args.adapter_path,
        "base_model": args.base_model,
        "ac_status": ac_status,
        "rule_based": {
            "n_total": n_total,
            "n_pass": n_pass,
            "pass_rate": round(rule_pass_rate, 4),
            "kr_en_pass": kr_en_pass,
            "kr_en_total": kr_en_total,
        },
        "wall_clock_sec": round(total_elapsed, 1),
        "results": per_call,
    }
    if judge_agg is not None:
        summary_data["llm_judge"] = {
            "n": judge_agg.n,
            "mean": round(judge_agg.mean, 3),
            "lower_95_ci": (None if math.isnan(judge_agg.lower_95_ci)
                            else round(judge_agg.lower_95_ci, 3)),
            "n_pass_60": judge_agg.n_pass_60,
            "pass_rate_60": round(judge_agg.pass_rate_60, 4),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary_data, indent=2, ensure_ascii=False))
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(
        _summary_md(args, per_call, rule_pass_rate, kr_en_pass, kr_en_total,
                    judge_agg, total_elapsed)
    )

    print("", file=sys.stderr)
    print("=== Phase 6 result ===", file=sys.stderr)
    print(f"  adapter:          {args.adapter_path or '(none)'}", file=sys.stderr)
    print(f"  n_total / n_pass: {n_total} / {n_pass}", file=sys.stderr)
    print(f"  pass_rate:        {rule_pass_rate:.3f}  (AC ≥ {_AC_RULE_PASS_RATE})", file=sys.stderr)
    print(f"  kr_en_pass:       {kr_en_pass}/{kr_en_total}  (AC ≥ {_AC_KREN_PASS})", file=sys.stderr)
    if judge_agg is not None:
        print(f"  llm lower_95_ci:  {_fmt(judge_agg.lower_95_ci)}  (AC ≥ {_AC_LLM_CI})", file=sys.stderr)
    print(f"  AC-1:             {ac_status}", file=sys.stderr)
    print(f"  wall:             {total_elapsed:.1f}s", file=sys.stderr)
    print(f"  written:          {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

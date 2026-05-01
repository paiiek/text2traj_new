"""Phase 5c §1 — LocalBackend AC pass runner.

Runs LocalBackend.generate_sources over the 31 OOD held-out seeds and compares
against the frozen ClaudeBackend reference in eval/results_phase5a.json.

Metrics:
  - aggregate_az_mae(local, claude_frozen) — primary AC
  - kr_en-slice az MAE — sub-AC (looser bound)
  - Optional: llm_judge score distribution (requires ANTHROPIC_API_KEY + --llm-judge)

Acceptance criteria (once a trained adapter is loaded):
  - mean_mae(local vs claude) ≤ T_MAE (default 0.30 rad ≈ 17°)
  - kr_en slice mean_mae ≤ 2 × T_MAE
  - (optional) llm_judge lower_95_ci ≥ 6.0

When no adapter is given (--adapter-path ""), the AC decision is DEFERRED.

Usage:
  python eval/run_phase5c.py
  python eval/run_phase5c.py --adapter-path train/adapters/run1
  python eval/run_phase5c.py --adapter-path train/adapters/run1 --llm-judge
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
RESULTS_REF_PATH = REPO_ROOT / "eval" / "results_phase5a.json"
RESULTS_5C_PATH = REPO_ROOT / "eval" / "results_phase5c.json"
SUMMARY_5C_PATH = REPO_ROOT / "eval" / "results_phase5c.summary.md"
OOD_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "ood_prompts.json"

# Default AC threshold: 0.30 rad ≈ 17°. Calibrate after seeing claude
# self-consistency once a second reference run is available.
_DEFAULT_T_MAE = 0.30


def _fmt(x: float, digits: int = 3) -> str:
    return "nan" if math.isnan(x) else f"{x:.{digits}f}"


def _slice_mae(local_outputs: list, claude_outputs: list, ids: list[str],
               cat_filter: str, fixture_by_id: dict, aggregate_az_mae) -> float:
    """Compute mean_mae for a category slice. Returns nan if n==0."""
    lo, co = [], []
    for local_out, claude_out, eid in zip(local_outputs, claude_outputs, ids):
        meta = fixture_by_id.get(eid, {})
        if meta.get("category") == cat_filter:
            lo.append(local_out)
            co.append(claude_out)
    if not lo:
        return float("nan")
    agg = aggregate_az_mae(lo, co)
    return agg.mean_mae


def _summary_md(
    args,
    per_call: list[dict],
    overall_agg,
    kr_en_mae: float,
    t_mae: float,
    has_adapter: bool,
    judge_agg=None,
    total_elapsed: float = 0.0,
) -> str:
    lines: list[str] = []
    lines.append("# Phase 5c §1 — LocalBackend AC pass")
    lines.append("")
    lines.append(f"- adapter: `{args.adapter_path or '(none — base model)'}`")
    lines.append(f"- base_model: `{args.base_model}`")
    lines.append(f"- T_MAE threshold: {t_mae:.3f} rad ({math.degrees(t_mae):.1f}°)")
    lines.append(f"- wall: {total_elapsed:.1f}s")
    lines.append("")
    lines.append("## az MAE (local vs frozen claude reference)")
    lines.append("")
    lines.append(f"- n:         {overall_agg.n}")
    lines.append(f"- n_skipped: {overall_agg.n_skipped}")
    lines.append(f"- mean_mae:  {_fmt(overall_agg.mean_mae)} rad  "
                 f"({math.degrees(overall_agg.mean_mae):.1f}° if not nan)")
    lines.append(f"- median:    {_fmt(overall_agg.median_mae)} rad")
    lines.append(f"- p95:       {_fmt(overall_agg.p95_mae)} rad")
    lines.append(f"- kr_en slice mean_mae: {_fmt(kr_en_mae)} rad "
                 f"(sub-AC ≤ {2*t_mae:.3f} rad)")
    lines.append("")
    # AC decision
    if not has_adapter:
        lines.append("**AC: DEFERRED** — no adapter loaded; train model first (Phase 5b §6).")
    else:
        overall_ok = (not math.isnan(overall_agg.mean_mae)
                      and overall_agg.mean_mae <= t_mae)
        kr_ok = math.isnan(kr_en_mae) or kr_en_mae <= 2 * t_mae
        ac_met = overall_ok and kr_ok
        lines.append(f"**AC: {'MET' if ac_met else 'MISSED'}**")
        lines.append(f"  - overall mean_mae ≤ {t_mae:.3f}: {'PASS' if overall_ok else 'FAIL'}")
        lines.append(f"  - kr_en mean_mae ≤ {2*t_mae:.3f}: {'PASS' if kr_ok else 'FAIL'}")
    lines.append("")

    if judge_agg is not None:
        lines.append("## LLM judge (optional)")
        lines.append("")
        lines.append(f"- n:          {judge_agg.n}")
        lines.append(f"- mean:       {_fmt(judge_agg.mean)}")
        lines.append(f"- lower 95CI: {_fmt(judge_agg.lower_95_ci)}")
        lines.append(f"- pass@6.0:   {judge_agg.n_pass_60}/{judge_agg.n}")
        lines.append("")

    lines.append("## Per-call records")
    lines.append("")
    lines.append("| id | category | az_mae | status |")
    lines.append("|---|---|---:|---|")
    for rec in per_call:
        rid = rec.get("id", "?")
        cat = rec.get("category", "?")
        mae = rec.get("az_mae")
        if mae is None or math.isnan(mae):
            mae_str = "—"
        else:
            mae_str = f"{mae:.3f}"
        status = rec.get("status", "?")
        lines.append(f"| {rid} | {cat} | {mae_str} | {status} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 5c §1 AC pass runner")
    ap.add_argument("--adapter-path", default="",
                    help="LoRA adapter directory. Empty = base model (AC DEFERRED).")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--do-sample", action="store_true",
                    help="Use sampling instead of greedy decode.")
    ap.add_argument("--temperature", type=float, default=0.3,
                    help="Sampling temperature (only used with --do-sample).")
    ap.add_argument("--top-p", type=float, default=0.9,
                    help="Top-p (only used with --do-sample).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Limit to first N prompts (smoke test).")
    ap.add_argument("--ac-threshold", type=float, default=_DEFAULT_T_MAE,
                    help=f"az MAE AC threshold in radians (default {_DEFAULT_T_MAE}).")
    ap.add_argument("--llm-judge", action="store_true",
                    help="Also run llm_judge on local outputs (requires ANTHROPIC_API_KEY).")
    ap.add_argument("--results-ref", type=pathlib.Path, default=RESULTS_REF_PATH,
                    help="Frozen claude reference results JSON.")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(REPO_ROOT))
    from eval.az_mae import aggregate_az_mae
    from claude_text2traj.backends.local import LocalBackend

    if not OOD_FIXTURE.exists():
        print(f"ERROR: OOD fixture not found: {OOD_FIXTURE}", file=sys.stderr)
        return 2
    if not args.results_ref.exists():
        print(f"ERROR: frozen reference not found: {args.results_ref}", file=sys.stderr)
        return 2

    fixture: list[dict] = json.loads(OOD_FIXTURE.read_text())
    fixture_by_id: dict[str, dict] = {p["id"]: p for p in fixture}

    ref_data = json.loads(args.results_ref.read_text())
    ref_by_id: dict[str, dict] = {e["id"]: e for e in ref_data.get("results", [])}

    has_adapter = bool(args.adapter_path)
    backend = LocalBackend(
        adapter_path=args.adapter_path,
        base_model_id=args.base_model,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    prompts = fixture
    if args.limit:
        prompts = prompts[: args.limit]

    print(
        f"Phase 5c §1: running {len(prompts)} prompts via {backend.name}",
        file=sys.stderr,
    )
    if not has_adapter:
        print(
            "  NOTE: no adapter loaded — AC will be DEFERRED (base model only)",
            file=sys.stderr,
        )

    per_call: list[dict] = []
    local_outputs: list = []
    claude_outputs: list = []
    entry_ids: list[str] = []

    judge_inputs: list[tuple[dict, object]] = []  # (prompt_meta, local_output)

    t_start = time.time()
    for i, prompt_meta in enumerate(prompts):
        eid = prompt_meta["id"]
        text = prompt_meta["text"]
        cat = prompt_meta.get("category", "?")
        rec: dict = {"id": eid, "category": cat}

        # Frozen claude output for this prompt
        ref_entry = ref_by_id.get(eid, {})
        claude_out = ref_entry.get("output", None)

        try:
            t0 = time.time()
            local_out = backend.generate_sources(text)
            dt = round(time.time() - t0, 2)
            rec["status"] = "ok"
            rec["elapsed_sec"] = dt
            rec["output"] = local_out
            print(
                f"  [{i+1:2d}/{len(prompts)}] {eid:18s} OK  ({dt:.1f}s)",
                file=sys.stderr,
            )
        except Exception as e:  # noqa: BLE001
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()
            local_out = None
            print(
                f"  [{i+1:2d}/{len(prompts)}] {eid:18s} ERROR {type(e).__name__}: {e}",
                file=sys.stderr,
            )

        # Align for az MAE: emit None for both sides when either is missing
        local_outputs.append(local_out)
        claude_outputs.append(claude_out)
        entry_ids.append(eid)

        # az_mae per entry (nan when either side is None)
        if local_out is not None and claude_out is not None:
            try:
                from eval.az_mae import pairwise_az_mae
                mae = pairwise_az_mae(local_out, claude_out)
            except Exception:
                mae = float("nan")
        else:
            mae = float("nan")
        rec["az_mae"] = mae

        if local_out is not None:
            judge_inputs.append((prompt_meta, local_out))

        per_call.append(rec)

    # Aggregate az MAE (nan propagation handled inside aggregate_az_mae)
    overall_agg = aggregate_az_mae(local_outputs, claude_outputs)
    kr_en_mae = _slice_mae(
        local_outputs, claude_outputs, entry_ids, "kr_en", fixture_by_id, aggregate_az_mae
    )

    # Optional LLM judge
    judge_agg = None
    if args.llm_judge:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("ERROR: --llm-judge requires ANTHROPIC_API_KEY", file=sys.stderr)
            return 3
        from eval.llm_judge import llm_judge, aggregate as judge_aggregate, LLMJudgeResult
        judge_results: list[LLMJudgeResult] = []
        print(f"\nRunning llm_judge on {len(judge_inputs)} local outputs...", file=sys.stderr)
        for j, (pm, lout) in enumerate(judge_inputs):
            try:
                r = llm_judge(pm, lout)
                judge_results.append(r)
                rec_match = next(
                    (x for x in per_call if x["id"] == pm["id"]), None
                )
                if rec_match is not None:
                    rec_match["judge_score"] = round(r.score, 3)
                    rec_match["judge_passed"] = r.passed(6.0)
                print(
                    f"  [{j+1}/{len(judge_inputs)}] {pm['id']:18s} "
                    f"score={r.score:.2f}",
                    file=sys.stderr,
                )
            except Exception as e:  # noqa: BLE001
                print(f"  [{j+1}/{len(judge_inputs)}] {pm['id']:18s} judge ERROR: {e}",
                      file=sys.stderr)
        judge_agg = judge_aggregate(judge_results)

    total_elapsed = time.time() - t_start

    # Determine AC
    if not has_adapter:
        ac_status = "DEFERRED"
    else:
        overall_ok = (
            not math.isnan(overall_agg.mean_mae)
            and overall_agg.mean_mae <= args.ac_threshold
        )
        kr_ok = math.isnan(kr_en_mae) or kr_en_mae <= 2 * args.ac_threshold
        ac_status = "MET" if (overall_ok and kr_ok) else "MISSED"

    summary_data: dict = {
        "adapter_path": args.adapter_path,
        "base_model": args.base_model,
        "ac_threshold_rad": args.ac_threshold,
        "ac_status": ac_status,
        "az_mae": {
            "n": overall_agg.n,
            "n_skipped": overall_agg.n_skipped,
            "mean_mae": (None if math.isnan(overall_agg.mean_mae) else round(overall_agg.mean_mae, 4)),
            "median_mae": (None if math.isnan(overall_agg.median_mae) else round(overall_agg.median_mae, 4)),
            "p95_mae": (None if math.isnan(overall_agg.p95_mae) else round(overall_agg.p95_mae, 4)),
            "kr_en_mean_mae": (None if math.isnan(kr_en_mae) else round(kr_en_mae, 4)),
        },
        "wall_clock_sec": round(total_elapsed, 1),
        "results": per_call,
    }
    if judge_agg is not None:
        summary_data["llm_judge"] = {
            "n": judge_agg.n,
            "mean": round(judge_agg.mean, 3),
            "lower_95_ci": (None if math.isnan(judge_agg.lower_95_ci) else round(judge_agg.lower_95_ci, 3)),
            "n_pass_60": judge_agg.n_pass_60,
            "pass_rate_60": round(judge_agg.pass_rate_60, 4),
        }

    RESULTS_5C_PATH.write_text(json.dumps(summary_data, indent=2, ensure_ascii=False))
    SUMMARY_5C_PATH.write_text(
        _summary_md(args, per_call, overall_agg, kr_en_mae,
                    args.ac_threshold, has_adapter, judge_agg, total_elapsed)
    )

    print("", file=sys.stderr)
    print("=== Phase 5c §1 result ===", file=sys.stderr)
    print(f"  adapter:    {args.adapter_path or '(none)'}", file=sys.stderr)
    print(f"  n / skipped:{overall_agg.n} / {overall_agg.n_skipped}", file=sys.stderr)
    print(f"  mean_mae:   {_fmt(overall_agg.mean_mae)} rad", file=sys.stderr)
    print(f"  kr_en_mae:  {_fmt(kr_en_mae)} rad", file=sys.stderr)
    print(f"  AC:         {ac_status}", file=sys.stderr)
    print(f"  wall:       {total_elapsed:.1f}s", file=sys.stderr)
    print(f"  written:    {RESULTS_5C_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

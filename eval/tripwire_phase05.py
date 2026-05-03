"""Phase 0.5 mid-train tripwire — post-hoc evaluation of run6/step200.

Plan reference: .omc/plans/claude-text2traj-v2-plan.md §6 Phase 0.5.

The plan specified a 50-prompt slice; the OOD fixture contains 31 prompts
(`tests/fixtures/ood_prompts.json`), so the full set is used. This makes the
tripwire a strict superset of the planned slice — at least as informative.

Procedure:
  1. Load LocalBackend with run6/step200 LoRA on Qwen2.5-3B-Instruct, greedy.
  2. Generate sources for each OOD prompt.
  3. Score with `eval.judge.rule_based_judge` (threshold 6.0).
  4. rule_based_pass_rate = passes / n_prompts.

Tripwire decision (per plan §6):
  - >= 0.73 -> CONTINUE Phase 2 (resume training to epoch 3)
  - <  0.73 -> HALT, escalate to Option C (DPO smoke on run5 outputs)

Artifact: train/adapters/run6/midcheck_phase05.json (does not overwrite results_*).

Usage:
  PYTHONPATH=. /home/seung/miniforge3/bin/python3 eval/tripwire_phase05.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import traceback

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OOD_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "ood_prompts.json"
DEFAULT_ADAPTER = REPO_ROOT / "train" / "adapters" / "run6" / "step200"
DEFAULT_OUT = REPO_ROOT / "train" / "adapters" / "run6" / "midcheck_phase05.json"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
TRIPWIRE_THRESHOLD = 0.73
JUDGE_THRESHOLD = 6.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 0.5 tripwire post-hoc eval")
    ap.add_argument("--adapter-path", default=str(DEFAULT_ADAPTER))
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=None,
                    help="Smoke-test: limit prompts.")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(REPO_ROOT))
    from claude_text2traj.backends.local import LocalBackend
    from eval.judge import rule_based_judge

    fixture: list[dict] = json.loads(OOD_FIXTURE.read_text())
    prompts = fixture if args.limit is None else fixture[: args.limit]
    n = len(prompts)

    backend = LocalBackend(
        adapter_path=args.adapter_path,
        base_model_id=args.base_model,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,  # greedy, matches AC-1 protocol
    )

    print(f"[tripwire] adapter={args.adapter_path}", file=sys.stderr)
    print(f"[tripwire] base   ={args.base_model}", file=sys.stderr)
    print(f"[tripwire] n      ={n} prompts (greedy)", file=sys.stderr)
    print(f"[tripwire] threshold rule_based_pass_rate >= {TRIPWIRE_THRESHOLD}",
          file=sys.stderr)

    per_prompt: list[dict] = []
    passes = 0
    kr_en_pass = 0
    t_start = time.time()

    for i, pm in enumerate(prompts, 1):
        eid = pm["id"]
        cat = pm.get("category", "?")
        rec: dict = {"id": eid, "category": cat, "text": pm["text"]}
        try:
            t0 = time.time()
            out = backend.generate_sources(pm["text"])
            dt = round(time.time() - t0, 2)
            jr = rule_based_judge(pm, out)
            rec["status"] = "ok"
            rec["elapsed_sec"] = dt
            rec["judge_total"] = round(jr.total, 3)
            rec["judge_breakdown"] = {
                "structural_validity": round(jr.structural_validity, 3),
                "count_in_band": round(jr.count_in_band, 3),
                "direction_coherence": round(jr.direction_coherence, 3),
                "dynamic_range": round(jr.dynamic_range, 3),
                "envelope_coherence": round(jr.envelope_coherence, 3),
            }
            rec["rule_pass"] = jr.passed(JUDGE_THRESHOLD)
            if rec["rule_pass"]:
                passes += 1
                if cat == "kr_en":
                    kr_en_pass += 1
            print(f"  [{i:2d}/{n}] {eid:18s} {cat:9s} "
                  f"score={jr.total:.2f} pass={rec['rule_pass']} ({dt:.1f}s)",
                  file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()
            rec["rule_pass"] = False
            print(f"  [{i:2d}/{n}] {eid:18s} ERROR {type(e).__name__}: {e}",
                  file=sys.stderr)
        per_prompt.append(rec)

    elapsed = time.time() - t_start
    pass_rate = passes / n if n else 0.0
    decision = "CONTINUE" if pass_rate >= TRIPWIRE_THRESHOLD else "HALT_OPTION_C"

    out_data = {
        "phase": "0.5_tripwire_posthoc",
        "adapter_path": args.adapter_path,
        "base_model": args.base_model,
        "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens},
        "n_prompts": n,
        "n_pass": passes,
        "rule_based_pass_rate": round(pass_rate, 4),
        "kr_en_pass": kr_en_pass,
        "judge_threshold": JUDGE_THRESHOLD,
        "tripwire_threshold": TRIPWIRE_THRESHOLD,
        "decision": decision,
        "wall_clock_sec": round(elapsed, 1),
        "fixture_size_note": (
            "Plan asked for 50-prompt slice; OOD fixture has 31. "
            "Used full 31 (superset of planned slice)."
        ),
        "per_prompt": per_prompt,
    }

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, indent=2, ensure_ascii=False))

    print("", file=sys.stderr)
    print("=== Phase 0.5 tripwire result ===", file=sys.stderr)
    print(f"  pass_rate: {pass_rate:.4f}  ({passes}/{n})", file=sys.stderr)
    print(f"  kr_en:     {kr_en_pass} pass", file=sys.stderr)
    print(f"  threshold: {TRIPWIRE_THRESHOLD}", file=sys.stderr)
    print(f"  decision:  {decision}", file=sys.stderr)
    print(f"  wall:      {elapsed:.1f}s", file=sys.stderr)
    print(f"  written:   {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

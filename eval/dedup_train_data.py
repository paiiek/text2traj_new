"""v2 Phase 4 §1 — train_data_v3 → train_data_v4 surgery.

Targeted fix for run6 AC-1 MISS (Phase 3.5 closure):
  1. Strict per-criterion filter on every label:
     structural_validity == 2.0 AND count_in_band == 2.0.
     judge_total >= 7.0 was the original keep-gate but it summed five
     criteria, so labels that violated the OOD seed's min/max keyframe
     spec (count_in_band == 0) still leaked through with total >= 7.0.
     run6 learned the violation faithfully — meta-07/08 labels averaged
     1.51 / 1.82 (criterion 0/2.0) yet shipped to training.
  2. kr_en lateral az-margin: drop labels whose |az| reaches the wrap
     boundary (>= pi - 0.05). The judge correctly flags pi → -pi
     transitions as wrap confusion (judge.py:120); training on labels
     near the boundary teaches the model to drift over it.
  3. Per-seed top-K cap (default 50) by judge total to keep balance.

Output:
  eval/train_data_v4.jsonl       — filtered superset of v3 minus drops
  eval/train_data_v4_audit.json  — before/after counts + per-seed stats
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from collections import defaultdict
from dataclasses import dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OOD_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "ood_prompts.json"
DEFAULT_IN = REPO_ROOT / "eval" / "train_data_v3.jsonl"
DEFAULT_OUT = REPO_ROOT / "eval" / "train_data_v4.jsonl"
DEFAULT_AUDIT = REPO_ROOT / "eval" / "train_data_v4_audit.json"

# Margin from |pi| below which kr_en lateral labels are kept.
# Anything within this margin teaches the model to walk over the wrap.
KREN_AZ_WRAP_MARGIN = 0.05


@dataclass
class LabelCheck:
    keep: bool
    drop_reason: str = ""
    total: float = 0.0
    structural_validity: float = 0.0
    count_in_band: float = 0.0


def load_seeds() -> dict:
    return {s["id"]: s for s in json.loads(OOD_FIXTURE.read_text())}


def evaluate_label(
    seed: dict, assistant_content: str, *, no_kren_carveout: bool = False
) -> LabelCheck:
    """Apply strict per-criterion + category-specific filters to one label."""
    sys.path.insert(0, str(REPO_ROOT))
    from eval.judge import rule_based_judge

    try:
        out = json.loads(assistant_content)
    except json.JSONDecodeError as e:
        return LabelCheck(False, f"json_parse_error:{type(e).__name__}")

    j = rule_based_judge(seed, out)
    chk = LabelCheck(
        keep=False,
        total=j.total,
        structural_validity=j.structural_validity,
        count_in_band=j.count_in_band,
    )

    if j.structural_validity < 2.0:
        chk.drop_reason = f"struct={j.structural_validity}"
        return chk
    if j.count_in_band < 2.0:
        chk.drop_reason = f"count_in_band={j.count_in_band}"
        return chk

    # kr_en lateral wrap-margin guard: a label whose az touches the wrap
    # boundary trains the model to do exactly that, which the judge then
    # rejects under structural_validity (consecutive-az-jump > pi).
    if (
        not no_kren_carveout
        and seed.get("category") == "kr_en"
        and seed.get("direction") == "lateral"
    ):
        try:
            sources = out if isinstance(out, list) else out.get("sources", [])
            for src in sources:
                for kf in src.get("keyframes", []):
                    if abs(float(kf.get("az", 0))) > math.pi - KREN_AZ_WRAP_MARGIN:
                        chk.drop_reason = (
                            f"kr_en_az_wrap_boundary:|az|={abs(float(kf['az'])):.4f}"
                        )
                        return chk
        except (TypeError, ValueError, AttributeError):
            chk.drop_reason = "kr_en_az_inspect_error"
            return chk

    chk.keep = True
    return chk


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="train_data_v3 → v4 strict filter")
    ap.add_argument("--in-path", type=pathlib.Path, default=DEFAULT_IN)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--audit", type=pathlib.Path, default=DEFAULT_AUDIT)
    ap.add_argument(
        "--per-seed-cap",
        type=int,
        default=50,
        help="Max records per seed_id; top-K by judge total. 0 = no cap.",
    )
    ap.add_argument(
        "--no-kren-carveout",
        action="store_true",
        help="Disable kr_en lateral wrap-margin guard (E1 falsification).",
    )
    args = ap.parse_args(argv)

    seeds = load_seeds()

    # Pass 1: evaluate every record, collect per-seed buckets.
    by_seed: dict[str, list[tuple[dict, LabelCheck]]] = defaultdict(list)
    drop_reasons: dict[str, int] = defaultdict(int)
    n_total = 0
    n_invalid_seed = 0

    with args.in_path.open() as f:
        for line in f:
            n_total += 1
            d = json.loads(line)
            prov = d.get("_provenance", {})
            sid = prov.get("seed_id", "")
            seed = seeds.get(sid)
            if not seed:
                n_invalid_seed += 1
                continue
            assistant = ""
            for m in d.get("messages", []):
                if m.get("role") == "assistant":
                    assistant = m.get("content", "")
                    break
            chk = evaluate_label(
                seed, assistant, no_kren_carveout=args.no_kren_carveout
            )
            by_seed[sid].append((d, chk))
            if not chk.keep:
                drop_reasons[chk.drop_reason] += 1

    # Pass 2: per-seed top-K + write output.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("")

    per_seed_audit: dict[str, dict] = {}
    n_kept = 0
    n_capped = 0

    with args.out.open("a") as f:
        for sid in sorted(by_seed):
            kept_records = [(d, c) for d, c in by_seed[sid] if c.keep]
            kept_records.sort(key=lambda x: -x[1].total)
            cap = args.per_seed_cap if args.per_seed_cap > 0 else len(kept_records)
            shipped = kept_records[:cap]
            capped = max(0, len(kept_records) - cap)
            n_capped += capped
            for d, _ in shipped:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                n_kept += 1
            per_seed_audit[sid] = {
                "category": seeds[sid].get("category"),
                "n_input": len(by_seed[sid]),
                "n_strict_pass": len(kept_records),
                "n_shipped": len(shipped),
                "n_capped": capped,
                "drop_reasons": {
                    r: sum(1 for _, c in by_seed[sid] if not c.keep and c.drop_reason == r)
                    for r in {c.drop_reason for _, c in by_seed[sid] if not c.keep}
                },
            }

    audit = {
        "in_path": str(args.in_path.relative_to(REPO_ROOT)),
        "out_path": str(args.out.relative_to(REPO_ROOT)),
        "per_seed_cap": args.per_seed_cap,
        "no_kren_carveout": args.no_kren_carveout,
        "n_total_input": n_total,
        "n_invalid_seed": n_invalid_seed,
        "n_strict_pass_total": sum(s["n_strict_pass"] for s in per_seed_audit.values()),
        "n_kept_after_cap": n_kept,
        "n_capped_total": n_capped,
        "drop_reasons_aggregate": dict(drop_reasons),
        "per_seed": per_seed_audit,
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False))

    # Console report.
    print(f"=== train_data_v3 → v4 surgery report ===", file=sys.stderr)
    print(f"  input:               {args.in_path}", file=sys.stderr)
    print(f"  output:              {args.out}", file=sys.stderr)
    print(f"  audit:               {args.audit}", file=sys.stderr)
    print(f"  per_seed_cap:        {args.per_seed_cap}", file=sys.stderr)
    print(f"  total input:         {n_total}", file=sys.stderr)
    print(f"  invalid seed:        {n_invalid_seed}", file=sys.stderr)
    print(f"  strict pass:         {audit['n_strict_pass_total']}", file=sys.stderr)
    print(f"  kept after cap:      {n_kept}", file=sys.stderr)
    print(f"  capped:              {n_capped}", file=sys.stderr)
    print(f"  drop reasons (agg):", file=sys.stderr)
    for r, n in sorted(drop_reasons.items(), key=lambda kv: -kv[1]):
        print(f"    {r:32s} {n}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

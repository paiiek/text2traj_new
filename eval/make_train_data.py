"""Convert synthesis audit JSONL(s) to training-format JSONL.

Audit format (synth_dataset.jsonl):
  {id, text, output, kept, judge_total, category, ...}

Training format (train_data.jsonl) expected by train/data.py DistillDataset:
  {messages: [{role:user, content:text}, {role:assistant, content:json_str}],
   _provenance: {id, seed_id, category, prompt_version}}

Only records with kept=True are included.

Usage:
  python eval/make_train_data.py
  python eval/make_train_data.py --input eval/synth_dataset.jsonl eval/synth_extra.jsonl
  python eval/make_train_data.py --out eval/train_data.jsonl --min-judge 7.0
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_INPUTS = [REPO_ROOT / "eval" / "synth_dataset.jsonl"]
DEFAULT_OUT = REPO_ROOT / "eval" / "train_data.jsonl"


def convert(records: list[dict], min_judge: float) -> list[dict]:
    out = []
    for r in records:
        if not r.get("kept"):
            continue
        score = r.get("judge_total")
        if score is not None and score < min_judge:
            continue
        output = r.get("output")
        if output is None:
            continue
        out.append({
            "messages": [
                {"role": "user", "content": r["text"]},
                {"role": "assistant", "content": json.dumps(output, ensure_ascii=False)},
            ],
            "_provenance": {
                "id": r.get("id"),
                "seed_id": r.get("seed_id"),
                "category": r.get("category"),
                "prompt_version": r.get("prompt_version"),
                "judge_total": score,
            },
        })
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit JSONL → training messages JSONL")
    ap.add_argument("--input", nargs="+", type=pathlib.Path, default=DEFAULT_INPUTS,
                    help="One or more audit JSONL files to merge.")
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT,
                    help="Output training JSONL path.")
    ap.add_argument("--min-judge", type=float, default=6.0,
                    help="Minimum judge_total score to include (default 6.0).")
    args = ap.parse_args(argv)

    all_records: list[dict] = []
    for path in args.input:
        if not path.exists():
            print(f"WARNING: input not found, skipping: {path}", file=sys.stderr)
            continue
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    all_records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"WARNING: bad JSON at {path}:{lineno}: {e}", file=sys.stderr)

    converted = convert(all_records, args.min_judge)

    # Deduplicate by id (last-write wins — extra synth overwrites if id differs)
    seen: dict[str, dict] = {}
    for rec in converted:
        rid = rec["_provenance"]["id"] or id(rec)
        seen[rid] = rec
    final = list(seen.values())

    # Stats
    cats: dict[str, int] = {}
    for rec in final:
        cat = rec["_provenance"].get("category", "?")
        cats[cat] = cats.get(cat, 0) + 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for rec in final:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"make_train_data: {len(all_records)} raw → {len(final)} training records",
          file=sys.stderr)
    print(f"  min_judge={args.min_judge}", file=sys.stderr)
    print(f"  by category: {dict(sorted(cats.items()))}", file=sys.stderr)
    print(f"  written: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

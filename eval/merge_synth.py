"""Merge synthesis JSONL files into a single training dataset.

Handles two input formats:
  - Training format (train_data_v2.jsonl): {messages, _provenance}
  - Raw synth format (synth_v3_*.jsonl): {id, text, output, judge_total, category, ...}

Superset rule: all records from --base are always preserved (regardless of
judge_total). New records from --extra are included only if judge_total >=
threshold. Deduplication by _provenance.id (last-write wins).

Usage:
  python eval/merge_synth.py \\
      --base eval/train_data_v2.jsonl \\
      --extra eval/synth_v3_kren.jsonl eval/synth_v3_edge.jsonl ... \\
      --out eval/train_data_v3.jsonl \\
      --threshold 7.0
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys


def _load_jsonl(path: pathlib.Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  WARN: skip malformed line {lineno} in {path}: {e}", file=sys.stderr)
    return records


def _is_training_format(rec: dict) -> bool:
    return "messages" in rec and "_provenance" in rec


def _to_training_format(rec: dict) -> dict | None:
    """Convert raw synth record to training format. Returns None if output missing."""
    output = rec.get("output")
    if output is None:
        return None
    text = rec.get("text", "")
    return {
        "messages": [
            {"role": "user", "content": text},
            {"role": "assistant", "content": json.dumps(output, ensure_ascii=False)},
        ],
        "_provenance": {
            "id": rec.get("id"),
            "seed_id": rec.get("seed_id"),
            "category": rec.get("category"),
            "prompt_version": rec.get("prompt_version"),
            "judge_total": rec.get("judge_total"),
        },
    }


def _record_id(rec: dict) -> str:
    if _is_training_format(rec):
        return str(rec["_provenance"].get("id") or id(rec))
    return str(rec.get("id") or id(rec))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge synthesis files into training JSONL")
    ap.add_argument("--base", type=pathlib.Path, required=True,
                    help="Base training file (all records kept, superset rule).")
    ap.add_argument("--extra", type=pathlib.Path, nargs="*", default=[],
                    help="Additional synthesis files (filtered by --threshold).")
    ap.add_argument("--out", type=pathlib.Path, required=True,
                    help="Output JSONL path.")
    ap.add_argument("--threshold", type=float, default=7.0,
                    help="Minimum judge_total for extra records (default 7.0).")
    args = ap.parse_args(argv)

    seen_ids: set[str] = set()
    output_records: list[dict] = []

    # --- Base file: all kept (superset rule) ---
    base_records = _load_jsonl(args.base)
    for rec in base_records:
        if not _is_training_format(rec):
            rec = _to_training_format(rec)
            if rec is None:
                continue
        rid = _record_id(rec)
        if rid not in seen_ids:
            seen_ids.add(rid)
            output_records.append(rec)
    print(f"Base: {len(base_records)} → {len(output_records)} kept (superset)", file=sys.stderr)

    # --- Extra files: filter by threshold ---
    for extra_path in (args.extra or []):
        if not extra_path.exists():
            print(f"  WARN: extra file not found, skipping: {extra_path}", file=sys.stderr)
            continue
        extra_records = _load_jsonl(extra_path)
        n_kept = n_filtered = n_dup = n_noout = 0
        for rec in extra_records:
            # Convert raw → training format if needed
            if not _is_training_format(rec):
                score = rec.get("judge_total", 0.0)
                if score < args.threshold:
                    n_filtered += 1
                    continue
                converted = _to_training_format(rec)
                if converted is None:
                    n_noout += 1
                    continue
                rec = converted
            else:
                score = rec.get("_provenance", {}).get("judge_total", 0.0)
                if score is not None and score < args.threshold:
                    n_filtered += 1
                    continue

            rid = _record_id(rec)
            if rid in seen_ids:
                n_dup += 1
                continue
            seen_ids.add(rid)
            output_records.append(rec)
            n_kept += 1

        status = (f"{extra_path.name}: {len(extra_records)} total → "
                  f"{n_kept} kept, {n_filtered} below threshold, "
                  f"{n_dup} dup, {n_noout} no-output")
        print(status, file=sys.stderr)

    # --- Write output ---
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for rec in output_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # --- Category summary ---
    by_cat: dict[str, int] = {}
    for rec in output_records:
        if _is_training_format(rec):
            cat = rec["_provenance"].get("category", "unknown")
        else:
            cat = rec.get("category", "unknown")
        by_cat[cat] = by_cat.get(cat, 0) + 1

    print(f"\nTotal: {len(output_records)} records → {args.out}", file=sys.stderr)
    for cat, cnt in sorted(by_cat.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {cnt}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

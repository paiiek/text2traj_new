#!/usr/bin/env python3
"""
C8 Decoding Sweep Orchestrator + Aggregator
Iterates 24 cells: T in [0.0,0.3,0.7,1.0] x P in [0.9,0.95] x R in [1.0,1.1,1.2]
Calls eval/run_phase6.py per cell as a subprocess.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PY = "/home/seung/miniforge3/bin/python3"

TEMPERATURES = [0.0, 0.3, 0.7, 1.0]
TOP_PS = [0.9, 0.95]
REP_PENALTIES = [1.0, 1.1, 1.2]

CELL_TIMEOUT = 450


def cell_tag(T, P, R):
    return f"T{T}_P{P}_R{R}"


def cell_json_path(out_dir: Path, T, P, R):
    return out_dir / f"run9_{cell_tag(T,P,R)}_r1exp.json"


def cell_summary_path(out_dir: Path, T, P, R):
    return out_dir / f"run9_{cell_tag(T,P,R)}_r1exp.summary.md"


def all_cells():
    for T in TEMPERATURES:
        for P in TOP_PS:
            for R in REP_PENALTIES:
                yield T, P, R


def build_cmd(adapter, T, P, R, out_dir):
    out_json = cell_json_path(out_dir, T, P, R)
    out_summary = cell_summary_path(out_dir, T, P, R)
    cmd = [
        PY, "eval/run_phase6.py",
        "--adapter-path", adapter,
        "--base-model", "Qwen/Qwen2.5-3B-Instruct",
        "--max-new-tokens", "1536",
        "--fixture-path", "tests/fixtures/ood_prompts_r1_expansion.json",
        "--out", str(out_json),
        "--summary-out", str(out_summary),
        "--temperature", str(T),
        "--top-p", str(P),
        "--repetition-penalty", str(R),
    ]
    if T > 0.0:
        cmd.append("--do-sample")
    return cmd


def gpu_preflight():
    try:
        result = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10
        )
        used = int(result.stdout.strip())
        if used > 1000:
            print(f"ABORT: GPU0 memory.used={used} MiB > 1000 MiB threshold. "
                  f"Another process is using the GPU.", file=sys.stderr)
            sys.exit(1)
        print(f"[preflight] GPU0 memory.used={used} MiB — OK")
    except Exception as e:
        print(f"[preflight] nvidia-smi failed: {e}. Aborting for safety.", file=sys.stderr)
        sys.exit(1)


def wilson_lcb_95(k, n):
    """95% Wilson score lower confidence bound for k/n proportion."""
    if n == 0:
        return 0.0
    z = 1.96
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, center - margin)


def compute_multi_track_ratio(results):
    total = len(results)
    if total == 0:
        return 0.0, 0.0
    multi = sum(
        1 for r in results
        if isinstance(r.get("output"), list) and len(r["output"]) >= 2
    )
    ratio = multi / total
    lcb = wilson_lcb_95(multi, total)
    return ratio, lcb


def compute_kf_stats(results):
    kf_counts = []
    for r in results:
        output = r.get("output")
        if isinstance(output, list):
            kf_counts.append(len(output))
        elif isinstance(output, dict):
            # single-track dict — count keyframes
            kf = output.get("keyframes", [])
            kf_counts.append(len(kf))
        else:
            kf_counts.append(0)
    if not kf_counts:
        return 0.0, 0.0, 0.0
    kf_counts.sort()
    mean = sum(kf_counts) / len(kf_counts)
    n = len(kf_counts)
    p05 = kf_counts[max(0, int(0.05 * n) - 1)]
    p95 = kf_counts[min(n - 1, int(0.95 * n))]
    return mean, p05, p95


def aggregate(out_dir: Path, log_path: Path):
    rows = []
    log_lines = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            for T in TEMPERATURES:
                for P in TOP_PS:
                    for R in REP_PENALTIES:
                        tag = cell_tag(T, P, R)
                        if f"cell={tag}" in line:
                            log_lines[tag] = line

    for T, P, R in all_cells():
        tag = cell_tag(T, P, R)
        json_path = cell_json_path(out_dir, T, P, R)

        # Extract wall_s from log
        wall_s = None
        log_line = log_lines.get(tag, "")
        if "wall_s=" in log_line:
            try:
                wall_s = float(log_line.split("wall_s=")[1].split()[0])
            except Exception:
                pass

        if not json_path.exists():
            rows.append({
                "T": T, "P": P, "R": R, "pass_rate": None,
                "wilson_lcb_95": None, "multi_track_ratio": None,
                "multi_track_ratio_wilson_lcb_95": None,
                "mean_kf_count": None, "kf_count_p05_p95": None,
                "kr_en_pass": None, "n_errors": None,
                "wall_s": wall_s, "status": "missing"
            })
            continue

        try:
            data = json.loads(json_path.read_text())
        except Exception:
            rows.append({
                "T": T, "P": P, "R": R, "pass_rate": None,
                "wilson_lcb_95": None, "multi_track_ratio": None,
                "multi_track_ratio_wilson_lcb_95": None,
                "mean_kf_count": None, "kf_count_p05_p95": None,
                "kr_en_pass": None, "n_errors": None,
                "wall_s": wall_s, "status": "parse_error"
            })
            continue

        rb = data.get("rule_based", {})
        pass_rate = rb.get("pass_rate", 0.0)
        n_total = rb.get("n_total", 20)
        n_pass = rb.get("n_pass", 0)
        if n_pass == 0 and pass_rate > 0:
            n_pass = round(pass_rate * n_total)
        lcb = wilson_lcb_95(n_pass, n_total)

        results = data.get("results", [])
        n_errors = sum(1 for r in results if r.get("status") == "error")

        mtr, mtr_lcb = compute_multi_track_ratio(results)
        mean_kf, p05_kf, p95_kf = compute_kf_stats(results)

        kr_en = rb.get("kr_en_pass", None)
        if kr_en is None:
            kr_en_data = data.get("kr_en", {})
            kr_en = kr_en_data.get("pass_rate", None)

        # Get wall_s from JSON if not in log
        if wall_s is None:
            wall_s = data.get("wall_clock_sec", None)

        # Determine status from log
        status = "ok"
        if "timeout" in log_line:
            status = "timeout"
        elif "error" in log_line.lower() and "n_errors" not in log_line:
            status = "error"

        rows.append({
            "T": T, "P": P, "R": R,
            "pass_rate": pass_rate,
            "wilson_lcb_95": round(lcb, 3),
            "multi_track_ratio": round(mtr, 3),
            "multi_track_ratio_wilson_lcb_95": round(mtr_lcb, 3),
            "mean_kf_count": round(mean_kf, 2),
            "kf_count_p05_p95": f"{p05_kf}/{p95_kf}",
            "kr_en_pass": kr_en,
            "n_errors": n_errors,
            "wall_s": round(wall_s, 1) if wall_s is not None else None,
            "status": status,
        })

    # Verdict
    pass_gate = any(
        r["pass_rate"] is not None and r["multi_track_ratio"] is not None
        and r["pass_rate"] >= 0.75 and r["multi_track_ratio"] >= 0.15
        for r in rows
    )
    partial_gate = any(
        r["pass_rate"] is not None and r["pass_rate"] >= 0.75
        for r in rows
    ) or any(
        r["multi_track_ratio"] is not None and r["multi_track_ratio"] >= 0.15
        for r in rows
    )

    if pass_gate:
        verdict = "PASS"
    elif partial_gate:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    # Best cells
    valid = [r for r in rows if r["pass_rate"] is not None]
    best_pr = max(valid, key=lambda r: r["pass_rate"]) if valid else None
    valid_mtr = [r for r in rows if r["multi_track_ratio"] is not None]
    best_mtr = max(valid_mtr, key=lambda r: r["multi_track_ratio"]) if valid_mtr else None

    # Internal consistency check: T=0 cells with same R should be identical across P
    consistency_warnings = []
    for R in REP_PENALTIES:
        cells_t0 = []
        for P in TOP_PS:
            jp = cell_json_path(out_dir, 0.0, P, R)
            if jp.exists():
                try:
                    d = json.loads(jp.read_text())
                    cells_t0.append((P, d.get("results", [])))
                except Exception:
                    pass
        if len(cells_t0) == 2:
            # Compare output arrays
            outs_0 = [r.get("output") for r in cells_t0[0][1]]
            outs_1 = [r.get("output") for r in cells_t0[1][1]]
            if outs_0 != outs_1:
                consistency_warnings.append(
                    f"WARNING: T=0.0, R={R}: P=0.9 and P=0.95 outputs differ "
                    f"(greedy should be top_p-invariant)"
                )

    # Build markdown
    lines = []
    lines.append(f"**Verdict: {verdict}**")
    lines.append("")
    if best_pr:
        lines.append(
            f"**Best cell (pass_rate)**: T={best_pr['T']}, P={best_pr['P']}, "
            f"R={best_pr['R']} → pass_rate={best_pr['pass_rate']:.3f}, "
            f"multi_track_ratio={best_pr['multi_track_ratio']:.3f}"
        )
    if best_mtr and (best_pr is None or
                     (best_mtr['T'], best_mtr['P'], best_mtr['R']) !=
                     (best_pr['T'], best_pr['P'], best_pr['R'])):
        lines.append(
            f"**Best cell (multi_track_ratio)**: T={best_mtr['T']}, P={best_mtr['P']}, "
            f"R={best_mtr['R']} → pass_rate={best_mtr['pass_rate']:.3f}, "
            f"multi_track_ratio={best_mtr['multi_track_ratio']:.3f}"
        )
    lines.append("")

    if consistency_warnings:
        for w in consistency_warnings:
            lines.append(f"> {w}")
        lines.append("")

    # Table
    header = ("| T | P | R | pass_rate | wilson_lcb_95 | multi_track_ratio | "
              "multi_track_ratio_wilson_lcb_95 | mean_kf_count | kf_count_p05_p95 | "
              "kr_en_pass | n_errors | wall_s | status |")
    sep = ("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    lines.append(header)
    lines.append(sep)
    for r in rows:
        pr = f"{r['pass_rate']:.3f}" if r['pass_rate'] is not None else "—"
        lcb = f"{r['wilson_lcb_95']:.3f}" if r['wilson_lcb_95'] is not None else "—"
        mtr = f"{r['multi_track_ratio']:.3f}" if r['multi_track_ratio'] is not None else "—"
        mtr_lcb = (f"{r['multi_track_ratio_wilson_lcb_95']:.3f}"
                   if r['multi_track_ratio_wilson_lcb_95'] is not None else "—")
        mkf = f"{r['mean_kf_count']:.2f}" if r['mean_kf_count'] is not None else "—"
        kfp = r['kf_count_p05_p95'] or "—"
        kr = f"{r['kr_en_pass']:.3f}" if r['kr_en_pass'] is not None else "—"
        ne = str(r['n_errors']) if r['n_errors'] is not None else "—"
        ws = f"{r['wall_s']:.1f}" if r['wall_s'] is not None else "—"
        st = r['status']
        lines.append(
            f"| {r['T']} | {r['P']} | {r['R']} | {pr} | {lcb} | {mtr} | "
            f"{mtr_lcb} | {mkf} | {kfp} | {kr} | {ne} | {ws} | {st} |"
        )

    lines.append("")
    lines.append(
        "> n=20 → Wilson LCB envelope ±0.10 (pass_rate) and ±0.10 (multi_track_ratio); "
        "per-config swings within these bands are not signal. "
        "Both `pass_rate` and `multi_track_ratio` carry Wilson LCB columns as disclosure — "
        "the official verdict gate (§4.3) remains point-estimate (Position B)."
    )

    summary_path = REPO_ROOT / "eval" / "c8_summary.md"
    summary_path.write_text("\n".join(lines) + "\n")
    print(f"[aggregate] Wrote {summary_path}")
    print(f"[aggregate] Verdict: {verdict}")
    if best_pr:
        print(f"[aggregate] Best cell (pass_rate): T={best_pr['T']} P={best_pr['P']} "
              f"R={best_pr['R']} pass_rate={best_pr['pass_rate']:.3f} "
              f"mtr={best_pr['multi_track_ratio']:.3f}")
    return verdict, best_pr, best_mtr, rows


def run_sweep(args):
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = REPO_ROOT / args.log
    log_path.parent.mkdir(parents=True, exist_ok=True)

    gpu_preflight()

    cells = list(all_cells())

    with open(log_path, "a") as logf:
        for i, (T, P, R) in enumerate(cells):
            tag = cell_tag(T, P, R)
            cmd = build_cmd(args.adapter, T, P, R, out_dir)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT)
            env["CUDA_VISIBLE_DEVICES"] = "0"

            print(f"\n[{i+1}/{len(cells)}] Cell {tag}")
            print("  CMD:", " ".join(cmd))

            t0 = time.time()
            status = "ok"
            pass_rate = None
            mtr = None

            try:
                result = subprocess.run(
                    cmd, cwd=str(REPO_ROOT), env=env,
                    timeout=CELL_TIMEOUT,
                    capture_output=False
                )
                if result.returncode != 0:
                    status = "error"
            except subprocess.TimeoutExpired:
                status = "timeout"
                print(f"  [TIMEOUT] Cell {tag} exceeded {CELL_TIMEOUT}s")

            wall_s = time.time() - t0

            # Read result if available
            jp = cell_json_path(out_dir, T, P, R)
            if jp.exists() and status == "ok":
                try:
                    data = json.loads(jp.read_text())
                    pass_rate = data.get("rule_based", {}).get("pass_rate")
                    results = data.get("results", [])
                    multi = sum(
                        1 for r in results
                        if isinstance(r.get("output"), list) and len(r["output"]) >= 2
                    )
                    mtr = multi / len(results) if results else 0.0
                except Exception:
                    pass

            ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
            pr_str = f"{pass_rate:.3f}" if pass_rate is not None else "null"
            mtr_str = f"{mtr:.3f}" if mtr is not None else "null"
            log_line = (f"[{ts}] cell={tag} wall_s={wall_s:.1f} "
                        f"pass_rate={pr_str} multi_track_ratio={mtr_str} status={status}\n")
            logf.write(log_line)
            logf.flush()
            print(f"  Done: wall={wall_s:.1f}s pass_rate={pr_str} mtr={mtr_str} status={status}")

    print("\n[sweep] All cells complete. Running aggregator...")
    aggregate(out_dir, log_path)


def main():
    ap = argparse.ArgumentParser(description="C8 Decoding Sweep")
    ap.add_argument("--adapter", default="train/adapters/run9/final_epoch3")
    ap.add_argument("--out-dir", default="eval/results_c8")
    ap.add_argument("--log", default=".omc/state/c8_sweep.log")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print all 24 commands without executing")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="Only run aggregation on existing results")
    args = ap.parse_args()

    if args.dry_run:
        out_dir = REPO_ROOT / args.out_dir
        print(f"DRY RUN — {len(list(all_cells()))} cells:")
        for i, (T, P, R) in enumerate(all_cells(), 1):
            cmd = build_cmd(args.adapter, T, P, R, out_dir)
            env_prefix = f"PYTHONPATH={REPO_ROOT} CUDA_VISIBLE_DEVICES=0"
            print(f"\n  [{i:02d}] {env_prefix} {' '.join(cmd)}")
        return

    if args.aggregate_only:
        out_dir = REPO_ROOT / args.out_dir
        log_path = REPO_ROOT / args.log
        aggregate(out_dir, log_path)
        return

    run_sweep(args)


if __name__ == "__main__":
    main()

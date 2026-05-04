#!/usr/bin/env bash
# v2 Phase 4 §4 — autonomous run7 pipeline.
#
# Chained behind run7_launch_single.sh:
#   1) wait for train/adapters/<TAG>/final_epoch3 to appear
#   2) run eval/run_phase6.py with full AC sweep (lenient parser hardcoded,
#      max-new-tokens=1536, --llm-judge)
#   3) compute held-out subset pass-rate (R1: 8 truly OOD prompts)
#   4) emit eval/results_phase6_<TAG>.summary.md and append a held-out block
#
# Usage:
#   bash eval/run7_pipeline.sh run7-A
#
# Designed to run as a child of nohup so it survives session disconnect.

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <tag>  (e.g. run7-A | run7-D)" >&2
  exit 64
fi

TAG="$1"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ADAPTER_DIR="train/adapters/${TAG}/final_epoch3"
OUT_JSON="eval/results_phase6_${TAG}.json"
OUT_SUMMARY="eval/results_phase6_${TAG}.summary.md"
PIPELINE_LOG="eval/logs/${TAG}_pipeline.log"
mkdir -p eval/logs

PY="/home/seung/miniforge3/bin/python3"
TRAIN_PID_FILE=".omc/state/${TAG}.pid"

log() { echo "[pipeline:${TAG}] $(date -Iseconds) $*" | tee -a "$PIPELINE_LOG" >&2 ; }

log "wait for adapter at $ADAPTER_DIR"

# Wait for training. Cap at 12h.
DEADLINE=$(( $(date +%s) + 12*3600 ))
while [ ! -f "$ADAPTER_DIR/adapter_model.safetensors" ]; do
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    log "FATAL: deadline 12h exceeded waiting for $ADAPTER_DIR"
    exit 4
  fi
  if [ -f "$TRAIN_PID_FILE" ]; then
    PID=$(cat "$TRAIN_PID_FILE")
    if ! ps -p "$PID" >/dev/null 2>&1; then
      # Training process gone but adapter not produced → check once more then bail.
      sleep 5
      if [ ! -f "$ADAPTER_DIR/adapter_model.safetensors" ]; then
        log "FATAL: train pid $PID gone but no $ADAPTER_DIR/adapter_model.safetensors"
        exit 5
      fi
    fi
  fi
  sleep 60
done
log "adapter ready: $ADAPTER_DIR"

# Run eval. Pin output paths (R2 — never default to plain results_phase6.json).
log "running eval/run_phase6.py"
PYTHONPATH="$REPO_ROOT" "$PY" eval/run_phase6.py \
  --adapter-path "$ADAPTER_DIR" \
  --base-model "Qwen/Qwen2.5-3B-Instruct" \
  --max-new-tokens 1536 \
  --llm-judge \
  --out "$OUT_JSON" \
  --summary-out "$OUT_SUMMARY" \
  >> "$PIPELINE_LOG" 2>&1
log "eval complete → $OUT_JSON"

# Held-out gate (R1). 8 truly OOD prompts vs run6 baseline 5/8.
"$PY" - <<PY
import json, pathlib
held = {"ood-meta-05","ood-long-02","ood-kren-02","ood-poet-01",
        "ood-poet-03","ood-poet-05","ood-edge-02","ood-edge-04"}
data = json.loads(pathlib.Path("$OUT_JSON").read_text())
results = data.get("results", [])
hits = [r for r in results if r.get("id") in held]
n_pass = sum(1 for r in hits if r.get("rule_pass"))
n = len(hits)
gate = "PASS" if n_pass >= 6 else "FAIL"

# Per-prompt detail
lines = []
lines.append("")
lines.append("## Held-out subset (R1 contamination gate)")
lines.append("")
lines.append(f"- IDs: 8 truly held-out (not in synth seed pool).")
lines.append(f"- run7 held_out_pass: **{n_pass}/{n}**  (run6 baseline: 5/8; gate ≥ 6/8 → {gate})")
lines.append("")
lines.append("| id | category | rule_score | pass |")
lines.append("|---|---|---:|:---:|")
for hid in sorted(held):
    r = next((x for x in results if x.get("id")==hid), None)
    if r is None:
        lines.append(f"| {hid} | ? | — | — |")
    else:
        score = r.get("rule_score")
        score_str = "—" if score is None else f"{score:.2f}"
        passed = "PASS" if r.get("rule_pass") else "fail"
        lines.append(f"| {hid} | {r.get('category','?')} | {score_str} | {passed} |")
lines.append("")
lines.append(f"**Held-out gate: {gate}**")
lines.append("")

p = pathlib.Path("$OUT_SUMMARY")
p.write_text(p.read_text() + "\n".join(lines))
print(f"held_out_pass={n_pass}/{n} gate={gate}")
PY

log "pipeline complete for ${TAG}"

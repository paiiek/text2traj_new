#!/usr/bin/env bash
# v2 Phase 4 §5 Step 4 (E3) — eval 3 adapters on R1' expansion (n=20).
#
# Outputs:
#   eval/results_phase6_run6_r1exp.json
#   eval/results_phase6_run7-A_r1exp.json
#   eval/results_phase6_run7-D_r1exp.json
# (no LLM judge: rule-only AC-1' gate)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PY="/home/seung/miniforge3/bin/python3"
LOG_DIR="eval/logs"
mkdir -p "$LOG_DIR"

FIXTURE="tests/fixtures/ood_prompts_r1_expansion.json"

run_one() {
  local TAG="$1"
  local ADAPTER="train/adapters/${TAG}/final_epoch3"
  local OUT_JSON="eval/results_phase6_${TAG}_r1exp.json"
  local OUT_SUMMARY="eval/results_phase6_${TAG}_r1exp.summary.md"
  local LOG="${LOG_DIR}/${TAG}_r1exp.log"

  echo "[$(date -Iseconds)] === ${TAG} on R1' expansion (n=20) ===" | tee -a "$LOG"
  PYTHONPATH="$REPO_ROOT" CUDA_VISIBLE_DEVICES=0 "$PY" eval/run_phase6.py \
    --adapter-path "$ADAPTER" \
    --base-model "Qwen/Qwen2.5-3B-Instruct" \
    --max-new-tokens 1536 \
    --fixture-path "$FIXTURE" \
    --out "$OUT_JSON" \
    --summary-out "$OUT_SUMMARY" \
    >> "$LOG" 2>&1
  echo "[$(date -Iseconds)] ${TAG} done → $OUT_JSON" | tee -a "$LOG"
}

run_one "run7-D"
run_one "run7-A"
run_one "run6"

echo "[$(date -Iseconds)] all 3 adapters done"

#!/usr/bin/env bash
# v2 Phase 4 §5 Step 1 (Option E') — eval run9 on R1' expansion (n=20).
#
# Output:
#   eval/results_phase6_run9_r1exp.json
#   eval/results_phase6_run9_r1exp.summary.md
# Acceptance gate (per plan r11 Step 1):
#   prompt-level recovery ≥ 3 of {ood-r1exp-poet-04, ood-r1exp-meta-01,
#   ood-r1exp-meta-03, ood-r1exp-poet-05, ood-r1exp-meta-05,
#   ood-r1exp-meta-06, ood-r1exp-kren-01}.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PY="/home/seung/miniforge3/bin/python3"
LOG_DIR="eval/logs"
mkdir -p "$LOG_DIR"

TAG="${1:-run9}"
ADAPTER="train/adapters/${TAG}/final_epoch3"
FIXTURE="tests/fixtures/ood_prompts_r1_expansion.json"
OUT_JSON="eval/results_phase6_${TAG}_r1exp.json"
OUT_SUMMARY="eval/results_phase6_${TAG}_r1exp.summary.md"
LOG="${LOG_DIR}/${TAG}_r1exp.log"

if [ ! -d "$ADAPTER" ]; then
  echo "FATAL: adapter not found at $ADAPTER" >&2
  exit 1
fi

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

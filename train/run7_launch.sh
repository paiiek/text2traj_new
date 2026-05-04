#!/usr/bin/env bash
# v2 Phase 4 §4 — run7 launch script (3B QLoRA on train_data_v4.jsonl).
#
# Single-variable delta from run6:
#   data: train_data_v3.jsonl (1488) → train_data_v4.jsonl (1008, strict-filtered)
# Everything else identical to run6 (same model, lr, epochs, lora r/α, batch, grad_accum).
#
# Memory requirement: ~9 GB peak on a single RTX 2080 Ti (4-bit Qwen2.5-3B + LoRA r=16
# + grad ckpt + AdamW on LoRA params + batch=1 grad_accum=8 + max_len=2048).
# Verify GPU has >= 9 GB free before invoking.
#
# Usage:
#   bash train/run7_launch.sh                  # foreground, prints to terminal
#   nohup bash train/run7_launch.sh >train/adapters/run7/_training.log 2>&1 &
#
# Estimated wall time: ~5-7 hours (1008 records × 3 epochs / batch=1 / grad_accum=8
#   ≈ 378 optimizer steps; ~50 sec/step on 2080 Ti = ~5.3 h. Includes adapter saves.)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUTPUT_DIR="train/adapters/run7"
DATA="eval/train_data_v4.jsonl"

mkdir -p "$OUTPUT_DIR"

# Pre-flight checks.
if [ ! -f "$DATA" ]; then
  echo "FATAL: $DATA not found" >&2
  exit 1
fi
N_RECORDS=$(wc -l < "$DATA")
if [ "$N_RECORDS" -lt 800 ]; then
  echo "FATAL: $DATA has only $N_RECORDS records (expected ~1008)" >&2
  exit 1
fi
echo "[run7] data: $DATA  records: $N_RECORDS"

# GPU availability check.
FREE_MB=$(/home/seung/miniforge3/bin/python3 -c "
import torch
if not torch.cuda.is_available():
    print(0); exit()
free, _ = torch.cuda.mem_get_info(0)
print(int(free / 1e6))
")
echo "[run7] GPU0 free: ${FREE_MB} MiB"
if [ "$FREE_MB" -lt 9000 ]; then
  echo "WARN: GPU0 free=${FREE_MB} MiB < 9000 MiB threshold; OOM likely." >&2
  echo "      Continue anyway? Set RUN7_FORCE=1 to override." >&2
  if [ "${RUN7_FORCE:-0}" != "1" ]; then
    exit 2
  fi
fi

PYTHONPATH="$REPO_ROOT" /home/seung/miniforge3/bin/python3 -m train.distill \
  --data "$DATA" \
  --model-id "Qwen/Qwen2.5-3B-Instruct" \
  --output-dir "$OUTPUT_DIR" \
  --lora-r 16 \
  --lora-alpha 32 \
  --max-length 2048 \
  --batch-size 1 \
  --grad-accum 8 \
  --lr-warmup 5e-5 \
  --lr-main 1e-4 \
  --epochs 3 \
  --save-steps 50 \
  --seed 42 \
  --wandb-project claude-text2traj \
  --wandb-run-name run7-v4-strict-filter

echo "[run7] training complete → $OUTPUT_DIR/final_epoch3"

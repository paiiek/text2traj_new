#!/usr/bin/env bash
# v2 Phase 4 §4 — single-GPU run7 launch wrapper.
#
# Parameterized variant of train/run7_launch.sh that takes (tag, data_path) as
# positional args, used to run run7-A (v4) and run7-D (v5) sequentially on a
# single GPU when GPU contention prevents the parallel launcher.
#
# Hyperparams identical to run6/run7 (3B QLoRA, lr=1e-4, 3 epochs, LoRA r=16/α=32,
# batch=1, grad_accum=8). Single-variable delta vs run6 = data only.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=1 bash train/run7_launch_single.sh run7-A eval/train_data_v4.jsonl
#   CUDA_VISIBLE_DEVICES=1 bash train/run7_launch_single.sh run7-D eval/train_data_v5.jsonl
#
# Memory: ~9 GB peak. Pre-flight refuses below 9 GB free unless RUN7_FORCE=1.
# Note: with CUDA_VISIBLE_DEVICES set, torch sees the visible GPU as index 0.

set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <tag> <data_path>" >&2
  echo "  e.g.: CUDA_VISIBLE_DEVICES=1 $0 run7-A eval/train_data_v4.jsonl" >&2
  exit 64
fi

TAG="$1"
DATA="$2"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUTPUT_DIR="train/adapters/${TAG}"
WANDB_RUN="${TAG}-single-gpu"

mkdir -p "$OUTPUT_DIR"

# Pre-flight: data file present and non-trivial.
if [ ! -f "$DATA" ]; then
  echo "FATAL: $DATA not found" >&2
  exit 1
fi
N_RECORDS=$(wc -l < "$DATA")
if [ "$N_RECORDS" -lt 800 ]; then
  echo "FATAL: $DATA has only $N_RECORDS records (expected ~1000)" >&2
  exit 1
fi
echo "[${TAG}] data: $DATA  records: $N_RECORDS"
echo "[${TAG}] output: $OUTPUT_DIR"
echo "[${TAG}] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"

# GPU availability check (visible device index 0 under CUDA_VISIBLE_DEVICES).
FREE_MB=$(/home/seung/miniforge3/bin/python3 -c "
import torch
if not torch.cuda.is_available():
    print(0); exit()
free, _ = torch.cuda.mem_get_info(0)
print(int(free / 1e6))
")
echo "[${TAG}] visible GPU free: ${FREE_MB} MiB"
if [ "$FREE_MB" -lt 9000 ]; then
  echo "WARN: visible GPU free=${FREE_MB} MiB < 9000 MiB threshold; OOM likely." >&2
  echo "      Set RUN7_FORCE=1 to override." >&2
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
  --wandb-run-name "$WANDB_RUN"

echo "[${TAG}] training complete → $OUTPUT_DIR/final_epoch3"

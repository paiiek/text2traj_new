#!/usr/bin/env bash
# v2 Tree-2 Track A — run11 single-GPU launch wrapper.
#
# Single-variable delta from run9 (the post-r10 best held-out adapter):
#   (lora_r, target_modules): (16, q_proj+v_proj) -> (32, all-linear)
# Data unchanged: eval/train_data_v6.jsonl (1250 records, +multi_kf carve).
# All other hyperparams identical to run7/run9: 3B QLoRA, lr=1e-4, 3 epochs,
# lora_alpha=32, batch=1, grad_accum=8, max_length=2048, seed=42.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash train/run11_launch.sh             # full SFT
#   CUDA_VISIBLE_DEVICES=0 RUN11_LIMIT=8 bash train/run11_launch.sh  # OOM canary
#   RUN11_FALLBACK=qv  CUDA_VISIBLE_DEVICES=0 bash train/run11_launch.sh
#       # fallback A': r=32 + q,v only (drop all-linear) per plan R3.
#
# Memory: untested on r=32+all-linear. RTX 2080 Ti 11.5GB.
# Pre-flight refuses below 10000 MiB free unless RUN11_FORCE=1.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

TAG="run11"
DATA="eval/train_data_v6.jsonl"
OUTPUT_DIR="train/adapters/${TAG}"
WANDB_RUN="${TAG}-r32-all-linear"

if [ "${RUN11_FALLBACK:-}" = "qv" ]; then
  TARGET_MODULES="q_proj,v_proj"
  WANDB_RUN="${TAG}-r32-qv-fallback"
  OUTPUT_DIR="train/adapters/${TAG}-fallback-qv"
else
  TARGET_MODULES="all-linear"
fi

mkdir -p "$OUTPUT_DIR"

if [ ! -f "$DATA" ]; then
  echo "FATAL: $DATA not found" >&2
  exit 1
fi
N_RECORDS=$(wc -l < "$DATA")
if [ "$N_RECORDS" -lt 1000 ]; then
  echo "FATAL: $DATA has only $N_RECORDS records (expected >=1000)" >&2
  exit 1
fi
echo "[${TAG}] data: $DATA  records: $N_RECORDS"
echo "[${TAG}] output: $OUTPUT_DIR"
echo "[${TAG}] target_modules: $TARGET_MODULES"
echo "[${TAG}] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"

FREE_MB=$(/home/seung/miniforge3/bin/python3 -c "
import torch
if not torch.cuda.is_available():
    print(0); exit()
free, _ = torch.cuda.mem_get_info(0)
print(int(free / 1e6))
")
echo "[${TAG}] visible GPU free: ${FREE_MB} MiB"
THRESHOLD=10000
if [ "$FREE_MB" -lt "$THRESHOLD" ]; then
  echo "WARN: visible GPU free=${FREE_MB} MiB < ${THRESHOLD} MiB threshold; OOM likely on r=32+all-linear." >&2
  echo "      Set RUN11_FORCE=1 to override, or set RUN11_FALLBACK=qv for r=32+q,v fallback." >&2
  if [ "${RUN11_FORCE:-0}" != "1" ]; then
    exit 2
  fi
fi

LIMIT_ARG=""
if [ -n "${RUN11_LIMIT:-}" ]; then
  LIMIT_ARG="--limit ${RUN11_LIMIT}"
  echo "[${TAG}] CANARY mode: limit=${RUN11_LIMIT} epochs=1 save-steps=999"
  EPOCHS=1
  SAVE_STEPS=999
else
  EPOCHS=3
  SAVE_STEPS=50
fi

PYTHONPATH="$REPO_ROOT" /home/seung/miniforge3/bin/python3 -m train.distill \
  --data "$DATA" \
  --model-id "Qwen/Qwen2.5-3B-Instruct" \
  --output-dir "$OUTPUT_DIR" \
  --lora-r 32 \
  --lora-alpha 32 \
  --target-modules "$TARGET_MODULES" \
  --max-length 2048 \
  --batch-size 1 \
  --grad-accum 8 \
  --lr-warmup 5e-5 \
  --lr-main 1e-4 \
  --epochs ${EPOCHS} \
  --save-steps ${SAVE_STEPS} \
  --seed 42 \
  ${LIMIT_ARG} \
  --wandb-project claude-text2traj \
  --wandb-run-name "$WANDB_RUN"

echo "[${TAG}] training complete -> $OUTPUT_DIR/final_epoch${EPOCHS}"

#!/usr/bin/env bash
# v2 Phase 4 §4 — parallel run7-A (v4) + run7-D (v5) launcher.
#
# Launches two independent QLoRA training runs on separate GPUs to compare
# the strict-filter-only (v4) vs strict-filter + manual-seed-augmented (v5)
# paths.
#
#   GPU0 → run7-A on train_data_v4.jsonl (1008 records, strict filter only)
#   GPU1 → run7-D on train_data_v5.jsonl (1098 records, v4 + 90 manual seeds)
#
# Each requires ~9 GB free; refuses to launch otherwise unless RUN7_FORCE=1.
# Logs go to train/adapters/run7-{A,D}/_training.log.
#
# Usage:
#   bash train/run7_launch_parallel.sh           # foreground status, both train in bg
#   tail -f train/adapters/run7-A/_training.log  # follow A
#   tail -f train/adapters/run7-D/_training.log  # follow D

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PY="/home/seung/miniforge3/bin/python3"

# Pre-flight: check both GPUs.
gpu_free_mib() {
  local gpu_id=$1
  $PY -c "
import torch
free, _ = torch.cuda.mem_get_info($gpu_id)
print(int(free / 1e6))
"
}

GPU0_FREE=$(gpu_free_mib 0)
GPU1_FREE=$(gpu_free_mib 1)
echo "[parallel] GPU0 free: ${GPU0_FREE} MiB"
echo "[parallel] GPU1 free: ${GPU1_FREE} MiB"

if [ "${RUN7_FORCE:-0}" != "1" ]; then
  if [ "$GPU0_FREE" -lt 9000 ] || [ "$GPU1_FREE" -lt 9000 ]; then
    echo "ABORT: both GPUs need >= 9000 MiB free; set RUN7_FORCE=1 to override." >&2
    exit 2
  fi
fi

# Ensure data files exist.
for f in eval/train_data_v4.jsonl eval/train_data_v5.jsonl; do
  if [ ! -f "$f" ]; then
    echo "FATAL: $f not found" >&2
    exit 1
  fi
done

mkdir -p train/adapters/run7-A train/adapters/run7-D

launch_run() {
  local tag=$1 gpu=$2 data=$3 outdir=$4 wandb_name=$5
  echo "[parallel] launching ${tag} on GPU${gpu} ($data → $outdir)"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH="$REPO_ROOT" nohup $PY -m train.distill \
    --data "$data" \
    --model-id "Qwen/Qwen2.5-3B-Instruct" \
    --output-dir "$outdir" \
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
    --wandb-run-name "$wandb_name" \
    >"$outdir/_training.log" 2>&1 &
  echo "[parallel] ${tag} pid=$!"
}

launch_run "run7-A" 0 "eval/train_data_v4.jsonl" "train/adapters/run7-A" "run7-A-v4-strict-filter"
launch_run "run7-D" 1 "eval/train_data_v5.jsonl" "train/adapters/run7-D" "run7-D-v5-strict-plus-manual"

echo
echo "[parallel] both runs launched. monitor with:"
echo "  tail -f train/adapters/run7-A/_training.log"
echo "  tail -f train/adapters/run7-D/_training.log"
echo "[parallel] expected wall: ~5-7 hours each (parallel, so ~5-7 h total)."

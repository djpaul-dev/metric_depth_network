#!/bin/bash
# Generic DA-V2 vits metric training on list files (see dataset/ddad.py for the line format).
# Required env: EXP TRAIN_LIST VAL_LIST INIT   Optional: EPOCHS BS LR WORKERS EXTRA
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MD=$ROOT/Depth-Anything-V2/metric_depth
SAVE=$ROOT/exp/$EXP
mkdir -p "$SAVE"
cd "$MD"
NCCL_IB_DISABLE=1 NCCL_NET=Socket "$ROOT/.venv/bin/torchrun" --nproc_per_node=1 --master_port=${PORT:-20596} train.py \
  --dataset ddad --encoder vits --train-list "$TRAIN_LIST" --val-list "$VAL_LIST" \
  --pretrained-from "$INIT" --load-full --max-depth 80 --img-size 518 \
  --epochs ${EPOCHS:-2} --bs ${BS:-8} --lr ${LR:-0.000005} \
  --amp --num-workers ${WORKERS:-6} --save-every-epoch ${EXTRA:-} \
  --save-path "$SAVE" 2>&1 | grep --line-buffered -v "xFormers not available" | tee -a "$SAVE/train.log"

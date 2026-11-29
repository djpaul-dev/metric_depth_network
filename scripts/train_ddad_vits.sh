#!/bin/bash
# Fine-tune Depth Anything V2 Small (metric, VKITTI init) on DDAD.
# Waits for tools/prepare_ddad.py --watch to finish writing the splits, then trains on the single GPU.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MD=$ROOT/Depth-Anything-V2/metric_depth

until grep -q "^splits:" "$ROOT/logs/prepare_ddad.log" 2>/dev/null; do sleep 60; done
mkdir -p "$MD/dataset/splits/ddad"
cp "$ROOT/data/ddad_prep/train.txt" "$ROOT/data/ddad_prep/val.txt" "$MD/dataset/splits/ddad/"

EXP=${EXP:-ddad_vits_$(date +%Y%m%d_%H%M%S)}
SAVE=$ROOT/exp/$EXP
mkdir -p "$SAVE"
cd "$MD"
# NCCL's network plugin fails to init on this single-GPU VM; force socket transport.
NCCL_IB_DISABLE=1 NCCL_NET=Socket "$ROOT/.venv/bin/torchrun" --nproc_per_node=1 --master_port=20596 train.py \
  --dataset ddad --encoder vits \
  --pretrained-from checkpoints/depth_anything_v2_metric_vkitti_vits.pth --load-full \
  --max-depth 80 --img-size 518 \
  --epochs ${EPOCHS:-5} --bs ${BS:-8} --lr ${LR:-0.000005} \
  --eval-first --amp --num-workers ${WORKERS:-6} \
  --save-path "$SAVE" 2>&1 | grep --line-buffered -v "xFormers not available" | tee -a "$SAVE/train.log"

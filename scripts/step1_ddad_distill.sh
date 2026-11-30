#!/bin/bash
# Step 1: can DA2-S learn DDAD from Depth Pro 2-H pseudo-labels alone? (scored on DDAD val LiDAR)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
LOG=logs/dp2_pseudolabel_H.log
until grep -q "wrote train_half.txt" $LOG; do sleep 60; done
pkill -f "tools/dp2_pseudolabel.py --train-list data/ddad_prep/train.txt" || true   # odd-frame half not needed
sleep 10
echo "$(date +%T) teacher eval"; .venv-dp2/bin/python tools/eval_ddad_dp2.py --size H 2>&1 | grep -v -i warn
awk '{print $1, $2, $3, "dp2"}' data/ddad_dp2_H/train_half.txt > data/ddad_dp2_H/train_half_dp2.txt
echo "$(date +%T) student training"
EXP=ddad_vits_dp2distill TRAIN_LIST=$ROOT/data/ddad_dp2_H/train_half_dp2.txt VAL_LIST=$ROOT/data/ddad_prep/val.txt \
  INIT=$ROOT/checkpoints/depth_anything_v2_metric_vkitti_vits.pth EPOCHS=2 PORT=20597 scripts/train.sh > /dev/null
echo "$(date +%T) final eval"
.venv/bin/python tools/eval_ddad_da2.py \
  vkitti_init=checkpoints/depth_anything_v2_metric_vkitti_vits.pth \
  run1_lidar=exp/ddad_vits_run1/best.pth \
  dp2distill_ep0=exp/ddad_vits_dp2distill/epoch_0.pth \
  dp2distill_ep1=exp/ddad_vits_dp2distill/epoch_1.pth 2>&1 | grep -v xFormers
echo "$(date +%T) STEP1 DONE"

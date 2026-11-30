#!/bin/bash
# Step 1b: match run1's training budget for the labels-only DDAD student.
# run1: VKITTI init, 75,900 DDAD images (LiDAR), 5 epochs = 47,435 steps.
# Here: label the odd-frame half too, then continue ddad_vits_dp2distill/epoch_1 (2 epochs on the even half,
# 9,486 steps) for 4 epochs on all 75,900 images (37,948 steps) -> 47,434 steps total, same data, no LiDAR.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
echo "$(date +%T) labeling odd half"
.venv-dp2/bin/python tools/dp2_pseudolabel.py --train-list data/ddad_prep/train.txt \
  --intrinsics data/ddad_prep/intrinsics.json --dst /data/crosswatch/ddad_dp2_H --size H 2>&1 \
  | grep --line-buffered -v -i warn >> logs/dp2_pseudolabel_H.log
awk '{print $1, $2, $3, "dp2"}' data/ddad_dp2_H/train_full.txt > data/ddad_dp2_H/train_full_dp2.txt
echo "$(date +%T) train lines: $(wc -l < data/ddad_dp2_H/train_full_dp2.txt)"
EXP=ddad_vits_dp2distill_full TRAIN_LIST=$ROOT/data/ddad_dp2_H/train_full_dp2.txt VAL_LIST=$ROOT/data/ddad_prep/val.txt \
  INIT=$ROOT/exp/ddad_vits_dp2distill/epoch_1.pth EPOCHS=4 PORT=20600 scripts/train.sh > /dev/null
echo "$(date +%T) final eval"
.venv/bin/python tools/eval_ddad_da2.py \
  dp2distill_full_ep2=exp/ddad_vits_dp2distill_full/epoch_0.pth \
  dp2distill_full_ep3=exp/ddad_vits_dp2distill_full/epoch_1.pth \
  dp2distill_full_ep4=exp/ddad_vits_dp2distill_full/epoch_2.pth \
  dp2distill_full_ep5=exp/ddad_vits_dp2distill_full/epoch_3.pth 2>&1 | grep -v xFormers
echo "$(date +%T) STEP1B DONE"

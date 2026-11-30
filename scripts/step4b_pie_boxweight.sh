#!/bin/bash
# Step 4b: as step 4, but pixels inside PIE pedestrian/vehicle boxes get loss weight BOXW (default 5).
# Motivation: step 4 matched the teacher better overall but pushed distant pedestrians into the background.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
L=data/pie_dp2_H
[ -f $L/train_dp2_boxes.txt ] || .venv/bin/python tools/pie_boxes.py $L/train_dp2.txt $L/train_dp2_boxes.txt
cat $L/train_dp2_boxes.txt $L/ddad_lidar_replay.txt | shuf --random-source=<(yes) > $L/train_mix_boxes.txt
EXP=${EXP:-pie_dp2_boxw5} TRAIN_LIST=$ROOT/$L/train_mix_boxes.txt VAL_LIST=$ROOT/data/ddad_prep/val.txt \
  INIT=$ROOT/exp/ddad_vits_run1/best.pth EPOCHS=${EPOCHS:-2} LR=${LR:-0.0000025} PORT=20599 \
  EXTRA="--box-weight ${BOXW:-5}" scripts/train.sh > /dev/null
echo "$(date +%T) STEP4B DONE"

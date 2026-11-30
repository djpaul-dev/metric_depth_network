#!/bin/bash
# Step 4: fine-tune run-1 (DDAD LiDAR) checkpoint on PIE Depth Pro 2-H pseudo-labels + DDAD LiDAR replay.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
until grep -q "STEP3 DONE" logs/step3.log 2>/dev/null; do sleep 60; done
L=data/pie_dp2_H
shuf -n ${REPLAY:-15000} --random-source=<(yes) data/ddad_prep/train.txt > $L/ddad_lidar_replay.txt
cat $L/train_dp2.txt $L/ddad_lidar_replay.txt | shuf --random-source=<(yes) > $L/train_mix.txt
echo "$(date +%T) train lines: $(wc -l < $L/train_mix.txt) (PIE $(wc -l < $L/train_dp2.txt) + DDAD replay $(wc -l < $L/ddad_lidar_replay.txt))"
EXP=${EXP:-pie_dp2_run1} TRAIN_LIST=$ROOT/$L/train_mix.txt VAL_LIST=$ROOT/data/ddad_prep/val.txt \
  INIT=$ROOT/exp/ddad_vits_run1/best.pth EPOCHS=${EPOCHS:-3} LR=${LR:-0.0000025} PORT=20598 scripts/train.sh > /dev/null
echo "$(date +%T) STEP4 DONE"

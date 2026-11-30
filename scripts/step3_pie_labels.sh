#!/bin/bash
# Step 3: Depth Pro 2-H pseudo-labels for PIE (train + held-out), after step 1 frees the GPU.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
until grep -q "STEP1 DONE" logs/step1.log 2>/dev/null; do sleep 60; done
until grep -q "^train .* frames / .* videos, heldout" logs/prepare_pie.log 2>/dev/null; do sleep 60; done
mkdir -p /data/crosswatch/pie_dp2_H && ln -sfn /data/crosswatch/pie_dp2_H data/pie_dp2_H
echo "$(date +%T) labeling PIE"
.venv-dp2/bin/python tools/dp2_pseudolabel_pie.py --prep data/pie_prep --dst /data/crosswatch/pie_dp2_H \
  --lists heldout.txt train.txt 2>&1 | grep --line-buffered -v -i warn
echo "$(date +%T) STEP3 DONE"

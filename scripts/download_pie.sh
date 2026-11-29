#!/bin/bash
# PIE video clips: 53 mp4 in set01..set06, ~69 GiB (~74 GB). Resumable. Needs scripts/setup.sh first.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT/PIE"
wget -N -c --recursive --no-parent -nH --cut-dirs=1 -R "index.html*" \
  https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/ 2>&1 | tail -3
find PIE_clips -name "*.mp4" | wc -l   # expect 53

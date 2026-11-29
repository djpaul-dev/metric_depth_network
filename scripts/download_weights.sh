#!/bin/bash
# Fine-tuned weights from this project (Hugging Face). Private repo: run `hf auth login` with access first.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
hf download DJPAUL25/metric_depth_network --include "ddad_vits_run1/*" --local-dir "$ROOT/exp"

#!/bin/bash
# DDAD (train+val): one 275 GB tar, stream-extracted (no tar copy on disk) to data/ddad/ddad_train_val (256 GiB).
# Not resumable: if it fails, re-run (tar overwrites). Preprocessing runs concurrently and keeps up with the stream.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/data/ddad" "$ROOT/logs"
cd "$ROOT/data/ddad"
rm -f extract.log extract.err
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$ROOT/.venv/bin/python" -I "$ROOT/tools/prepare_ddad.py" \
  --src "$ROOT/data/ddad/ddad_train_val" --dst "$ROOT/data/ddad_prep" --masks "$ROOT/data/ddad_masks" \
  --workers ${WORKERS:-6} --watch --extract-log extract.log --extract-err extract.err --make-splits \
  > "$ROOT/logs/prepare_ddad.log" 2>&1 &
( curl -sS --retry 5 https://tri-ml-public.s3.amazonaws.com/github/DDAD/datasets/DDAD.tar | tar -x -v -f - > extract.log 2> extract.err; echo "EXIT=$?" >> extract.err )
wait
tail -1 "$ROOT/logs/prepare_ddad.log"   # expect: splits: train 75900 imgs / 150 scenes, val 3144 imgs / 50 scenes

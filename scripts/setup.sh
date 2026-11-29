#!/bin/bash
# One-time setup: python env, upstream code at pinned commits (+ our patch), pretrained checkpoints, DDAD masks.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

DA2_COMMIT=a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
PIE_COMMIT=7ffa27bcc9743ae242429bc37bdd886fcdf4ee45

# 1) Python env
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv 2>/dev/null || { python3 -m pip install --user -q virtualenv && python3 -m virtualenv -q .venv; }
fi
.venv/bin/pip install -q -r requirements.txt

# 2) Depth-Anything-V2 at pinned commit + DDAD patch
if [ ! -d Depth-Anything-V2 ]; then
  git clone -q https://github.com/DepthAnything/Depth-Anything-V2.git
  git -C Depth-Anything-V2 checkout -q $DA2_COMMIT
  git -C Depth-Anything-V2 apply "$ROOT/patches/depth_anything_v2_ddad.patch"
fi
ln -sfn ../../checkpoints Depth-Anything-V2/metric_depth/checkpoints

# 3) PIE repo (annotations + download scripts) at pinned commit
if [ ! -d PIE ]; then
  git clone -q https://github.com/aras62/PIE.git
  git -C PIE checkout -q $PIE_COMMIT
  for z in PIE/annotations/*.zip; do .venv/bin/python -I -m zipfile -e "$z" PIE/; done
fi

# 4) Pretrained Depth Anything V2 Small checkpoints (public, from the DA-V2 authors)
mkdir -p checkpoints
for u in \
  https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth \
  https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small/resolve/main/depth_anything_v2_metric_vkitti_vits.pth \
  https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/main/depth_anything_v2_metric_hypersim_vits.pth; do
  [ -f "checkpoints/$(basename $u)" ] || wget -q -c -P checkpoints "$u"
done

# 5) Official DDAD ego-vehicle (self-occlusion) masks, from TRI-ML/vidar
mkdir -p data/ddad_masks
for c in 01 05 06 07 08 09; do
  [ -f data/ddad_masks/$c.png ] || curl -sSfL -o data/ddad_masks/$c.png https://raw.githubusercontent.com/TRI-ML/vidar/main/data/masks/ddad/$c.png
done
echo "setup done"

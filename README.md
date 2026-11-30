# metric_depth_network

Metric monocular depth for **crosswatch** (pedestrian-crossing dashcam footage).
Fine-tunes **Depth Anything V2 Small** (ViT-S, metric head) on **DDAD** LiDAR depth, then distills **Depth Pro 2-H**
pseudo-labels on **PIE** (the target domain, no ground truth) into it.

| | AbsRel ↓ | δ1 ↑ | RMSE ↓ |
|---|---|---|---|
| DA-V2 Small metric (VKITTI) — DDAD val, all 6 cams | 0.857 | 0.212 | 14.84 m |
| **This repo, `ddad_vits_run1`** | **0.144** | **0.824** | **5.80 m** |

Full analysis, per-camera numbers and the PIE check: [RESULTS.md](RESULTS.md).
Weights: Hugging Face [`DJPAUL25/metric_depth_network`](https://huggingface.co/DJPAUL25/metric_depth_network) (`ddad_vits_run1/best.pth`).
Depth Pro 2-distilled weights (research use only, see Licenses): `DJPAUL25/metric_depth_network-dp2` (`pie_dp2_run1/epoch_1.pth`).

### Depth Pro 2 → DA-V2 Small distillation

| DDAD val, LiDAR GT, all 6 cams (3,144 imgs) | AbsRel ↓ | 95% CI |
|---|---|---|
| DA-V2 Small (VKITTI) | 0.859 | [0.822, 0.898] |
| same, trained on **Depth Pro 2-H pseudo-labels only** (no GT; half the train set, 2 ep, 9.5k steps) | 0.198 | [0.186, 0.211] |
| same, **at run1's budget** (all 75,900 images, 47,434 steps = run1) | 0.191 | [0.179, 0.204] |
| Depth Pro 2-H teacher (872M params, ~3.5× slower) | 0.158 | [0.148, 0.168] |
| `ddad_vits_run1` (LiDAR GT) | 0.144 | [0.135, 0.154] |

At the same data and step budget, teacher labels alone recover ~93% of the gain LiDAR gives ((0.859−0.191)/(0.859−0.144)),
and teach the sky (LiDAR can't). The remaining gap does not close with more training: the student is bounded by the teacher.
On **PIE** (8 held-out videos, 6,238 frames; ground-truth-free checks, see [RESULTS.md](RESULTS.md)) the PIE-distilled
model `pie_dp2_run1/epoch_1` keeps DDAD accuracy (0.143), fixes the sky, agrees with the teacher far better
(AbsRel vs teacher 0.187 → 0.108) and is more consistent on pedestrian distances (scale-free error 0.118 → 0.093),
but reads pedestrians ~6% farther than run1 overall. 24.8M params, ~55 ms per 518×924 frame on an L4 (bf16).

![PIE distillation examples](docs/figures/pie_dp2_examples.jpg)

## Examples

**DDAD validation** (held-out scenes): image · projected LiDAR ground truth · VKITTI-initialized model (before) · this model (after).
Per-image AbsRel against the LiDAR in each title. Same color scale everywhere, red = near, blue = 60 m+.

![DDAD validation examples](docs/figures/ddad_examples.jpg)

The starting model is reasonable on the narrow front camera (row 1) but roughly **doubles distances on the
wide 85° surround cameras** (rows 2–4: parked cars, the pickup at the crosswalk, the sidewalk); after fine-tuning
the colors match the LiDAR.

**PIE** (Toronto dashcam, the crosswatch target domain; no depth ground truth):

![PIE examples](docs/figures/pie_examples.jpg)

The fine-tuned model puts the PIE scenes ~2× closer. Geometric check on row 1 (lead SUV, from PIE's camera
calibration and the car's width/ground contact): ≈ 5 m. Before: 10.7 m, after: 4.2 m (see [RESULTS.md](RESULTS.md)).

**Known limitation of `ddad_vits_run1` — sky:** LiDAR never returns from the sky, so sky pixels are unsupervised and
the model assigns them small, meaningless depths (orange sky above). The Depth Pro 2-distilled models fix this
(sky = 80 m). Note: the PIE frames above are raw fisheye frames; PIE is a ~110° fisheye and should be undistorted first. Regenerate the figures with `.venv/bin/python tools/make_figures.py`.

## What's in this repo

```
README.md / RESULTS.md
requirements.txt
patches/depth_anything_v2_ddad.patch   changes to upstream Depth-Anything-V2 (train.py + new dataset/ddad.py)
tools/ddad_common.py                   DDAD reader (no dependency on TRI's dgp library)
tools/prepare_ddad.py                  DDAD -> (image, sparse metric depth) preprocessing
tools/make_figures.py                  README example figures (docs/figures/)
tools/ddad_intrinsics.py               per-scene DDAD camera intrinsics (for Depth Pro 2's focal input)
tools/dp2_bench.py                     Depth Pro 2 size/speed/accuracy benchmark
tools/dp2_pseudolabel.py               Depth Pro 2 pseudo-labels for DDAD train
tools/eval_ddad_dp2.py / eval_ddad_da2.py   DDAD val eval (per camera, per depth bin, scene-bootstrap CIs)
tools/prepare_pie.py                   PIE: fisheye undistortion to 960x540 f=403 pinhole, 2 fps sampling, video split
tools/dp2_pseudolabel_pie.py           Depth Pro 2 pseudo-labels for PIE
tools/pie_boxes.py                     PIE ped/vehicle boxes in undistorted coords (box-weighted loss)
tools/eval_pie.py                      ground-truth-free PIE eval (pedestrian height, flat ground, teacher, jitter)
tools/make_pie_dp2_figure.py           PIE distillation figure
scripts/train.sh                       generic training launcher (list files)
scripts/step1_ddad_distill.sh ... step4b_pie_boxweight.sh   the distillation pipeline, in order
results/*.json                         all eval numbers
scripts/setup.sh                       env + upstream code at pinned commits + checkpoints + masks
scripts/download_pie.sh                PIE videos
scripts/download_ddad.sh               DDAD download + preprocessing
scripts/train_ddad_vits.sh             training launcher
scripts/download_weights.sh            fetch our fine-tuned weights from Hugging Face
exp/ddad_vits_run1/train.log           full training log of the reported run
samples/                               PIE frame before/after visualization
```

Not in git (re-created by the scripts): `.venv/`, `Depth-Anything-V2/`, `PIE/` (+ videos), `checkpoints/`, `data/`.

## Reproduce

Tested on Ubuntu, Python 3.10, 1× NVIDIA L4 (24 GB), 8 CPU, 31 GB RAM. Disk: ~400 GB free for everything
(DDAD raw 256 GiB + preprocessed 36 GB + PIE 69 GiB). PIE is optional for training.

### 1. Setup (~5 min)
```bash
git clone https://github.com/djpaul-dev/metric_depth_network.git crosswatch_metricdepth
cd crosswatch_metricdepth
scripts/setup.sh
```
This creates `.venv`, clones **Depth-Anything-V2 @ `a561b84`** and applies `patches/depth_anything_v2_ddad.patch`,
clones **PIE @ `7ffa27b`** and unzips its annotations, downloads the three DA-V2 Small checkpoints
(`depth_anything_v2_vits.pth`, `..._metric_vkitti_vits.pth`, `..._metric_hypersim_vits.pth`) from the
`depth-anything` Hugging Face org, and fetches the official DDAD ego-vehicle masks from
[TRI-ML/vidar](https://github.com/TRI-ML/vidar/tree/main/data/masks/ddad).

### 2. DDAD (~1 h at ~70 MB/s)
```bash
scripts/download_ddad.sh
```
- Source: `https://tri-ml-public.s3.amazonaws.com/github/DDAD/datasets/DDAD.tar` (275 GB, one tar).
  It is piped into `tar -x` so the archive itself never hits disk (archive + extracted would not fit on 485 GB).
- `tools/prepare_ddad.py --watch` runs alongside: tar members arrive one scene at a time, so a scene is processed
  as soon as the next one starts. Progress: `grep -c " scene " logs/prepare_ddad.log` (200 total).
- Preprocessing, per sample and per camera (6 cameras: `CAMERA_01` front fx≈2180 px / 48° HFOV,
  `CAMERA_05..09` surround fx≈1060 px / 85° HFOV, all 1936×1216):
  - image → 968×608 JPEG (q95)
  - LiDAR (already in vehicle frame) → camera via calibration extrinsics, intrinsics scaled ×0.5,
    z-buffered (nearest point per pixel)
  - ego-vehicle pixels zeroed with the official masks (otherwise the roof LiDAR labels the car's own hood/roof)
  - saved as uint16 PNG, `depth_m * 256`, 0 = no return (KITTI convention)
- Split = official `ddad.json`: scenes 000000–000149 train (**75,900** images), 000150–000199 val
  (every 8th frame per camera → **3,144** images). Lists: `data/ddad_prep/{train,val}.txt`
  (absolute paths; regenerated on each machine).
- After preprocessing, `data/ddad/` (raw) can be deleted; training only reads `data/ddad_prep/` (~36 GB).
- License: DDAD is **CC BY-NC-SA 4.0** (non-commercial).

### 3. PIE (optional, ~12 min at ~100 MB/s)
```bash
scripts/download_pie.sh     # 53 videos, ~69 GiB, from data.nvision2.eecs.yorku.ca (Google Drive mirror in PIE/README.md)
```
PIE has **no depth ground truth**; it is used for qualitative/geometric checks only. Camera intrinsics are in
`PIE/camera_params/calibration_data.json`: the dashcam is a **fisheye** (cv2.fisheye model, ~110° HFOV), height 1.27 m,
pitched up ~10°. `tools/prepare_pie.py` undistorts frames to a virtual pinhole (960×540, f=403 px) before any depth model sees them.
Frames: `PIE/annotations/split_clips_to_frames.sh` needs `ffmpeg`; `cv2.VideoCapture` also reads the mp4s.

### 4. Train (~6.4 h on an L4)
```bash
EXP=ddad_vits_run1 scripts/train_ddad_vits.sh       # env overrides: EPOCHS=5 BS=8 LR=5e-6 WORKERS=6
tail -f exp/ddad_vits_run1/train.log
```
Init from `depth_anything_v2_metric_vkitti_vits.pth` (encoder **and** metric head, `--load-full`), max depth 80 m,
518×518 random crops, bs 8, AdamW lr 5e-6 (head 10×), poly decay, bf16, 5 epochs.
Evaluates the starting model first (`--eval-first`), then per-camera metrics after each epoch; saves
`best.pth` (plain state dict) and `latest.pth` (with optimizer).

Note: on single-GPU VMs where NCCL fails with "Failed to initialize any NET plugin", the launcher already sets
`NCCL_IB_DISABLE=1 NCCL_NET=Socket`.

### 5. Inference
```bash
scripts/download_weights.sh          # or use your own exp/<run>/best.pth
cd Depth-Anything-V2/metric_depth
../../.venv/bin/python run.py --encoder vits --max-depth 80 \
  --load-from ../../exp/ddad_vits_run1/best.pth --img-path <image or dir> --outdir out --save-numpy
```
`--save-numpy` writes raw depth in meters (`*_raw_depth_meter.npy`).

### 6. Depth Pro 2 distillation (DDAD experiment + PIE model)
Depth Pro 2 needs Python ≥ 3.11, so it gets its own env (we used `uv`, torch 2.15 cu132):
```bash
uv venv .venv-dp2 --python 3.11 && uv pip install -p .venv-dp2 torch "git+https://github.com/apple-aiml-research/ml-depth-pro-2"
```
Labels are uint16 PNG depth×256, 65535 = sky. Big outputs went to `/data/crosswatch` (symlinked into `data/`).
```bash
# DDAD: labels (only the even-frame half was used, ~2.6 h at ~4 img/s on an L4), teacher eval, student, eval
.venv/bin/python tools/ddad_intrinsics.py
.venv-dp2/bin/python tools/dp2_pseudolabel.py --train-list data/ddad_prep/train.txt \
    --intrinsics data/ddad_prep/intrinsics.json --dst data/ddad_dp2_H --size H
scripts/step1_ddad_distill.sh                       # ~1.8 h after labels
scripts/step1b_ddad_distill_full.sh                 # odd-half labels (~2.2 h) + 4 more epochs on all 75,900 (~5.2 h)
# PIE: undistort + sample (2 fps, 53 videos -> 33,472 train / 6,238 held-out frames in 8 videos), label, fine-tune
.venv/bin/python tools/prepare_pie.py --pie PIE --dst data/pie_prep --workers 5
scripts/step3_pie_labels.sh                         # ~2.7 h
scripts/step4_pie_finetune.sh                       # run1 init, PIE labels + 15k DDAD LiDAR replay, 3 ep, ~2.5 h
.venv/bin/python tools/eval_pie.py run1=exp/ddad_vits_run1/best.pth pie=exp/pie_dp2_run1/epoch_1.pth --every 1
```
The step scripts wait for each other's "DONE" lines in `logs/`, so they can be started together.
PIE annotations (`PIE/annotations*/`) must be unzipped for `tools/eval_pie.py` / `tools/pie_boxes.py`.
Inference on PIE: undistort with the same maps as `tools/prepare_pie.py` (pinhole f = 403 px at 960×540).

## Changes to upstream `train.py`
`--dataset ddad`, `--train-list/--val-list`, `--load-full`, `--eval-first`, per-camera eval metrics, `--amp` (bf16),
`--num-workers`, skips batches with <10 valid GT pixels, saves `best.pth`, `--save-every-epoch`, `--box-weight`
(weighted SiLog). `dataset/ddad.py` reads list lines `img depth camera [lidar|dp2] [mask] [boxes]`; `dp2` labels map
sky (65535) to max depth and drop teacher edge pixels. See the patch for details.

## Licenses
Depth Anything V2 Small: Apache-2.0. DDAD: CC BY-NC-SA 4.0 — the fine-tuned weights are derived from it,
so treat them as non-commercial. PIE: see `PIE/LICENSE`. Depth Pro 2: Apple Machine Learning Research Model
license (research use only); the weights distilled from its outputs are kept in a separate repo and treated as
research-use only.

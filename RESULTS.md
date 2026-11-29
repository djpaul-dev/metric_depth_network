# crosswatch_metricdepth — training log & results

## Goal
Metric depth for crosswatch (pedestrian-crossing dashcam footage, PIE-like) using
Depth Anything V2 **Small** (ViT-S). PIE has no depth GT, so the model is fine-tuned on a
LiDAR driving dataset (DDAD) and checked on PIE.

## Layout
```
crosswatch_metricdepth/
├── .venv/                      python3.10 virtualenv; torch 2.14+cu130, opencv-python-headless, h5py, tensorboard
├── checkpoints/                DA-V2 vits: base, metric_vkitti, metric_hypersim
├── Depth-Anything-V2/          official repo (metric_depth/checkpoints -> ../../checkpoints)
│   └── metric_depth/
│       ├── train.py            MODIFIED (see below)
│       ├── dataset/ddad.py     NEW
│       └── dataset/splits/ddad/{train,val}.txt
├── PIE/                        official repo; annotations unzipped; PIE_clips/ = 53 mp4, 69 GiB (complete)
├── data/
│   ├── ddad/ddad_train_val/    raw DDAD, 256 GiB — deletable, only needed to re-run preprocessing
│   ├── ddad_masks/             official ego-vehicle masks (TRI-ML/vidar data/masks/ddad)
│   └── ddad_prep/              preprocessed pairs, ~36 GB (what training uses)
├── tools/ddad_common.py        DDAD reader without TRI's dgp library
├── tools/prepare_ddad.py       LiDAR -> sparse depth PNG preprocessing (+ --watch streaming mode)
├── scripts/train_ddad_vits.sh  launcher (EPOCHS/BS/LR/EXP env overrides)
├── exp/ddad_vits_run1/         best.pth, latest.pth, train.log, tensorboard events (weights on HF: DJPAUL25/metric_depth_network)
└── samples/                    PIE frame + before/after depth visualization
```

## Data preparation (DDAD)
- Source: `https://tri-ml-public.s3.amazonaws.com/github/DDAD/datasets/DDAD.tar` (275 GB), stream-extracted.
- Official split (verified against `ddad.json`): scenes 000000–000149 train, 000150–000199 val.
- Per sample, per camera (6 cams: 01 front fx≈2180/48° HFOV; 05–09 surround fx≈1060/85° HFOV):
  image downscaled to 968×608 JPEG q95; LiDAR (identity extrinsic = vehicle frame) projected with
  calibration extrinsics, z-buffered (nearest point wins), ego-vehicle pixels removed with official masks,
  stored as uint16 PNG depth_m*256 (0 = invalid).
- Train: 75,900 images. Val: every 8th frame per camera = 3,144 images.

## train.py changes vs upstream
- `--dataset ddad`, `--train-list`, `--val-list`
- `--load-full`: load encoder AND metric head (upstream loads encoder only)
- `--eval-first` baseline eval (logged as epoch -1); per-camera metrics in eval
- `--amp` bf16 autocast; `--num-workers`; skip batches with <10 valid GT pixels
- saves `best.pth` (plain state dict, loadable by run.py) on best overall abs_rel

## Run 1: `exp/ddad_vits_run1` (2026-11-29, 15:31–21:55, single NVIDIA L4)
Config: init `depth_anything_v2_metric_vkitti_vits.pth` (full), max_depth 80, img 518, bs 8,
lr 5e-6 (head 10×), poly decay, 5 epochs, bf16. 9,487 iters/epoch, ~2.15 it/s, ~77 min/epoch incl. val.
GPU 98% util at 72 W cap, 11.9 GB VRAM used → GPU-bound; bs could be ~doubled.

Val metrics (depth ≤ 80 m, eval at 968×608):

| | abs_rel ↓ | d1 ↑ | rmse (m) ↓ |
|---|---|---|---|
| Baseline VKITTI, all cams | 0.857 | 0.212 | 14.84 |
| Epoch 0 | 0.153 | 0.803 | 6.06 |
| Epoch 1 | 0.149 | 0.810 | 5.97 |
| Epoch 2 | 0.148 | 0.818 | 5.89 |
| Epoch 3 | 0.145 | 0.823 | 5.83 |
| **Epoch 4 (best.pth)** | **0.144** | **0.824** | **5.80** |
| CAMERA_01 front: baseline → ep4 | 0.183 → 0.095 | 0.776 → 0.913 | 7.08 → 5.09 |
| CAMERA_05–09 surround: baseline → ep4 | 0.90–1.08 → 0.13–0.18 | 0.08–0.13 → 0.76–0.84 | |

Analysis:
- The VKITTI model ~2× overestimates depth on wide (85°) cameras; DDAD fine-tuning fixes it.
- Almost all gain happens in epoch 0; epochs 1–4 add ~0.01 abs_rel. More DDAD epochs are low value.
- Front cam fluctuates 0.092–0.104 between epochs (noise level). It did NOT regress with mixed-FOV training
  (a 2-scene smoke test had suggested it might).
- CAMERA_08 is consistently the weakest camera (abs_rel 0.183).

## PIE sanity check (no GT)
PIE intrinsics (`PIE/camera_params/calibration_data.json`): fx≈1005 @1920×1080 → ~87° HFOV ≈ DDAD surround cams;
cam height 1.27 m; fisheye distortion coefficients given (not yet undistorted).
Frame `samples/pie_frame.png` (set01/video_0001, frame 0), lead SUV (Jeep Cherokee):
- Geometric estimate ≈ 5.0 m (width 1.86 m / ~370 px) and ≈ 4.9 m (ground contact); rough, ±15%, eyeballed pixels.
- VKITTI baseline: 10.7 m (~2× too far). DDAD fine-tuned: 4.2 m (~15% short).
- Fine-tuned predicts the whole scene ~2.5× closer (median 28.8 → 14.6 m). Visual: `samples/pie_frame_before_after.jpg`.

## Environment gotchas
- Headless VM: use `opencv-python-headless` (opencv-python needs libGL).
- NCCL fails on this 1-GPU VM ("Failed to initialize any NET plugin"): set `NCCL_IB_DISABLE=1 NCCL_NET=Socket`.
- `train.py` imports hypersim → needs `h5py`.
- `python3 -m venv` lacks ensurepip here; venv made with `pip install --user virtualenv`.
- No `ffmpeg` or `unzip` installed (PIE frame-split script needs ffmpeg; cv2.VideoCapture reads the mp4s fine).

## Next steps (not done)
1. Quantitative PIE check: track stopped lead vehicles and compare predicted depth change to OBD speed (annotations_vehicle).
2. Undistort PIE frames with the provided D coefficients before inference.
3. Bigger encoder (ViT-B/L) and/or add Argoverse 2; an L40S would be ~2.5–3.5× faster than the L4.
4. Delete `data/ddad` (256 GiB) if preprocessing won't be re-run.
5. Licenses: DDAD is CC BY-NC-SA (non-commercial).

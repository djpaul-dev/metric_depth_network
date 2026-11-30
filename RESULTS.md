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
PIE intrinsics (`PIE/camera_params/calibration_data.json`): **correction** — the camera is a fisheye (~110° HFOV), not an
87° pinhole as first stated here; cam height 1.27 m. This early check ran on raw distorted frames; later PIE work
(below) uses frames undistorted to a 960×540 f=403 pinhole.
Frame `samples/pie_frame.png` (set01/video_0001, frame 0), lead SUV (Jeep Cherokee):
- Geometric estimate ≈ 5.0 m (width 1.86 m / ~370 px) and ≈ 4.9 m (ground contact); rough, ±15%, eyeballed pixels.
- VKITTI baseline: 10.7 m (~2× too far). DDAD fine-tuned: 4.2 m (~15% short).
- Fine-tuned predicts the whole scene ~2.5× closer (median 28.8 → 14.6 m). Visual: `samples/pie_frame_before_after.jpg`.

## Depth Pro 2 distillation (2026-11-30, overnight, single L4)

**Question.** PIE has no depth GT. Is distilling Depth Pro 2-H (DP2-H, 872M params, research-only license) into DA-V2
Small a sound way to build a lightweight PIE model? Tested first on DDAD, where LiDAR GT can referee.

**Teacher.** DP2-H single-frame with the true focal length (video mode at 2 Hz was worse: 0.190 vs 0.157 AbsRel on a
subset). DDAD val, capped at 80 m: AbsRel **0.158** [0.148, 0.168]; front 0.109, surround 0.167. ~191 ms/img.

**Step 1: DDAD, labels only.** VKITTI init (not run1, to keep LiDAR out), 37,950 even-frame train images, DP2-H labels,
2 epochs, lr 5e-6. Sky (65535) → 80 m as a valid target; 3×3 log-depth jumps > ln 1.5 ignored (teacher edge noise).

| DDAD val (3,144) | AbsRel [95% scene-bootstrap CI] | δ1 | front | surround |
|---|---|---|---|---|
| VKITTI init | 0.859 [0.822, 0.898] | 0.212 | 0.183 | 0.995 |
| DP2-label student, ep0 | 0.216 [0.201, 0.231] | 0.725 | 0.154 | 0.228 |
| DP2-label student, ep1 | **0.198** [0.186, 0.211] | 0.755 | 0.135 | 0.210 |
| DP2-H teacher | 0.158 [0.148, 0.168] | 0.849 | 0.109 | 0.167 |
| run1 (LiDAR GT) | 0.144 [0.135, 0.154] | 0.825 | 0.095 | 0.154 |

**Step 1b: matched budget** (`exp/ddad_vits_dp2distill_full`, 2026-11-30 16:13–23:52): labeled the odd-frame half too,
then continued the ep1 student for 4 epochs on all 75,900 train images (lr 5e-6 poly, restarted) → 9,486 + 37,948 =
47,434 steps, the same data and step count as run1 (47,435). Only difference: two LR cycles instead of one.

| continued student (overall epoch) | AbsRel [95% CI] | δ1 | RMSE | front | surround | med-scaled AbsRel |
|---|---|---|---|---|---|---|
| ep2 (`epoch_0.pth`) | 0.189 [0.178, 0.200] | 0.764 | 7.17 | 0.126 | 0.201 | 0.154 |
| ep3 (`epoch_1.pth`) | 0.192 [0.180, 0.205] | 0.759 | 7.05 | 0.121 | 0.206 | 0.153 |
| ep4 (`epoch_2.pth`) | 0.193 [0.181, 0.206] | 0.764 | 6.93 | 0.134 | 0.205 | 0.148 |
| **ep5, final (`epoch_3.pth`)** | **0.191** [0.179, 0.204] | 0.767 | 6.97 | 0.132 | 0.203 | 0.147 |
| run1 (LiDAR, same budget) | 0.144 [0.135, 0.154] | 0.825 | 5.80 | 0.095 | 0.154 | 0.130 |
| DP2-H teacher | 0.158 [0.148, 0.168] | 0.849 | 6.33 | 0.109 | 0.167 | 0.125 |

At equal budget the labels-only student recovers **~93%** of the LiDAR gain ((0.859−0.191)/(0.859−0.144)) and plateaus
at ~0.19 after its 3rd epoch: doubling the data and 5× the steps bought only 0.198 → 0.191. The gap to LiDAR is the
teacher's own error plus distillation loss, not training time.

→ (half budget) Labels alone recover **~92%** of the LiDAR gain ((0.859−0.198)/(0.859−0.144)); student ends 0.04 behind the
teacher and was still improving. It predicts the sky at 80 m; run1 puts sky at ~20 m (LiDAR never supervises it).

**PIE setup.** PIE's camera is a ~110° fisheye → all frames undistorted to a 960×540 f=403 pinhole
(`tools/prepare_pie.py`), plus valid/hood/eval masks. 2 fps sampling, stopped-car frames thinned 10×; split by
video: 45 train videos (33,472 frames), 8 held-out (6,238). DP2-H labels for all (~4 img/s).

**Step 4: PIE fine-tune** (`exp/pie_dp2_run1`): init run1, PIE labels + 15k DDAD LiDAR replay (48,472 lines),
3 epochs, lr 2.5e-6. DDAD val after each epoch: 0.151 / **0.143** / 0.146 (run1: 0.144), so no regression.
**Step 4b** (`exp/pie_dp2_boxw5`): same, 5× loss weight inside PIE ped/vehicle boxes, 2 epochs: DDAD 0.146 / 0.146.

**PIE held-out, ground-truth-free** (`tools/eval_pie.py`, all 6,238 frames; `results/pie_heldout*.json`):
- *ped*: Z from box height assuming 1.70 m (unoccluded adults/seniors, 1,643 boxes); ratio = predicted / Z.
- *ground*: flat-road ROI in front of the car (frames with no object there), camera 1.27 m high, pitched up 10°.
- *vs teacher*: AbsRel against DP2-H labels. *jitter*: mean |Δlog d| between consecutive 30 fps frames while stopped.

| model | ped ratio | ped \|log\| | within 25% | ground ratio | ground \|log\| | vs teacher | jitter |
|---|---|---|---|---|---|---|---|
| DP2-H teacher | 1.162 | 0.151 | 0.78 | 1.084 | 0.092 | – | – |
| VKITTI init | 2.908 | 1.067 | 0.00 | 2.818 | 1.036 | 1.217 | 0.009 |
| run1 (DDAD LiDAR) | 1.219 | 0.212 | 0.53 | 1.067 | **0.076** | 0.187 | **0.012** |
| DDAD DP2-label student | 1.384 | 0.325 | 0.26 | 1.228 | 0.206 | 0.241 | 0.016 |
| pie_dp2_run1 ep0 | 1.326 | 0.282 | 0.33 | 1.106 | 0.107 | 0.122 | 0.016 |
| **pie_dp2_run1 ep1** | 1.291 | 0.256 | 0.42 | 1.102 | 0.105 | **0.108** | 0.015 |
| pie_dp2_run1 ep2 | 1.312 | 0.272 | 0.36 | 1.106 | 0.108 | 0.122 | 0.015 |
| pie_dp2_boxw5 ep0 | 1.275 | 0.245 | 0.45 | 1.084 | 0.090 | 0.109 | 0.016 |
| pie_dp2_boxw5 ep1 | 1.297 | 0.262 | 0.40 | 1.099 | 0.102 | 0.118 | 0.016 |
(VKITTI/DDAD-student rows: every 3rd held-out frame.)

The teacher's ped ratio is flat across distance (1.15–1.22) while every model reads ped ~8–15% farther than ground,
which points to a constant bias in the check itself (loose boxes / 1.70 m), so absolute ped ratios are not
trustworthy. Ped ratio by distance (every 2nd frame, 829 boxes):

| Z_ped | n | teacher | run1 | pie ep1 | boxw5 ep0 |
|---|---|---|---|---|---|
| 0–8 m | 219 | 1.151 | 1.344 | 1.280 | 1.207 |
| 8–15 m | 290 | 1.143 | 1.204 | 1.243 | 1.234 |
| 15–25 m | 278 | 1.197 | 1.140 | 1.335 | 1.366 |
| 25–60 m | 42 | 1.218 | 1.079 | 1.355 | 1.398 |

Scale-free consistency (divide out each model's own median ratio): median |Δlog| teacher 0.058, run1 0.118,
**pie ep1 0.093**, boxw5 ep0 0.102; within 15%: 0.83 / 0.58 / **0.70** / 0.65.

**Verdict.**
- The PIE-distilled model (`pie_dp2_run1/epoch_1.pth`) is the better PIE model *qualitatively and in relative
  geometry*: correct sky, sharp pedestrians/poles/buildings (`docs/figures/pie_dp2_examples.jpg`), 40% closer to the
  teacher, more consistent pedestrian distances, same DDAD accuracy.
- It is **not** a clean win on absolute scale: pedestrians read ~6% farther than run1 overall (and farther than the
  teacher beyond ~15 m: thin objects drift toward the background), ground |log| 0.105 vs 0.076, jitter 0.015 vs 0.012.
- Up-weighting box pixels 5× did not fix the far-pedestrian drift.
- Speed: DA-V2 Small 24.8M params, 55 ms / 518×924 frame (bf16, L4, no xFormers) vs DP2-H ~191 ms.

Ideas not tried: train at higher resolution (thin far pedestrians), add DP2-H video-mode or temporal-consistency
loss for jitter, a real metric anchor for PIE (e.g. lead-vehicle tracks vs OBD speed), ViT-B student.

## Environment gotchas
- Headless VM: use `opencv-python-headless` (opencv-python needs libGL).
- NCCL fails on this 1-GPU VM ("Failed to initialize any NET plugin"): set `NCCL_IB_DISABLE=1 NCCL_NET=Socket`.
- `train.py` imports hypersim → needs `h5py`.
- `python3 -m venv` lacks ensurepip here; venv made with `pip install --user virtualenv`.
- No `ffmpeg` or `unzip` installed (PIE frame-split script needs ffmpeg; cv2.VideoCapture reads the mp4s fine).

## Next steps (not done)
1. Quantitative PIE check: track stopped lead vehicles and compare predicted depth change to OBD speed (annotations_vehicle).
2. ~~Undistort PIE frames~~ done (`tools/prepare_pie.py`).
3. Bigger encoder (ViT-B/L) and/or add Argoverse 2; an L40S would be ~2.5–3.5× faster than the L4.
4. Delete `data/ddad` (256 GiB) if preprocessing won't be re-run.
5. Licenses: DDAD is CC BY-NC-SA (non-commercial).

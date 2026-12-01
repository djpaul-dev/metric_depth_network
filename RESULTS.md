# Results

Goal: a lightweight metric depth model (Depth Anything V2 Small) for PIE dashcam footage, which has no depth ground
truth. All training and evaluation on one NVIDIA L4, batch 8, 518×518 crops, AdamW (head lr 10×), poly decay, bf16.
DDAD numbers: val set (3,144 images, all 6 cameras), depth ≤ 80 m, 95% CI from a scene-level bootstrap
(`results/ddad_val.json`).

## 1. DDAD LiDAR fine-tune — `exp/ddad_vits_run1`

Init `depth_anything_v2_metric_vkitti_vits.pth` (encoder + metric head), 75,900 DDAD train images, 5 epochs
(47,435 steps), lr 5e-6, 6.4 h.

| Model | AbsRel&nbsp;↓ | 95% CI | δ1 ↑ | RMSE (m) ↓ | Front cam AbsRel | Surround cams AbsRel |
|---|---:|:---:|---:|---:|---:|---:|
| VKITTI (start) | 0.859 | 0.822⁠–⁠0.898 | 0.212 | 14.87 | 0.183 | 0.995 |
| **LiDAR fine-tune (run1)** | **0.144** | 0.135⁠–⁠0.154 | 0.825 | 5.80 | 0.095 | 0.154 |

- The VKITTI model roughly doubles distances on the wide (85°) surround cameras; the fine-tune fixes that.
- Nearly all of the gain comes in the first epoch (0.153); epochs 2–5 add ~0.01.
- Weakness: LiDAR never covers the sky, so run1 predicts the sky at ~10–20 m.

## 2. Does Depth Pro 2 distillation work? (DDAD) — `exp/ddad_vits_dp2distill_full`

PIE has no ground truth, so the approach was first tested on DDAD, where LiDAR can referee.

**Teacher:** Depth Pro 2-H (872M params, 4.6 TFLOPs and 170 ms per frame on an L4), single frame, true focal length. Video mode was worse at
PIE's 2 fps spacing. Teacher on DDAD val: AbsRel 0.158 [0.148, 0.168].

**Labels:** uint16 PNG depth×256, with 65535 for the sky. The sky is trained as 80 m. Pixels where depth jumps by more than 1.5× within a
3×3 window are ignored, because the teacher is noisy at object edges.

**Student:** VKITTI init (no LiDAR anywhere), all 75,900 train images with Depth Pro 2 labels, 47,434 steps, the
same budget as run1. It was trained in two stages: 2 epochs on half the images, then 4 epochs on all of them
(lr 5e-6, schedule restarted). Training 6.5 h, plus 4.6 h of labeling.

| Model | AbsRel&nbsp;↓ | 95% CI | δ1 ↑ | RMSE (m) ↓ | Front cam AbsRel | Surround cams AbsRel |
|---|---:|:---:|---:|---:|---:|---:|
| VKITTI (start) | 0.859 | 0.822⁠–⁠0.898 | 0.212 | 14.87 | 0.183 | 0.995 |
| **Depth Pro 2 labels only** | **0.191** | 0.179⁠–⁠0.204 | 0.767 | 6.97 | 0.132 | 0.203 |
| Depth Pro 2-H (teacher) | 0.158 | 0.148⁠–⁠0.168 | 0.849 | 6.33 | 0.109 | 0.167 |
| LiDAR fine-tune (run1) | 0.144 | 0.135⁠–⁠0.154 | 0.825 | 5.80 | 0.095 | 0.154 |

- With no ground truth, the student recovers **93%** of the LiDAR gain ((0.859 − 0.191) / (0.859 − 0.144)).
- It plateaus at ~0.19 after about 3 epochs; more training does not close the gap. The ceiling is the
  teacher's own error (0.158) plus distillation loss.
- It predicts the sky as far (80 m); LiDAR training cannot.

**Conclusion:** Depth Pro 2 labels are a sound substitute for missing ground truth, which justifies using them on PIE.

## 3. PIE model — `exp/pie_dp2_run1`

**PIE preparation** (`tools/prepare_pie.py`)
- The camera is a ~110° fisheye. Frames are undistorted to a 960×540 pinhole view with f = 403 px.
- Masks: valid area, ego hood, and eval (valid minus hood).
- Sampling: 2 fps; while the car is stopped, only every 10th frame is kept.
- Split by video: 45 train videos (33,472 frames), 8 held-out videos (6,238 frames).
- All frames labeled by Depth Pro 2-H (2.3 h).

**Fine-tune:** init run1; PIE labels plus 15,000 DDAD LiDAR images (replay, so that DDAD accuracy is kept); 3 epochs,
lr 2.5e-6, 2.5 h. Epoch 2 (`epoch_1.pth`) is the chosen model. DDAD accuracy is kept:

| Model | AbsRel&nbsp;↓ | 95% CI | δ1 ↑ | RMSE (m) ↓ | Front cam AbsRel | Surround cams AbsRel |
|---|---:|:---:|---:|---:|---:|---:|
| LiDAR fine-tune (run1) | 0.144 | 0.135⁠–⁠0.154 | 0.825 | 5.80 | 0.095 | 0.154 |
| **PIE model** | **0.143** | 0.134⁠–⁠0.151 | 0.822 | 5.92 | 0.091 | 0.153 |

### PIE

Ground-truth-free checks on all held-out frames (`tools/eval_pie.py`, `results/pie_heldout*.json`):
- **Pedestrian ratio** = predicted depth ÷ depth implied by box height, assuming 1.70 m. Uses unoccluded adults only, 1,643 boxes.
- **Ground ratio** = predicted ÷ flat-road depth in front of the car, using camera height 1.27 m and a 10° upward pitch.
- **vs teacher** = AbsRel against the Depth Pro 2-H labels.
- **Jitter** = mean |Δ log depth| between consecutive 30 fps frames while the car is stopped.

A ratio of 1 means the scale is right. "Error" is the median absolute log error (0.21 ≈ 21% off).

| Model | Pedestrian ratio | Pedestrian error ↓ | Ground ratio | Ground error ↓ | AbsRel vs teacher&nbsp;↓ | Jitter ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Depth Pro 2-H (teacher) | 1.16 | 0.151 | 1.08 | 0.092 | – | – |
| VKITTI (off the shelf) † | 2.91 | 1.067 | 2.82 | 1.036 | 1.217 | 0.009 |
| DDAD distill (section 2) † | 1.36 | 0.308 | 1.19 | 0.174 | 0.233 | 0.017 |
| LiDAR fine-tune (run1) | 1.22 | **0.212** | 1.07 | **0.076** | 0.187 | **0.012** |
| **PIE model** | 1.29 | 0.256 | 1.10 | 0.105 | **0.108** | 0.015 |

† Scored on every 3rd held-out frame.

The DDAD-only distill is worse on PIE than run1. Starting from LiDAR and adding PIE labels is what helps here.

**Read the pedestrian ratio relatively.** The teacher's ratio is flat across distance (1.15–1.22), which points to a
constant bias in the check itself (loose boxes, or the 1.70 m height assumption). Removing each model's own overall
scale gives a fairer consistency measure. Within 15% is the share of pedestrians that stay within 15% of that model's own scale.

| Model | Overall pedestrian ratio | Consistency error ↓ | Within 15% ↑ |
|---|---:|---:|---:|
| Depth Pro 2-H (teacher) | 1.16 | 0.058 | 83% |
| LiDAR fine-tune (run1) | 1.22 | 0.118 | 58% |
| **PIE model** | 1.29 | **0.093** | **70%** |

Pedestrian ratio by distance (every 2nd held-out frame, 829 boxes):

| Distance | Boxes | Teacher | run1 | PIE model |
|---|---:|---:|---:|---:|
| 0–8 m | 219 | 1.15 | 1.34 | 1.28 |
| 8–15 m | 290 | 1.14 | 1.20 | 1.24 |
| 15–25 m | 278 | 1.20 | 1.14 | 1.34 |
| 25–60 m | 42 | 1.22 | 1.08 | 1.36 |

**Verdict**
- The PIE model is better qualitatively and in relative geometry:
  - correct sky
  - sharp pedestrians, poles and buildings (README figure)
  - much closer to the teacher
  - more consistent pedestrian distances
  - unchanged DDAD accuracy
- It is not a clean win on absolute scale:
  - pedestrians read ~6% farther than run1 overall
  - beyond 15 m, pedestrians drift toward the background
  - ground error is 0.105 vs run1's 0.076
  - jitter is slightly higher
- Tried without success: 5× loss weight inside PIE pedestrian/vehicle boxes (`--box-weight`, `exp/pie_dp2_boxw5`).
  It gave the same results within noise.

## Next ideas
- Train at higher resolution, to keep distant pedestrians from blending into the background.
- Temporal-consistency loss, to reduce jitter.
- A real metric anchor for PIE, e.g. lead-vehicle tracks checked against OBD speed.
- ViT-B student.

## Environment notes
- Headless VM: `opencv-python-headless`.
- `train.py` imports hypersim, so it needs `h5py`.
- No `ffmpeg`/`unzip`: `cv2.VideoCapture` reads the PIE mp4s, and the annotations are unzipped with Python.
- Single-GPU NCCL: `NCCL_IB_DISABLE=1 NCCL_NET=Socket`.

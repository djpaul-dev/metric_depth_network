"""Write meta files and the dataset card (README.md) for the PIE pedestrian depth dataset, with counts read from
the exported Parquet files.  Run after tools/export_pie_ped_depth.py:
  .venv/bin/python tools/make_hf_ped_depth_card.py --out /data/crosswatch/hf_pie_ped_depth
"""
import argparse, glob, json, os, shutil
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

UNDISTORT_PY = '''"""Reproduce the undistorted 960x540 view that the depth model saw (and that u0/v0/u1/v1 refer to)."""
import json, cv2, numpy as np

calib = json.load(open('calibration_data.json'))          # PIE camera calibration (fisheye model)
K, D = np.array(calib['K']), np.array(calib['D']).reshape(4, 1)
W, H, f = 960, 540, 403.0                                 # virtual pinhole camera, principal point at the center


def undistort(raw_bgr):
    """Raw 1920x1080 PIE frame -> 960x540 pinhole view (remap at 2x size, then 2x2 area downscale)."""
    Knew = np.array([[2 * f, 0, W], [0, 2 * f, H], [0, 0, 1]])
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Knew, (2 * W, 2 * H), cv2.CV_16SC2)
    return cv2.resize(cv2.remap(raw_bgr, m1, m2, cv2.INTER_LINEAR), (W, H), interpolation=cv2.INTER_AREA)


def raw_to_undistorted(points_xy):
    """Raw-image pixel coordinates (N x 2) -> undistorted-view pixel coordinates."""
    Knew = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    return cv2.fisheye.undistortPoints(np.asarray(points_xy, np.float64).reshape(-1, 1, 2), K, D, P=Knew).reshape(-1, 2)
'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); args = ap.parse_args()
    meta = os.path.join(args.out, 'meta'); os.makedirs(meta, exist_ok=True)
    for src, dst in [('data/pie_prep/intrinsics.json', 'intrinsics.json'), ('data/pie_prep/valid_mask.png', 'valid_mask.png'),
                     ('PIE/camera_params/calibration_data.json', 'calibration_data.json'), ('PIE/LICENSE', 'PIE_LICENSE')]:
        shutil.copy(os.path.join(ROOT, src), os.path.join(meta, dst))
    open(os.path.join(meta, 'undistort.py'), 'w').write(UNDISTORT_PY)
    fig = os.path.join(ROOT, 'docs', 'figures', 'pie_ped_depth_dataset.png')   # from tools/make_dataset_figure.py
    if os.path.exists(fig):
        shutil.copy(fig, os.path.join(meta, 'overview.png'))

    files = sorted(glob.glob(os.path.join(args.out, 'data', '*.parquet')))
    d = pd.concat([pd.read_parquet(f, columns=['set_id', 'video_id', 'frame', 'ped_id', 'pie_benchmark_split', 'project_split',
                                               'depth_model_trained_on_video', 'depth_model_trained_on_frame', 'crossing',
                                               'in_view', 'depth_median_m']) for f in files])
    n_vid = d.groupby(['set_id', 'video_id']).ngroups
    split_rows = []
    for sp in ['train', 'validation', 'test']:
        s = d[d.pie_benchmark_split == sp]
        sets = ', '.join(sorted(s.set_id.unique()))
        split_rows.append(f'| `{sp}` | {sets} | {s.groupby(["set_id", "video_id"]).ngroups} | '
                          f'{s.groupby(["set_id", "video_id", "frame"]).ngroups:,} | {len(s):,} | {s.ped_id.nunique():,} |')
    peds = d.drop_duplicates(['ped_id'])
    cross = peds.crossing.value_counts().to_dict()
    proj = d.drop_duplicates(['set_id', 'video_id', 'project_split']).project_split.value_counts().to_dict()
    n_frames = d.groupby(['set_id', 'video_id', 'frame']).ngroups
    held = sorted(d[d.project_split == 'test'][['set_id', 'video_id']].drop_duplicates().apply(lambda r: f'{r.set_id}/{r.video_id}', axis=1))
    stats = dict(rows=len(d), frames=n_frames, videos=n_vid, peds=d.ped_id.nunique(), in_view=d.in_view.mean(),
                 median=d.depth_median_m.median(), cross1=cross.get(1, 0), cross0=cross.get(0, 0), crossm1=cross.get(-1, 0),
                 proj_train=proj.get('train', 0), proj_test=proj.get('test', 0),
                 tov=d.depth_model_trained_on_video.mean(), tof=d.depth_model_trained_on_frame.mean())
    test_unseen = d[(d.pie_benchmark_split == 'test')].depth_model_trained_on_video.mean()

    card = f'''---
license: other
license_name: research-only
license_link: https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL
pretty_name: PIE Pedestrian Metric Depth (pie_da2)
tags:
- pedestrian-intention
- pedestrian-crossing-prediction
- metric-depth
- monocular-depth
- autonomous-driving
- pie
size_categories:
- 100K<n<1M
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
  - split: validation
    path: data/validation-*.parquet
  - split: test
    path: data/test-*.parquet
---

# PIE Pedestrian Metric Depth (pie_da2)

Metric depth, in meters, for **every annotated pedestrian box** in the
[PIE dataset](https://github.com/aras62/PIE) (Pedestrian Intention Estimation): **{stats['rows']:,} boxes** of
**{stats['peds']:,} pedestrians** in **{stats['frames']:,} frames** of all **{stats['videos']} videos**, at the full 30 fps.
The depth comes from **pie_da2**, our lightweight monocular metric depth model
(Depth Anything V2 Small, 24.8M parameters).

![Overview: one PIE frame with per-pedestrian depth, and two crossing pedestrians seen from above](meta/overview.png)

Each row puts the **inputs** next to the **outputs**:
- **Inputs:** the PIE annotations for one pedestrian in one frame (box, behavior and crossing labels, attributes)
  and the ego vehicle's speed.
- **Outputs:** what pie_da2 predicts for that pedestrian (median depth, depth spread, 3D position).

It is meant as an extra input for pedestrian crossing and intention models, for example adding
"how far away is this pedestrian, and how is that changing" to a context-fusion transformer.

Code, model training and full evaluation: GitHub `djpaul-dev/metric_depth_network`.
Model weights: [`DJPAUL25/metric_depth_network-dp2`](https://huggingface.co/DJPAUL25/metric_depth_network-dp2)
(`pie_dp2_run1/epoch_1.pth`).

## Quick start

```python
from datasets import load_dataset
ds = load_dataset("DJPAUL25/pie-pedestrian-depth")         # splits: train / validation / test (PIE benchmark split)
df = ds["train"].to_pandas()

# one pedestrian's track over time
track = df[df.ped_id == "1_1_7"].sort_values("frame")
print(track[["frame", "time_s", "cross", "obd_speed_kmh", "depth_median_m", "forward_m", "lateral_m"]])
```

Or read the Parquet files directly: `pd.read_parquet("data/train-set01_video_0001.parquet")`.

## The PIE dataset

PIE ([Rasouli et al., ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/html/Rasouli_PIE_A_Large-Scale_Dataset_and_Models_for_Pedestrian_Intention_Estimation_and_ICCV_2019_paper.html))
was recorded in downtown **Toronto** from a car driving through city streets, to study when and whether
pedestrians intend to cross.

| | |
|---|---|
| Recording | 6 sessions (`set01`–`set06`), {stats['videos']} videos of ~10 minutes each, **~8.4 hours** of driving |
| Video | 1920 × 1080, 30 fps, **909,480 frames** in total |
| Camera | wide-angle dashcam behind the windshield (**fisheye, ~110° field of view**), 1.27 m above the road |
| Pedestrian boxes | 738,970 boxes in 292,930 frames (every frame where an annotated pedestrian is visible) |
| Pedestrians with attributes | 1,842 (the ones whose behavior is labeled) |
| Other annotations | vehicles, traffic lights, signs, crosswalks, transit stations (not used here) |
| Ego vehicle | per frame: OBD speed, GPS speed and position, heading, IMU |

**PIE's annotations come in three levels:**
- **Per box (each pedestrian, each frame):** bounding box, occlusion, and behavior: `action` (walking or standing),
  `look` (looking at the car or not), `cross` (crossing, not crossing, or crossing irrelevant), `gesture`.
- **Per pedestrian (the whole track):** `crossing`, which is the main label for crossing prediction:
  - `1` = crosses in front of the car ({stats['cross1']:,} pedestrians)
  - `0` = does not cross ({stats['cross0']:,})
  - `-1` = irrelevant, e.g. too far or not near the road ({stats['crossm1']:,})

  Each pedestrian also has `intention_prob` (human-rated probability that they intend to cross), event frames
  (`exp_start_point`, `critical_point`, `crossing_point`), `age` and `gender`, and context (intersection type,
  signalized, traffic direction, number of lanes).
- **Per frame (ego vehicle):** speed, heading and other vehicle sensors.

PIE is released under the MIT license (copyright © 2019 Amir Rasouli, Iuliia Kotseruba; see `meta/PIE_LICENSE`).
This dataset copies PIE's annotations into each row for convenience. Use of PIE should cite the PIE paper.

## Splits

**The Hugging Face splits follow the standard PIE benchmark split**, which pedestrian crossing papers use:

| Split | Sets | Videos | Frames | Boxes (rows) | Pedestrians |
|---|---|---:|---:|---:|---:|
{chr(10).join(split_rows)}

**Our project's own split is in the `project_split` column.**
- The depth model was evaluated on 8 held-out videos (`test`), spread over all six sets:
  {', '.join(held)}.
- The other {stats['proj_train']} videos are `train`.

**What the depth model saw during training:**
- The depth model never saw any PIE labels (no boxes, crossing labels or behavior).
- It did train on **depth pseudo-labels for images** sampled at 2 fps from our project's 45 training videos.
- `depth_model_trained_on_video` is `True` when the row's video was one of those 45.
  That covers {stats['tov']:.0%} of all rows and {test_unseen:.0%} of PIE-benchmark `test` rows.
- `depth_model_trained_on_frame` is `True` when that exact frame was a training image ({stats['tof']:.1%} of rows).

For a strictly clean benchmark test set (depth model never saw the test images), use only `test` rows with
`depth_model_trained_on_video == False`, or retrain the depth model without `set03`.
No crossing information can leak this way, because the depth model only ever saw images and depth labels.

## Inputs: how each frame is processed

For every frame that contains at least one pedestrian box:

1. **Decode** the raw 1920 × 1080 frame from the PIE video.
2. **Undistort the fisheye** into a virtual pinhole camera: 960 × 540 pixels, focal length f = 403 px,
   principal point at the center (480, 270), same orientation as the real camera.
   - Uses PIE's own calibration (`meta/calibration_data.json`).
   - The image is remapped at 2× size, then area-downscaled 2×.
   - Pixels outside the original image are marked invalid (`meta/valid_mask.png`).
   - This is exactly the view the depth model was trained on; `meta/undistort.py` reproduces it.
3. **Run the model:** resize to 924 × 518 (bicubic), apply ImageNet normalization, run pie_da2 (bf16), and
   resize the output back to 960 × 540. The result is a **metric depth map in meters**, from 0 to 80 m.
4. **Measure each pedestrian:**
   - Map the PIE box (raw-image coordinates) into the undistorted view, giving `u0, v0, u1, v1`.
   - Read the depth in the box's **core**: the middle 40% of its width and 15–85% of its height. Using only
     the core avoids background pixels at the box edges.
   - Only valid (inside-the-image) pixels count.

## Outputs: columns

**Identifiers and splits**

| Column | Type | Meaning |
|---|---|---|
| `set_id`, `video_id`, `frame` | str, str, int | PIE set, video and 0-based frame index (30 fps) |
| `time_s` | float | `frame / 30` |
| `ped_id` | str | PIE pedestrian ID (e.g. `1_1_7`); the same across all frames of a track |
| `pie_benchmark_split` | str | `train` / `validation` / `test` (= the Hugging Face split) |
| `project_split` | str | `train` / `test` in our depth project |
| `depth_model_trained_on_video` / `_frame` | bool | see *Splits* |

**PIE annotations (inputs, copied from PIE)**

| Column | Meaning |
|---|---|
| `xtl, ytl, xbr, ybr` | box in the **raw 1920 × 1080 image** (pixels) |
| `occluded`, `occlusion` | occlusion flag, and level (`none` / `part` / `full`) |
| `action`, `look`, `cross`, `gesture` | per-frame behavior labels |
| `crossing` | per-pedestrian crossing label: 1 / 0 / -1 |
| `intention_prob` | human-rated probability of crossing intention |
| `exp_start_point`, `critical_point`, `crossing_point` | event frames for this pedestrian |
| `age`, `gender`, `intersection`, `signalized`, `traffic_direction`, `num_lanes` | pedestrian and scene attributes |
| `obd_speed_kmh`, `gps_speed_kmh`, `heading_deg` | ego-vehicle speed and heading for this frame |

**pie_da2 outputs**

| Column | Unit | Meaning |
|---|---|---|
| `u0, v0, u1, v1` | px | the box in the undistorted 960 × 540 view |
| `in_view` | bool | `False` if the box lies entirely outside the undistorted view (far image edges); depth columns are then null |
| `depth_pixels` | count | number of valid pixels in the box core |
| `depth_valid_frac` | 0–1 | share of the core inside the valid image area |
| **`depth_median_m`** | m | **main output:** median predicted depth in the box core. Depth is along the camera's viewing axis (z), not straight-line distance |
| `depth_p10_m`, `depth_p90_m` | m | 10th and 90th percentile of the core's depth. `p10` is the nearest part of the box; prefer it for small or far pedestrians, where the median can fall through to the background |
| `x_cam_m, y_cam_m, z_cam_m` | m | 3D position of the box-core center in the camera frame: x right, y down, z along the viewing axis (`z_cam_m = depth_median_m`) |
| `lateral_m` | m | sideways offset from the camera axis (right is positive) |
| `forward_m` | m | distance ahead along the road. Corrects for the camera's ~10° upward pitch, which is estimated, so treat this as approximate |
| `distance_m` | m | straight-line distance from the camera to the box-core center |

Across all rows, {stats['in_view']:.1%} of boxes are `in_view`; the median `depth_median_m` is {stats['median']:.1f} m.

## The depth model (pie_da2)

| | |
|---|---|
| Architecture | Depth Anything V2 Small (ViT-S encoder + DPT metric head), 24.8M parameters, max depth 80 m |
| Training | (1) fine-tuned on DDAD LiDAR (driving, 75,900 images); (2) fine-tuned on Depth Pro 2-H pseudo-labels of 33,472 PIE frames plus 15,000 DDAD LiDAR frames |
| Accuracy (DDAD val, LiDAR ground truth) | AbsRel 0.143, δ1 0.822, RMSE 5.92 m |
| Speed (NVIDIA L4) | 55 ms per 960 × 540 frame (bf16), 0.6 GB GPU memory |

**Known limitations** (PIE has no depth ground truth; measured with indirect checks on our held-out videos):
- **Pedestrians read too far:** about 6% farther than our LiDAR-only model, and the drift grows beyond ~15 m.
- **Small, distant pedestrians** can blend into the background; use `depth_p10_m` and filter on box size.
- **Each frame is predicted independently,** with no smoothing over time. Expect some frame-to-frame jitter;
  smoothing along a track helps.
- **Distances are measured from the camera,** not from the car's front bumper.

## License and citation

- **Depth values** come from a model trained on Depth Pro 2 outputs, which are under the Apple Machine Learning Research
  Model license (research use only). Use these values for **non-commercial research only**.
- **PIE annotations** copied here are MIT-licensed (see `meta/PIE_LICENSE`).

If you use this data, please cite PIE:

```bibtex
@inproceedings{{rasouli2019pie,
  title     = {{PIE: A Large-Scale Dataset and Models for Pedestrian Intention Estimation and Trajectory Prediction}},
  author    = {{Rasouli, Amir and Kotseruba, Iuliia and Kunic, Toni and Tsotsos, John K.}},
  booktitle = {{ICCV}},
  year      = {{2019}}
}}
```
'''
    open(os.path.join(args.out, 'README.md'), 'w').write(card)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()}, indent=1, default=str))
    print('\n'.join(split_rows))


if __name__ == '__main__':
    main()

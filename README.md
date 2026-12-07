# metric_depth_network

Lightweight metric monocular depth for **crosswatch** (pedestrian crossings, PIE dashcam footage, Toronto).
Model: **Depth Anything V2 Small** (ViT-S, 24.8M params, metric head, max 80 m), ~55 ms per frame on an L4 (3× faster and 18× fewer FLOPs than Depth Pro 2-H).

1. **DDAD LiDAR fine-tune** (`ddad_vits_run1`): fixes the off-the-shelf model's scale on driving cameras.
2. **Depth Pro 2 distillation**: PIE has no depth ground truth, so the large Depth Pro 2-H model (872M params)
   labels it. On DDAD, where LiDAR can referee, training on these labels alone gets ~93% of the LiDAR gain.
3. **PIE model** (`pie_dp2_run1`): run1 fine-tuned on Depth Pro 2 labels of PIE.

Details and all numbers: [RESULTS.md](RESULTS.md).

## Results

**DDAD validation** (LiDAR ground truth, all 6 cameras, 3,144 images; 95% CI from a scene-level bootstrap):

| Model | Trained on | AbsRel&nbsp;↓ | 95% CI | δ1 ↑ | RMSE (m) ↓ |
|---|---|---:|:---:|---:|---:|
| VKITTI, off the shelf | – | 0.859 | 0.822⁠–⁠0.898 | 0.212 | 14.87 |
| `ddad_vits_dp2distill_full` | Depth Pro 2-H labels only (no LiDAR) | 0.191 | 0.179⁠–⁠0.204 | 0.767 | 6.97 |
| `ddad_vits_run1` | DDAD LiDAR | 0.144 | 0.135⁠–⁠0.154 | 0.825 | 5.80 |
| **`pie_dp2_run1` (PIE model)** | run1, then PIE Depth Pro 2-H labels | **0.143** | 0.134⁠–⁠0.151 | 0.822 | 5.92 |
| Depth Pro 2-H (teacher, for reference) | – | 0.158 | 0.148⁠–⁠0.168 | 0.849 | 6.33 |

The distillation and LiDAR runs use the same images and training steps. The distilled model plateaus at ~0.19:
it is bounded by the teacher, but it learns the sky, which LiDAR never sees.

**PIE** (no ground truth; 8 held-out videos, 6,238 frames): the PIE model fixes the sky, gives sharp pedestrians and
poles, agrees with the teacher far better than run1 (AbsRel 0.108 vs 0.187), and is more consistent across
pedestrians, but reads pedestrians ~6% farther than run1 overall. See [RESULTS.md](RESULTS.md#pie).

![PIE examples](docs/figures/pie_dp2_examples.jpg)

DDAD validation, before/after LiDAR fine-tuning (image · LiDAR · VKITTI model · run1; red = near, blue = 60 m+).
The off-the-shelf model doubles distances on the wide 85° surround cameras (rows 2–4):

![DDAD validation examples](docs/figures/ddad_examples.jpg)

## Compute

**Inference** on one NVIDIA L4, one undistorted PIE frame (960×540), batch 1 (`tools/bench_speed.py`, `results/speed.json`).
All four of our checkpoints share the DA-V2 Small architecture, so they cost the same.

| Model | Params | GFLOPs / frame | Network time | End-to-end time | Throughput (batch 8) | Peak GPU memory |
|---|---:|---:|---:|---:|---:|---:|
| **DA-V2 Small** (bf16, input 924×518) | 24.8M | 254 | 55&nbsp;ms | 87&nbsp;ms | 18&nbsp;fps | 0.6&nbsp;GB |
| DA-V2 Small (fp32) | 24.8M | 254 | 60&nbsp;ms | 86&nbsp;ms | 15&nbsp;fps | 0.4&nbsp;GB |
| Depth Pro 2-H (bf16, teacher) | 872M | 4,604 | – | 170&nbsp;ms | – | 5.1&nbsp;GB |

End-to-end time includes the CPU resize and normalization in `infer_image`, which takes ~30 ms and could be moved to the GPU.
Our GPU has no xFormers, which would make DA-V2 faster.

**Training** cost, in hours on one L4:

| Model | Depth Pro 2 labeling | Training | Total |
|---|---:|---:|---:|
| `ddad_vits_run1` | – | 6.4&nbsp;h | 6.4&nbsp;h |
| `ddad_vits_dp2distill_full` | 4.6&nbsp;h (75,900 DDAD images) | 6.5&nbsp;h | 11.1&nbsp;h |
| `pie_dp2_run1` (PIE model) | 2.3&nbsp;h (39,710 PIE frames) | 2.5&nbsp;h | 4.8&nbsp;h on top of run1 (11.2&nbsp;h overall) |

## Weights

| Checkpoint | Hugging Face |
|---|---|
| `ddad_vits_run1/best.pth` | [`DJPAUL25/metric_depth_network`](https://huggingface.co/DJPAUL25/metric_depth_network) (public) |
| `pie_dp2_run1/epoch_1.pth` (**PIE model**), `ddad_vits_dp2distill_full/epoch_3.pth` | [`DJPAUL25/metric_depth_network-dp2`](https://huggingface.co/DJPAUL25/metric_depth_network-dp2) (public, research use only) |

Use `--encoder vits --max-depth 80`. **PIE frames must be undistorted first** (the camera is a ~110° fisheye):
use `tools/prepare_pie.py`, which produces a 960×540 pinhole view with f = 403 px.

```bash
scripts/download_weights.sh          # run1; or any exp/<run>/*.pth
cd Depth-Anything-V2/metric_depth
../../.venv/bin/python run.py --encoder vits --max-depth 80 \
  --load-from ../../exp/ddad_vits_run1/best.pth --img-path <image or dir> --outdir out --save-numpy
```
`--save-numpy` writes depth in meters (`*_raw_depth_meter.npy`).

## PIE pedestrian depth dataset

[`DJPAUL25/pie-pedestrian-depth`](https://huggingface.co/datasets/DJPAUL25/pie-pedestrian-depth) (public, research use only)
gives the PIE model's metric depth and 3D position for every annotated PIE pedestrian box: 738,970 boxes in all
53 videos at 30 fps. Each row also carries that box's PIE annotations, and the splits follow the PIE benchmark.
It was made with `tools/export_pie_ped_depth.py`, and its dataset card with `tools/make_hf_ped_depth_card.py`.

## Reproduce

Tested on Ubuntu, 1× NVIDIA L4 (24 GB), 8 CPU, 31 GB RAM. Disk: ~400 GB (DDAD raw 256 GiB, preprocessed 36 GB,
PIE 69 GiB) plus ~55 GB for Depth Pro 2 labels and PIE frames.

**1. Setup** (~5 min)
```bash
git clone https://github.com/djpaul-dev/metric_depth_network.git crosswatch_metricdepth && cd crosswatch_metricdepth
scripts/setup.sh
```
Creates `.venv`, clones Depth-Anything-V2 @ `a561b84` and applies `patches/depth_anything_v2_ddad.patch`, clones
PIE @ `7ffa27b` and unzips its annotations, downloads the DA-V2 Small checkpoints and the official DDAD ego masks
([TRI-ML/vidar](https://github.com/TRI-ML/vidar/tree/main/data/masks/ddad)).

Depth Pro 2 needs Python ≥ 3.11 and gets its own env:
```bash
uv venv .venv-dp2 --python 3.11 && uv pip install -p .venv-dp2 torch "git+https://github.com/apple-aiml-research/ml-depth-pro-2"
```

**2. Data**
```bash
scripts/download_ddad.sh    # ~1 h: streams the 275 GB tar and preprocesses alongside
scripts/download_pie.sh     # ~12 min: 53 videos, 69 GiB
.venv/bin/python tools/prepare_pie.py --pie PIE --dst data/pie_prep --workers 5
```
- **DDAD**: every camera image → 968×608; LiDAR projected into each camera (z-buffer, ego pixels masked), uint16 PNG
  depth×256. Official split: 75,900 train images, 3,144 val (every 8th frame). `data/ddad/` (raw) can be deleted afterwards.
- **PIE**: fisheye → 960×540 pinhole (f = 403 px), 2 fps, stopped-car frames thinned 10×; split by video
  (45 train videos / 33,472 frames, 8 held-out / 6,238). Also writes valid, hood and eval masks.

**3. Train and evaluate**

| Step | Command | Time (L4) |
|---|---|---|
| DDAD LiDAR fine-tune | `EXP=ddad_vits_run1 scripts/train_ddad_vits.sh` | 6.4 h |
| DDAD Depth Pro 2 labels | `.venv/bin/python tools/ddad_intrinsics.py`, then `.venv-dp2/bin/python tools/dp2_pseudolabel.py --train-list data/ddad_prep/train.txt --intrinsics data/ddad_prep/intrinsics.json --dst data/ddad_dp2_H > logs/dp2_pseudolabel_H.log` | 4.6 h |
| DDAD distillation | `scripts/step1_ddad_distill.sh`, then `scripts/step1b_ddad_distill_full.sh` | 6.5 h |
| PIE labels | `scripts/step3_pie_labels.sh` | 2.3 h |
| PIE fine-tune | `scripts/step4_pie_finetune.sh` | 2.5 h |
| Evaluate | `tools/eval_ddad_da2.py NAME=ckpt ...`, `tools/eval_pie.py NAME=ckpt ...` | |

The distillation ran in two stages (2 epochs on half the images, then 4 on all of them) so that it totals run1's
47,435 steps. The step scripts wait for each other's `DONE` lines in `logs/`. Eval numbers are in `results/*.json`.

**Plain-PyTorch alternative.** `train_pytorch.py` does the same steps in a single Python file: no torchrun or DDP,
one GPU. It reimplements the patched `train.py`, `dataset/ddad.py` and `util/loss.py`, and imports only the
`DepthAnythingV2` network from the Depth-Anything-V2 clone.

```bash
.venv/bin/python train_pytorch.py ddad_lidar       # = scripts/train_ddad_vits.sh
.venv-dp2/bin/python train_pytorch.py distill      # = step1 (labels the even half, then trains)
.venv-dp2/bin/python train_pytorch.py distill_full # = step1b
.venv-dp2/bin/python train_pytorch.py pie_labels   # = step3
.venv/bin/python train_pytorch.py pie_finetune     # = step4  [--replay 15000]
.venv/bin/python train_pytorch.py pie_boxweight    # = step4b [--box-weight 5]
.venv/bin/python train_pytorch.py train --exp X --train-list A --val-list B --init C   # = scripts/train.sh
```
Options `--epochs --bs --lr --workers` override each step's defaults. Steps that make Depth Pro 2 labels need an
env with both `depth_pro_2` and the training dependencies. The steps run one after another, so nothing waits on
`logs/`. Differences from the scripts: the 15,000 DDAD replay lines are drawn with Python's `random` (seed 0), not
`shuf`, and checkpoints are scored with `train.py`'s metrics (written to `results/ddad_val_pytorch.json`), without
the bootstrap CIs and depth bins of `tools/eval_ddad_da2.py`.

## Repo layout

```
patches/depth_anything_v2_ddad.patch   changes to upstream DA-V2: train.py, dataset/ddad.py, util/loss.py
scripts/                               setup, downloads, training launchers, pipeline steps
train_pytorch.py                       the training steps in plain PyTorch (single GPU, one file)
tools/prepare_ddad.py, ddad_common.py  DDAD preprocessing (no dependency on TRI's dgp library)
tools/prepare_pie.py                   PIE undistortion, sampling, split, masks
tools/dp2_pseudolabel*.py              Depth Pro 2 labels (DDAD, PIE)
tools/eval_ddad_*.py, eval_pie.py      evaluation (DDAD with GT; PIE ground-truth-free)
tools/make_*figure*.py                 README figures
exp/*/train.log, logs/, results/       training logs and eval numbers
```

Upstream changes: `--dataset ddad` with list files `img depth camera [lidar|dp2] [mask] [boxes]`, `--load-full`
(load encoder and metric head), `--eval-first`, per-camera eval, `--amp` (bf16), `--save-every-epoch`, and an
optional box-weighted loss. `dp2` labels treat the sky as 80 m and ignore teacher edge pixels.
On a single-GPU VM where NCCL fails ("Failed to initialize any NET plugin"), the launchers set
`NCCL_IB_DISABLE=1 NCCL_NET=Socket`.

## Licenses
Depth Anything V2 Small: Apache-2.0. DDAD: CC BY-NC-SA 4.0, so all weights here are non-commercial. PIE: see
`PIE/LICENSE`. Depth Pro 2: Apple ML Research Model license (research use only); weights trained on its labels are
kept in a separate repo and released for research use only.

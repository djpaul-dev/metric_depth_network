"""Qualitative example figures for the README: VKITTI init vs DDAD fine-tuned.

  docs/figures/ddad_examples.jpg  DDAD val: image | LiDAR GT | before | after  (rows = cameras)
  docs/figures/pie_examples.jpg   PIE: image | before | after                   (rows = clips)

Run from repo root:  .venv/bin/python tools/make_figures.py
"""
import os
import sys

import cv2
import matplotlib
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'Depth-Anything-V2', 'metric_depth'))
from depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402

MAX_D = 60.0            # color scale (m); depth beyond is drawn as farthest color
CMAP = matplotlib.colormaps['Spectral']
OUT = os.path.join(ROOT, 'docs', 'figures')
TILE_W = 640

DDAD_VAL = [  # (scene, camera, frame index within scene) - val scenes only
    ('000150', 'CAMERA_01', 30),
    ('000165', 'CAMERA_05', 20),
    ('000181', 'CAMERA_09', 40),
    ('000194', 'CAMERA_07', 10),
]
PIE_FRAMES = [  # (set, video, frame)
    ('set01', 'video_0001', 0),
    ('set03', 'video_0005', 2400),
    ('set04', 'video_0010', 1500),
    ('set06', 'video_0003', 3000),
]


def load(path):
    m = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384], max_depth=80)
    m.load_state_dict(torch.load(path, map_location='cpu'))
    return m.cuda().eval()


def colorize(d):
    x = np.clip(d / MAX_D, 0, 1)
    return (CMAP(x)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)  # near = red, far = blue


def colorize_sparse(gt, img):
    out = (img * 0.35).astype(np.uint8)
    ys, xs = np.nonzero(gt)
    col = colorize(gt[ys, xs][None])[0]
    for x, y, c in zip(xs, ys, col):
        cv2.circle(out, (int(x), int(y)), 2, tuple(int(v) for v in c), -1)
    return out


def tile(im, label):
    h, w = im.shape[:2]
    im = cv2.resize(im, (TILE_W, int(h * TILE_W / w)), interpolation=cv2.INTER_AREA)
    cv2.rectangle(im, (0, 0), (TILE_W, 34), (0, 0, 0), -1)
    cv2.putText(im, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def colorbar(width):
    h = 46
    bar = np.full((h, width, 3), 255, np.uint8)
    x0, x1 = 60, width - 60
    grad = colorize(np.linspace(0, MAX_D, x1 - x0)[None].repeat(14, 0))
    bar[6:20, x0:x1] = grad
    for v in range(0, int(MAX_D) + 1, 10):
        x = x0 + int((x1 - x0 - 1) * v / MAX_D)
        txt = f'{v} m' if v < MAX_D else f'{v}+ m'
        cv2.putText(bar, txt, (x - 14, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    return bar


def ddad_figure(base, ft):
    rows = []
    for scene, cam, idx in DDAD_VAL:
        lines = [l.split() for l in open(os.path.join(ROOT, 'data/ddad_prep', scene, 'files.txt'))]
        lines = [l for l in lines if l[2] == cam]
        ip, dp, _ = lines[min(idx, len(lines) - 1)]
        img = cv2.imread(ip)
        gt = cv2.imread(dp, cv2.IMREAD_UNCHANGED).astype(np.float32) / 256
        pb, pf = base.infer_image(img), ft.infer_image(img)
        m = (gt > 0) & (gt <= 80)
        rel = lambda p: np.mean(np.abs(p[m] - gt[m]) / gt[m])
        rows.append(np.hstack([
            tile(img, f'DDAD val {scene} {cam}'),
            tile(colorize_sparse(gt, img), 'LiDAR ground truth'),
            tile(colorize(pb), f'before (VKITTI)  AbsRel {rel(pb):.2f}'),
            tile(colorize(pf), f'after (DDAD ft)  AbsRel {rel(pf):.2f}'),
        ]))
    fig = np.vstack(rows)
    return np.vstack([fig, colorbar(fig.shape[1])])


def pie_figure(base, ft):
    rows = []
    for s, v, f in PIE_FRAMES:
        cap = cv2.VideoCapture(os.path.join(ROOT, 'PIE/PIE_clips', s, v + '.mp4'))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        assert ok, (s, v, f)
        pb, pf = base.infer_image(img), ft.infer_image(img)
        rows.append(np.hstack([
            tile(img, f'PIE {s}/{v} frame {f}'),
            tile(colorize(pb), f'before (VKITTI)  median {np.median(pb):.0f} m'),
            tile(colorize(pf), f'after (DDAD ft)  median {np.median(pf):.0f} m'),
        ]))
    fig = np.vstack(rows)
    return np.vstack([fig, colorbar(fig.shape[1])])


def main():
    os.makedirs(OUT, exist_ok=True)
    base = load(os.path.join(ROOT, 'checkpoints/depth_anything_v2_metric_vkitti_vits.pth'))
    ft = load(os.path.join(ROOT, 'exp/ddad_vits_run1/best.pth'))
    with torch.no_grad():
        cv2.imwrite(os.path.join(OUT, 'ddad_examples.jpg'), ddad_figure(base, ft), [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(os.path.join(OUT, 'pie_examples.jpg'), pie_figure(base, ft), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print('wrote', OUT)


if __name__ == '__main__':
    main()

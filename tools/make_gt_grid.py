"""Depth map grid on DDAD val (held-out scenes): image | LiDAR ground truth | original VKITTI checkpoint | DDAD run1 | PIE model.

One row per camera; per-image AbsRel against the LiDAR in each title. Same color scale everywhere.
Writes docs/figures/ddad_gt_grid.jpg.  Run from repo root:  .venv/bin/python tools/make_gt_grid.py
"""
import os, sys
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_figures import load, colorize, colorize_sparse, tile, colorbar, OUT, ROOT  # noqa: E402

ROWS = [  # (scene, camera, frame index within that camera's sequence) - val scenes 000150-000199
    ('000150', 'CAMERA_01', 30),
    ('000158', 'CAMERA_01', 60),
    ('000165', 'CAMERA_05', 20),
    ('000172', 'CAMERA_06', 50),
    ('000181', 'CAMERA_09', 40),
    ('000194', 'CAMERA_07', 10),
]


def main():
    orig = load(os.path.join(ROOT, 'checkpoints', 'depth_anything_v2_metric_vkitti_vits.pth'))
    run1 = load(os.path.join(ROOT, 'exp', 'ddad_vits_run1', 'best.pth'))
    pie = load(os.path.join(ROOT, 'exp', 'pie_dp2_run1', 'epoch_1.pth'))
    rows = []
    for scene, cam, idx in ROWS:
        lines = [l.split() for l in open(os.path.join(ROOT, 'data', 'ddad_prep', scene, 'files.txt'))]
        lines = [l for l in lines if l[2] == cam]
        ip, dp, _ = lines[min(idx, len(lines) - 1)]
        img = cv2.imread(ip)
        gt = cv2.imread(dp, cv2.IMREAD_UNCHANGED).astype(np.float32) / 256
        with torch.no_grad():
            p0, p1, p2 = orig.infer_image(img), run1.infer_image(img), pie.infer_image(img)
        m = (gt > 0) & (gt <= 80)
        rel = lambda p: np.mean(np.abs(p[m] - gt[m]) / gt[m])
        view = 'front' if cam == 'CAMERA_01' else 'surround'
        rows.append(np.hstack([
            tile(img, f'Scene {scene}, {view} camera'),
            tile(colorize_sparse(gt, img), 'LiDAR ground truth'),
            tile(colorize(p0), f'Original (VKITTI)   AbsRel {rel(p0):.3f}'),
            tile(colorize(p1), f'DDAD run1   AbsRel {rel(p1):.3f}'),
            tile(colorize(p2), f'PIE model   AbsRel {rel(p2):.3f}'),
        ]))
    fig = np.vstack(rows)
    fig = np.vstack([fig, colorbar(fig.shape[1])])
    path = os.path.join(OUT, 'ddad_gt_grid.jpg')
    cv2.imwrite(path, fig, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print('wrote', path, fig.shape)


if __name__ == '__main__':
    main()

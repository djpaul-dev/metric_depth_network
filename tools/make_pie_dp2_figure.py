"""README figure for the PIE distillation: held-out PIE frames (undistorted), columns
image | Depth Pro 2-H teacher | run1 (DDAD LiDAR) | PIE fine-tune (DP2-H pseudo-labels).

Run from repo root:  .venv/bin/python tools/make_pie_dp2_figure.py
"""
import os, sys
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_figures import load, colorize, tile, colorbar, OUT, TILE_W, MAX_D  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.path.join(ROOT, 'data', 'pie_dp2_H')
FRAMES = ['set04/video_0010/05580', 'set02/video_0002/04065', 'set01/video_0001/13755', 'set06/video_0003/04290']


def main():
    run1 = load(os.path.join(ROOT, 'exp', 'ddad_vits_run1', 'best.pth'))
    pie = load(os.path.join(ROOT, 'exp', 'pie_dp2_run1', 'epoch_1.pth'))
    mask = cv2.imread(os.path.join(ROOT, 'data', 'pie_prep', 'valid_mask.png'), 0) > 0
    rows = []
    for f in FRAMES:
        img = cv2.imread(os.path.join(ROOT, 'data', 'pie_prep', f + '.jpg'))
        raw = cv2.imread(os.path.join(LAB, f + '_dp2.png'), -1)
        teacher = np.where(raw == 65535, MAX_D * 2, raw / 256.0)
        with torch.no_grad():
            d1, d2 = run1.infer_image(img), pie.infer_image(img)
        cols = []
        for d, name in [(None, f), (teacher, 'Depth Pro 2-H (teacher)'), (d1, 'run1: DDAD LiDAR'), (d2, 'PIE fine-tune (DP2-H labels)')]:
            im = img if d is None else colorize(d)
            if d is not None:
                im[~mask] = 0
            cols.append(tile(im.copy(), name))
        rows.append(np.concatenate(cols, 1))
    fig = np.concatenate(rows + [colorbar(4 * TILE_W)], 0)
    cv2.imwrite(os.path.join(OUT, 'pie_dp2_examples.jpg'), fig, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print('wrote', os.path.join(OUT, 'pie_dp2_examples.jpg'), fig.shape)


if __name__ == '__main__':
    main()

"""4D point-cloud animation of held-out PIE clips with metric depth from the PIE model.

Per frame: undistort the raw fisheye frame exactly as tools/prepare_pie.py does (960x540 pinhole, f = 403 px),
predict metric depth with exp/pie_dp2_run1/epoch_1.pth, back-project every pixel to 3D, level the cloud
(the camera is pitched up 10 deg), and render it from an orbiting chase camera with a z-buffered splat renderer.
No smoothing across frames: what you see is the per-frame prediction.

Layout (1920x1080): input frame (top left), depth map (bottom left), 3D point cloud (right).
Writes docs/videos/pie_pointcloud.mp4 (H.264) and a small docs/videos/pie_pointcloud.gif.
Run from repo root:  .venv/bin/python tools/make_pointcloud_video.py [--view chase|eye|eye_static]

Views:
  chase  camera behind and above the car, orbiting +-20 deg (tall cloud panel on the right)   -> pie_pointcloud.*
  eye    camera at dashcam height, sliding +-SLIDE_M sideways (wide cloud panel at the bottom) -> pie_pointcloud_eyelevel.*
  eye_static  same camera as eye, without the sideways slide                                -> pie_pointcloud_eyelevel_static.*
"""
import argparse, json, os, sys
import cv2, numpy as np, torch
import imageio.v2 as imageio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from make_figures import load, colorize  # noqa: E402
from prepare_pie import build_maps  # noqa: E402

# held-out PIE videos only: (video, first frame, seconds)
CLIPS = [('set04/video_0010', 5520, 5), ('set02/video_0002', 3990, 5), ('set06/video_0003', 4230, 5)]
STEP = 2                 # 30 fps source -> 15 fps output
MAX_D, CAM_PITCH, UPSAMPLE = 45.0, np.radians(-10.0), 2
OUT_W, OUT_H = 1920, 1080
BG = (24, 24, 24)
VIEW, SLIDE_M, EYE_FOCAL = 'chase', 3.5, 0.46   # eye view: sideways slide amplitude (m), focal / width (~PIE's own FOV)
ORBIT_DEG, EYE_BACK, EYE_UP, FOCAL = 20.0, 16.0, 11.0, 0.50   # chase camera: orbit, distance behind, height (m), focal / width

intr = json.load(open(os.path.join(ROOT, 'data', 'pie_prep', 'intrinsics.json')))
F, CX, CY, W, H = intr['fx'], intr['cx'], intr['cy'], intr['width'], intr['height']
eval_mask = cv2.imread(os.path.join(ROOT, 'data', 'pie_prep', 'eval_mask.png'), 0) > 0
m1, m2, _ = build_maps(os.path.join(ROOT, 'PIE', 'camera_params', 'calibration_data.json'), 2 * W, 2 * H, 2 * F)


def undistort(img):
    return cv2.resize(cv2.remap(img, m1, m2, cv2.INTER_LINEAR), (W, H), interpolation=cv2.INTER_AREA)


def to_points(rgb, depth, up=UPSAMPLE):
    """Level 3D points (x right, y down, z forward; meters) and their colors.

    The depth map is upsampled `up`x (bilinear) before back-projection for a denser cloud; pixels next to
    depth discontinuities are dropped so no points are interpolated across object edges.
    """
    logd = np.log(np.maximum(depth, 1e-3))
    k = np.ones((3, 3), np.uint8)
    smooth = (cv2.dilate(logd, k) - cv2.erode(logd, k)) < np.log(1.12)   # drop flying pixels at depth edges
    keep = eval_mask & smooth & (depth < MAX_D)
    if up > 1:
        size = (W * up, H * up)
        depth = cv2.resize(depth, size, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
        keep = cv2.resize(keep.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    v, u = np.nonzero(keep)
    z = depth[v, u]
    x = ((u + 0.5) / up - 0.5 - CX) * z / F; y = ((v + 0.5) / up - 0.5 - CY) * z / F
    a = CAM_PITCH                                        # rotate camera frame into a level frame
    yl = y * np.cos(a) + z * np.sin(a); zl = -y * np.sin(a) + z * np.cos(a)
    return np.stack([x, yl, zl], 1), rgb[v, u]


def look_at(eye, target):
    fwd = target - eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(np.array([0.0, 1.0, 0.0]), fwd); right /= np.linalg.norm(right)   # y is down
    down = np.cross(fwd, right)
    return np.stack([right, down, fwd]), eye


def render(pts, cols, t, w, h):
    """Splat-render the cloud from a chase camera orbiting +-ORBIT_DEG around the ego car.

    Rendered at half resolution with 2x2 splats, small holes filled from neighbours, then upscaled: this keeps
    the road surface solid instead of striped where neighbouring pixel rows land far apart at grazing angles.
    """
    w2, h2 = w // 2, h // 2
    if VIEW in ('eye', 'eye_static'):                     # dashcam height, slides sideways (parallax) unless static
        dx = 0.0 if VIEW == 'eye_static' else SLIDE_M * np.sin(2 * np.pi * t / 8.0)
        eye = np.array([dx, -0.4, -1.5])
        target = np.array([dx * 0.3, -0.6, 25.0])
    else:                                                 # chase camera: behind and above, orbiting
        phi = np.radians(ORBIT_DEG) * np.sin(2 * np.pi * t / 8.0)
        target = np.array([0.0, 0.0, 18.0])
        eye = target + np.array([EYE_BACK * np.sin(phi), -EYE_UP, -EYE_BACK * np.cos(phi)])
    R, c = look_at(eye, target)
    p = (pts - c) @ R.T
    ok = p[:, 2] > 0.5
    p, cl = p[ok], cols[ok]
    f = (EYE_FOCAL if VIEW != 'chase' else FOCAL) * w2
    u = (f * p[:, 0] / p[:, 2] + w2 / 2).astype(np.int32)
    v = (f * p[:, 1] / p[:, 2] + h2 * 0.5).astype(np.int32)
    order = np.argsort(-p[:, 2])                          # far first, near overwrites
    u, v, cl = u[order], v[order], cl[order]
    img = np.zeros((h2, w2, 3), np.uint8); hit = np.zeros((h2, w2), bool)
    for du in (0, 1):
        for dv in (0, 1):
            uu_, vv_ = u + du, v + dv
            ok = (uu_ >= 0) & (uu_ < w2) & (vv_ >= 0) & (vv_ < h2)
            img[vv_[ok], uu_[ok]] = cl[ok]; hit[vv_[ok], uu_[ok]] = True
    k = np.ones((3, 3), np.uint8)
    kv = np.ones((5, 1), np.uint8)
    for kern, need in ((k, 0.34), (kv, 0.39), (k, 0.34)):   # fill pinholes and thin row gaps, not occlusion gaps
        grown = cv2.dilate(img, kern)
        nb = cv2.blur(hit.astype(np.float32), kern.shape[::-1])
        fill = ~hit & (nb >= need)
        img[fill] = grown[fill]; hit |= fill
    img[~hit] = BG
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)


def label(img, text, sub=None):
    cv2.rectangle(img, (0, 0), (img.shape[1], 40 if sub is None else 64), (0, 0, 0), -1)
    cv2.putText(img, text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    if sub:
        cv2.putText(img, sub, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def depth_bar(w):
    bar = np.full((34, w, 3), 0, np.uint8)
    bar[4:16, 20:w - 20] = colorize(np.linspace(0, 60, w - 40)[None].repeat(12, 0))
    for m in range(0, 61, 10):
        x = 20 + int((w - 41) * m / 60)
        cv2.putText(bar, f'{m} m' if m < 60 else '60+ m', (x - 14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
    return bar


def main():
    global VIEW
    ap = argparse.ArgumentParser(); ap.add_argument('--view', choices=['chase', 'eye', 'eye_static'], default='chase')
    VIEW = ap.parse_args().view
    name = {'chase': 'pie_pointcloud', 'eye': 'pie_pointcloud_eyelevel', 'eye_static': 'pie_pointcloud_eyelevel_static'}[VIEW]
    model = load(os.path.join(ROOT, 'exp', 'pie_dp2_run1', 'epoch_1.pth'))
    out_dir = os.path.join(ROOT, 'docs', 'videos'); os.makedirs(out_dir, exist_ok=True)
    mp4 = imageio.get_writer(os.path.join(out_dir, name + '.mp4'), fps=30 // STEP, codec='libx264',
                             quality=6, pixelformat='yuv420p', macro_block_size=8)
    gif_frames, t = [], 0.0
    bar = depth_bar(W)
    for vid, start, secs in CLIPS:
        cap = cv2.VideoCapture(os.path.join(ROOT, 'PIE', 'PIE_clips', vid + '.mp4'))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for i in range(secs * 30):
            ok, raw = cap.read()
            if not ok:
                break
            if i % STEP:
                continue
            bgr = undistort(raw)
            with torch.no_grad():
                d = model.infer_image(bgr)
            pts, cols = to_points(bgr, d)
            cloud = render(pts, cols, t, *((OUT_W, OUT_H - H) if VIEW != 'chase' else (OUT_W - W, OUT_H)))
            t += STEP / 30
            left_top = label(bgr.copy(), 'Input: PIE dashcam (held-out video)', f'{vid}, frame {start + i}')
            dm = colorize(d); dm[~eval_mask] = 0
            left_bot = label(dm, 'Metric depth: our PIE model')
            left_bot[-34:] = bar
            cloud = label(cloud, '3D point cloud (meters)', 'Depth Anything V2 Small, single frame, no smoothing')
            if VIEW != 'chase':
                frame = np.vstack([np.hstack([left_top, left_bot]), cloud])
            else:
                frame = np.hstack([np.vstack([left_top, left_bot]), cloud])
            mp4.append_data(frame[:, :, ::-1])
            if i % (STEP * 3) == 0:                       # GIF: whole layout, 640x360, 5 fps
                gif_frames.append(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        print('done', vid, flush=True)
    mp4.close()
    imageio.mimsave(os.path.join(out_dir, name + '.gif'), gif_frames, duration=1 / 5, loop=0)
    print('wrote', out_dir)


if __name__ == '__main__':
    main()

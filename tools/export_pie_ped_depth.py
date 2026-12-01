"""Per-pedestrian metric depth for every annotated PIE pedestrian box (all 53 videos, 30 fps), from the pie_da2 model.

For every frame that has at least one pedestrian box (292,930 frames, 738,970 boxes):
  1. decode the raw 1920x1080 fisheye frame,
  2. undistort it to the 960x540 pinhole view used in training (f = 403 px, principal point at the center),
     with the same 2x-oversampled remap + 2x2 area downscale as tools/prepare_pie.py, on the GPU,
  3. predict metric depth with exp/pie_dp2_run1/epoch_1.pth (DA-V2 Small, bf16, 518 px input like infer_image),
  4. map each box into the undistorted view and summarize the depth inside it.

Output: one Parquet file per video in <out>/data/{pie_benchmark_split}-{set}_{video}.parquet, plus <out>/meta/.
Resumable (skips videos already written). Run from repo root:
  .venv/bin/python tools/export_pie_ped_depth.py --out /data/crosswatch/hf_pie_ped_depth
"""
import argparse, json, os, sys, time, xml.etree.ElementTree as ET
import cv2, numpy as np, torch, torch.nn.functional as Fn
import pyarrow as pa, pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from make_figures import load  # noqa: E402
from prepare_pie import build_maps, HELDOUT  # noqa: E402

PIE = os.path.join(ROOT, 'PIE')
PREP = os.path.join(ROOT, 'data', 'pie_prep')
intr = json.load(open(os.path.join(PREP, 'intrinsics.json')))
F, CX, CY, W, H = intr['fx'], intr['cx'], intr['cy'], intr['width'], intr['height']
CAM_PITCH_DEG = -10.0          # camera pitched up ~10 deg (estimated in this project from the horizon)
BENCH = {'set01': 'train', 'set02': 'train', 'set04': 'train', 'set05': 'validation', 'set06': 'validation', 'set03': 'test'}
calib = json.load(open(os.path.join(PIE, 'camera_params', 'calibration_data.json')))
K0, D0 = np.array(calib['K']), np.array(calib['D']).reshape(4, 1)
KNEW = np.array([[F, 0, CX], [0, F, CY], [0, 0, 1]])
dev = torch.device('cuda')
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
NET_H, NET_W = 518, 924        # what DepthAnythingV2.image2tensor(img, 518) produces for 960x540


def undistort_grid():
    """grid_sample grid reproducing cv2.remap at 2x the target size (then a 2x2 average = INTER_AREA)."""
    mx, my = cv2.fisheye.initUndistortRectifyMap(K0, D0, np.eye(3), np.array([[2 * F, 0, 2 * CX], [0, 2 * F, 2 * CY], [0, 0, 1]]),
                                                 (2 * W, 2 * H), cv2.CV_32FC1)
    gx = (mx + 0.5) / 1920 * 2 - 1; gy = (my + 0.5) / 1080 * 2 - 1
    return torch.from_numpy(np.stack([gx, gy], -1))[None].to(dev)


def to_virtual(pts):
    return cv2.fisheye.undistortPoints(np.asarray(pts, np.float64).reshape(-1, 1, 2), K0, D0, P=KNEW).reshape(-1, 2)


def virtual_box(b):
    """Raw-image box -> undistorted-view box: undistort 12 points on the outline, take their bounds."""
    x0, y0, x1, y1 = b; t = np.linspace(0, 1, 4)
    pts = np.concatenate([np.stack([x0 + (x1 - x0) * t, np.full(4, y0)], 1), np.stack([x0 + (x1 - x0) * t, np.full(4, y1)], 1),
                          np.stack([np.full(2, x0), y0 + (y1 - y0) * t[1:3]], 1), np.stack([np.full(2, x1), y0 + (y1 - y0) * t[1:3]], 1)])
    p = to_virtual(pts)
    return p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()


def load_video_annotations(set_id, vid):
    attrs = {}
    for p in ET.parse(f'{PIE}/annotations_attributes/{set_id}/{vid}_attributes.xml').getroot().iter('pedestrian'):
        attrs[p.get('id')] = p.attrib
    boxes = {}
    for t in ET.parse(f'{PIE}/annotations/{set_id}/{vid}_annt.xml').getroot().iter('track'):
        if t.get('label') != 'pedestrian':
            continue
        for b in t.findall('box'):
            if b.get('outside') == '1':
                continue
            a = {x.get('name'): x.text for x in b.findall('attribute')}
            boxes.setdefault(int(b.get('frame')), []).append(dict(
                ped_id=a.get('id'), xtl=float(b.get('xtl')), ytl=float(b.get('ytl')), xbr=float(b.get('xbr')), ybr=float(b.get('ybr')),
                occluded=b.get('occluded') == '1', occlusion=a.get('occlusion'), action=a.get('action'), cross=a.get('cross'),
                look=a.get('look'), gesture=a.get('gesture')))
    obd = {int(f.get('id')): f.attrib for f in ET.parse(f'{PIE}/annotations_vehicle/{set_id}/{vid}_obd.xml').getroot().iter('frame')}
    return boxes, attrs, obd


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def inum(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


@torch.no_grad()
def predict(model, grid, raw_bgr_list):
    x = torch.from_numpy(np.stack(raw_bgr_list)).to(dev).permute(0, 3, 1, 2).float()[:, [2, 1, 0]] / 255.0   # RGB
    und = Fn.grid_sample(x, grid.expand(len(raw_bgr_list), -1, -1, -1), mode='bilinear', padding_mode='zeros', align_corners=False)
    und = Fn.avg_pool2d(und, 2)                                                              # 960x540
    inp = Fn.interpolate(und, (NET_H, NET_W), mode='bicubic', align_corners=False).clamp(0, 1)
    inp = (inp - MEAN) / STD
    with torch.autocast('cuda', dtype=torch.bfloat16):
        d = model(inp)
    d = Fn.interpolate(d.float()[:, None], (H, W), mode='bilinear', align_corners=True)[:, 0]
    return d.cpu().numpy(), und


def summarize(depth, valid, box):
    """Depth stats in the box core (middle 40% of width, 15-85% of height) of the undistorted box."""
    u0, v0, u1, v1 = box
    bw, bh = u1 - u0, v1 - v0
    cx0, cx1 = int(np.floor(u0 + 0.3 * bw)), int(np.ceil(u1 - 0.3 * bw))
    cy0, cy1 = int(np.floor(v0 + 0.15 * bh)), int(np.ceil(v1 - 0.15 * bh))
    if cx0 >= W or cy0 >= H or cx1 <= 0 or cy1 <= 0:          # core entirely outside the view (check before clamping)
        return None
    cx0, cy0 = max(cx0, 0), max(cy0, 0); cx1, cy1 = min(max(cx1, cx0 + 1), W), min(max(cy1, cy0 + 1), H)
    reg, m = depth[cy0:cy1, cx0:cx1], valid[cy0:cy1, cx0:cx1]
    vals = reg[m]
    if vals.size == 0:
        return None
    return dict(n=int(vals.size), frac=float(m.mean()), med=float(np.median(vals)),
                p10=float(np.percentile(vals, 10)), p90=float(np.percentile(vals, 90)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--only', nargs='*', help='set/video ids to process (default: all)')
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, 'data'), exist_ok=True)
    model = load(os.path.join(ROOT, 'exp', 'pie_dp2_run1', 'epoch_1.pth'))
    grid = undistort_grid()
    valid = cv2.imread(os.path.join(PREP, 'valid_mask.png'), 0) > 0
    train_frames = {(l.split()[1], int(l.split()[2])) for l in open(os.path.join(PREP, 'train.txt')) if l.strip()}
    model_train_videos = {v for v, _ in train_frames}
    a = np.radians(CAM_PITCH_DEG)

    vids = sorted((s, v[:-4]) for s in os.listdir(f'{PIE}/PIE_clips') for v in os.listdir(f'{PIE}/PIE_clips/{s}') if v.endswith('.mp4'))
    if args.only:
        vids = [x for x in vids if f'{x[0]}/{x[1]}' in args.only]
    t_all = time.time()
    for set_id, vid in vids:
        out_path = os.path.join(args.out, 'data', f'{BENCH[set_id]}-{set_id}_{vid}.parquet')
        if os.path.exists(out_path):
            continue
        t0 = time.time()
        boxes, attrs, obd = load_video_annotations(set_id, vid)
        need = sorted(boxes)
        key = f'{set_id}/{vid}'
        rows = []
        cap = cv2.VideoCapture(f'{PIE}/PIE_clips/{set_id}/{vid}.mp4')
        idx, ni, batch_f, batch_img = 0, 0, [], []

        def flush():
            depths, _ = predict(model, grid, batch_img)
            for fr, d in zip(batch_f, depths):
                o = obd.get(fr, {})
                for b in boxes[fr]:
                    vb = virtual_box((b['xtl'], b['ytl'], b['xbr'], b['ybr']))
                    s = summarize(d, valid, vb)
                    at = attrs.get(b['ped_id'], {})
                    row = dict(set_id=set_id, video_id=vid, frame=fr, time_s=fr / 30.0, ped_id=b['ped_id'],
                               pie_benchmark_split=BENCH[set_id], project_split='test' if key in HELDOUT else 'train',
                               depth_model_trained_on_video=key in model_train_videos,
                               depth_model_trained_on_frame=(key, fr) in train_frames,
                               xtl=b['xtl'], ytl=b['ytl'], xbr=b['xbr'], ybr=b['ybr'],
                               occluded=b['occluded'], occlusion=b['occlusion'], action=b['action'], cross=b['cross'],
                               look=b['look'], gesture=b['gesture'],
                               crossing=inum(at.get('crossing')), intention_prob=fnum(at.get('intention_prob')),
                               crossing_point=inum(at.get('crossing_point')), critical_point=inum(at.get('critical_point')),
                               exp_start_point=inum(at.get('exp_start_point')), age=at.get('age'), gender=at.get('gender'),
                               intersection=at.get('intersection'), signalized=at.get('signalized'),
                               traffic_direction=at.get('traffic_direction'), num_lanes=inum(at.get('num_lanes')),
                               obd_speed_kmh=fnum(o.get('OBD_speed')), gps_speed_kmh=fnum(o.get('GPS_speed')),
                               heading_deg=fnum(o.get('heading_angle')),
                               u0=float(vb[0]), v0=float(vb[1]), u1=float(vb[2]), v1=float(vb[3]))
                    if s is None:
                        row.update(in_view=False, depth_pixels=0, depth_valid_frac=0.0, depth_median_m=None, depth_p10_m=None,
                                   depth_p90_m=None, x_cam_m=None, y_cam_m=None, z_cam_m=None, lateral_m=None, forward_m=None,
                                   distance_m=None)
                    else:
                        z = s['med']; uc, vc = (vb[0] + vb[2]) / 2, (vb[1] + vb[3]) / 2
                        x = (uc - CX) * z / F; y = (vc - CY) * z / F
                        fwd = -y * np.sin(a) + z * np.cos(a)
                        row.update(in_view=True, depth_pixels=s['n'], depth_valid_frac=s['frac'], depth_median_m=s['med'],
                                   depth_p10_m=s['p10'], depth_p90_m=s['p90'], x_cam_m=float(x), y_cam_m=float(y), z_cam_m=float(z),
                                   lateral_m=float(x), forward_m=float(fwd), distance_m=float(np.sqrt(x * x + y * y + z * z)))
                    rows.append(row)
            batch_f.clear(); batch_img.clear()

        while ni < len(need):
            if idx != need[ni]:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, img = cap.read()
            if not ok:
                break
            batch_f.append(idx); batch_img.append(img); ni += 1; idx += 1
            if len(batch_f) == args.batch:
                flush()
        if batch_f:
            flush()
        tbl = pa.Table.from_pylist(rows)
        pq.write_table(tbl, out_path + '.tmp', compression='zstd')
        os.replace(out_path + '.tmp', out_path)
        print(f'{time.strftime("%H:%M:%S")} {key}: {len(need)} frames, {len(rows)} boxes, {time.time() - t0:.0f} s '
              f'(total {(time.time() - t_all) / 3600:.2f} h)', flush=True)


if __name__ == '__main__':
    main()

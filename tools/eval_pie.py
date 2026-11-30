"""Ground-truth-free evaluation on held-out PIE videos (frames from tools/prepare_pie.py).

Checks (all on the undistorted 960x540 pinhole frames, f=403):
  teacher   AbsRel vs Depth Pro 2-H pseudo-labels (label < 80 m, eval mask, teacher edges dropped)
  ped       pedestrian-height scale: Z_est = f * 1.70 m / box height, unoccluded adults/seniors,
            box not truncated; pred = median depth in the box core. Reports median(pred / Z_est)
            and median |log ratio|.
  ground    flat-road scale: road ROI in front of the car, frames with no annotated object in it;
            Z_ground = h / (v_n cos(a) + sin(a)), h = 1.27 m, a = camera pitch (down positive).
            Reports median per-frame ratio pred / Z_ground.
  jitter    car stopped (OBD speed == 0) at 30 fps: mean |log d_t - log d_t-1| over non-sky pixels.
The teacher itself (from its saved labels) is scored on ped/ground too.

usage: .venv/bin/python tools/eval_pie.py NAME=ckpt.pth ... [--every 3] [--pitch-down -10] [--out results/pie_heldout.json]
"""
import argparse, json, os, sys, xml.etree.ElementTree as ET
import cv2, numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'Depth-Anything-V2', 'metric_depth'))
from depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402

PREP = os.path.join(ROOT, 'data', 'pie_prep')
PIE = os.path.join(ROOT, 'PIE')
PED_H, CAM_H = 1.70, 1.27

ap = argparse.ArgumentParser()
ap.add_argument('ckpts', nargs='*')
ap.add_argument('--every', type=int, default=3)
ap.add_argument('--pitch-down', type=float, default=-10.0, help='deg; negative = camera pitched up')
ap.add_argument('--labels', default=os.path.join(ROOT, 'data', 'pie_dp2_H', 'heldout_dp2.txt'))
ap.add_argument('--jitter-segments', type=int, default=12)
ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'pie_heldout.json'))
args = ap.parse_args()

intr = json.load(open(os.path.join(PREP, 'intrinsics.json')))
F, CX, CY, W, H = intr['fx'], intr['cx'], intr['cy'], intr['width'], intr['height']
eval_mask = cv2.imread(os.path.join(PREP, 'eval_mask.png'), 0) > 0
calib = json.load(open(os.path.join(PIE, 'camera_params', 'calibration_data.json')))
K0, D0 = np.array(calib['K']), np.array(calib['D']).reshape(4, 1)
Knew = np.array([[F, 0, CX], [0, F, CY], [0, 0, 1]])


def to_virtual(pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.fisheye.undistortPoints(pts, K0, D0, P=Knew).reshape(-1, 2)


# ---------------- annotations ----------------
def load_annotations(vid):
    set_id, v = vid.split('/')
    ages = {p.get('id'): p.get('age') for p in ET.parse(f'{PIE}/annotations_attributes/{set_id}/{v}_attributes.xml').getroot().iter('pedestrian')}
    peds, objs = {}, {}
    for t in ET.parse(f'{PIE}/annotations/{set_id}/{v}_annt.xml').getroot().iter('track'):
        label = t.get('label')
        if label not in ('pedestrian', 'vehicle'):
            continue
        for b in t.findall('box'):
            if b.get('outside') == '1':
                continue
            fr = int(b.get('frame')); box = [float(b.get(k)) for k in ('xtl', 'ytl', 'xbr', 'ybr')]
            objs.setdefault(fr, []).append(box)
            if label == 'pedestrian':
                at = {a.get('name'): a.text for a in b.findall('attribute')}
                if at.get('occlusion') == 'none' and b.get('occluded') == '0' and ages.get(at.get('id')) in ('adult', 'senior'):
                    peds.setdefault(fr, []).append(box)
    return peds, objs


def obd(vid):
    set_id, v = vid.split('/')
    return {int(f.get('id')): float(f.get('OBD_speed')) for f in ET.parse(f'{PIE}/annotations_vehicle/{set_id}/{v}_obd.xml').getroot().iter('frame')}


# ---------------- geometry ----------------
a = np.radians(args.pitch_down)
v_n = (np.arange(H) - CY) / F
den = v_n * np.cos(a) + np.sin(a)
horizon = int(np.ceil(CY - np.tan(a) * F))
ROI_ROWS = (horizon + 45, 448)
ROI_COLS = (330, 630)
z_ground_rows = np.where(den > 0, CAM_H / np.maximum(den, 1e-6), np.inf)


def ped_samples(boxes):
    out = []
    for xtl, ytl, xbr, ybr in boxes:
        if xtl < 5 or ytl < 5 or xbr > 1915 or ybr > 1075:
            continue
        cx = (xtl + xbr) / 2
        (xt, yt), (xb, yb) = to_virtual([[cx, ytl], [cx, ybr]])
        hv = yb - yt
        if hv < 25:
            continue
        z = F * PED_H / hv
        if z > 60:
            continue
        wv = hv * (xbr - xtl) / (ybr - ytl)
        x0, x1 = int(round(xt - 0.2 * wv)), int(round(xt + 0.2 * wv)) + 1
        y0, y1 = int(round(yt + 0.15 * hv)), int(round(yt + 0.85 * hv)) + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue
        out.append((z, (y0, y1, x0, x1)))
    return out


def roi_free(objs):
    for xtl, ytl, xbr, ybr in objs:
        pts = to_virtual([[xtl, ytl], [xbr, ytl], [xtl, ybr], [xbr, ybr]])
        x0, y0 = pts.min(0); x1, y1 = pts.max(0)
        if x1 >= ROI_COLS[0] - 20 and x0 <= ROI_COLS[1] + 20 and y1 >= ROI_ROWS[0] - 10:
            return False
    return True


# ---------------- data ----------------
items = [l.split() for l in open(os.path.join(PREP, 'heldout.txt')) if l.strip()][::args.every]
labels = {}
if os.path.exists(args.labels):
    for l in open(args.labels):
        p = l.split()
        if p:
            labels[p[0]] = p[1]
ann = {vid: load_annotations(vid) for vid in sorted({it[1] for it in items})}


def read_label(path):
    raw = cv2.imread(path, -1)
    d = raw.astype(np.float32) / 256
    d[raw == 65535] = np.inf
    return d


def teacher_mask(lab):
    m = np.isfinite(lab) & (lab > 0) & (lab < 80) & eval_mask
    logd = np.log(np.clip(np.where(np.isfinite(lab), lab, 80), 1e-3, 80))
    jump = cv2.dilate(logd, np.ones((3, 3), np.uint8)) - cv2.erode(logd, np.ones((3, 3), np.uint8))
    return m & (jump < np.log(1.5))


def score(predict, name, use_teacher=True, do_jitter=True):
    ped, ground, tea = [], [], []
    for ip, vid, fr in items:
        fr = int(fr)
        pred = predict(ip)
        peds, objs = ann[vid]
        for z, (y0, y1, x0, x1) in ped_samples(peds.get(fr, [])):
            core = pred[y0:y1, x0:x1][eval_mask[y0:y1, x0:x1]]
            core = core[np.isfinite(core)]
            if core.size > 10:
                ped.append(np.median(core) / z)
        if roi_free(objs.get(fr, [])):
            rows = slice(*ROI_ROWS); cols = slice(*ROI_COLS)
            p = pred[rows, cols]; g = np.broadcast_to(z_ground_rows[rows, None], p.shape)
            m = eval_mask[rows, cols] & np.isfinite(p)
            if m.sum() > 100:
                ground.append(np.median(p[m] / g[m]))
        if use_teacher and ip in labels:
            lab = read_label(labels[ip]); m = teacher_mask(lab)
            if m.sum() > 100:
                tea.append(np.mean(np.abs(np.clip(pred[m], 1e-3, 80) - lab[m]) / lab[m]))
    ped, ground = np.array(ped), np.array(ground)
    res = {'n_ped': int(len(ped)), 'ped_ratio_median': float(np.median(ped)) if len(ped) else None,
           'ped_abslog_median': float(np.median(np.abs(np.log(ped)))) if len(ped) else None,
           'ped_within_25pct': float(np.mean(np.maximum(ped, 1 / ped) < 1.25)) if len(ped) else None,
           'n_ground': int(len(ground)), 'ground_ratio_median': float(np.median(ground)) if len(ground) else None,
           'ground_abslog_median': float(np.median(np.abs(np.log(ground)))) if len(ground) else None,
           'teacher_abs_rel': float(np.mean(tea)) if tea else None, 'n_teacher': len(tea)}
    if do_jitter:
        res['jitter'] = jitter(predict)
    return res


def jitter(predict):
    """Stopped segments in held-out videos, 30 fps raw frames, undistorted on the fly."""
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K0, D0, np.eye(3), np.array([[2 * F, 0, 2 * CX], [0, 2 * F, 2 * CY], [0, 0, 1]]),
                                                 (2 * W, 2 * H), cv2.CV_16SC2)
    vals, segs = [], 0
    for vid in sorted(ann):
        sp = obd(vid); frames = sorted(sp)
        run, starts = 0, []
        for f in frames:
            run = run + 1 if sp[f] == 0 else 0
            if run == 40:
                starts.append(f - 39)
        for s in starts[:2]:
            if segs >= args.jitter_segments:
                break
            cap = cv2.VideoCapture(f'{PIE}/PIE_clips/{vid}.mp4'); cap.set(cv2.CAP_PROP_POS_FRAMES, s + 5)
            prev = None
            for _ in range(30):
                ok, img = cap.read()
                if not ok:
                    break
                und = cv2.resize(cv2.remap(img, m1, m2, cv2.INTER_LINEAR), (W, H), interpolation=cv2.INTER_AREA)
                d = predict(und)
                m = eval_mask & np.isfinite(d) & (d < 70)
                if prev is not None:
                    mm = m & prev[1]
                    vals.append(np.mean(np.abs(np.log(d[mm]) - np.log(prev[0][mm]))))
                prev = (d, m)
            segs += 1
    return {'mean_abs_dlog': float(np.mean(vals)) if vals else None, 'segments': segs}


results = {}
if labels:
    cache = {}
    def teacher_predict(x):
        if isinstance(x, str):
            return read_label(labels[x]) if x in labels else np.full((H, W), np.nan)
        raise ValueError
    results['DepthPro2-H (labels)'] = score(teacher_predict, 'teacher', use_teacher=False, do_jitter=False)
for spec in args.ckpts:
    name, path = spec.split('=', 1)
    net = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384], max_depth=80)
    net.load_state_dict(torch.load(path, map_location='cpu')); net = net.cuda().eval()
    def predict(x, net=net):
        img = cv2.imread(x) if isinstance(x, str) else x
        with torch.no_grad():
            return net.infer_image(img)
    results[name] = score(predict, name)

os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump({'pitch_down_deg': args.pitch_down, 'every': args.every, 'results': results}, open(args.out, 'w'), indent=1)
print(f'held-out frames: {len(items)} (every {args.every}), pitch_down {args.pitch_down} deg, horizon row {horizon}, ground ROI rows {ROI_ROWS}')
print(f'{"model":28}{"ped n":>6}{"ped ratio":>10}{"|log|":>7}{"<25%":>6}{"gnd n":>7}{"gnd ratio":>10}{"|log|":>7}{"vs teacher":>11}{"jitter":>8}')
for n, r in results.items():
    f = lambda v, fmt: (fmt % v) if v is not None else '-'
    print(f'{n:28}{r["n_ped"]:6d}{f(r["ped_ratio_median"], "%10.3f")}{f(r["ped_abslog_median"], "%7.3f")}{f(r["ped_within_25pct"], "%6.2f")}'
          f'{r["n_ground"]:7d}{f(r["ground_ratio_median"], "%10.3f")}{f(r["ground_abslog_median"], "%7.3f")}'
          f'{f(r["teacher_abs_rel"], "%11.3f")}{f((r.get("jitter") or {}).get("mean_abs_dlog"), "%8.4f")}')

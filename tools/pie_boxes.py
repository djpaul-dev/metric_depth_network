"""Append PIE object boxes (pedestrians + vehicles, any occlusion) to a PIE training list.

Boxes are mapped from the raw fisheye 1920x1080 frame into the undistorted virtual pinhole frame
(tools/prepare_pie.py) by undistorting 12 points on the box outline and taking their bounding box.
Input lines  'img label PIE dp2 mask'; output lines add a 6th field 'x0,y0,x1,y1;...' (or '-').
Used by dataset/ddad.py --box-weight to up-weight object pixels in the loss.

usage: .venv/bin/python tools/pie_boxes.py data/pie_dp2_H/train_dp2.txt data/pie_dp2_H/train_dp2_boxes.txt
"""
import json, os, sys, xml.etree.ElementTree as ET
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIE, PREP = os.path.join(ROOT, 'PIE'), os.path.join(ROOT, 'data', 'pie_prep')
intr = json.load(open(os.path.join(PREP, 'intrinsics.json')))
W, H = intr['width'], intr['height']
Knew = np.array([[intr['fx'], 0, intr['cx']], [0, intr['fy'], intr['cy']], [0, 0, 1]])
c = json.load(open(os.path.join(PIE, 'camera_params', 'calibration_data.json')))
K0, D0 = np.array(c['K']), np.array(c['D']).reshape(4, 1)


def boxes_for(vid):
    set_id, v = vid.split('/')
    out = {}
    for t in ET.parse(f'{PIE}/annotations/{set_id}/{v}_annt.xml').getroot().iter('track'):
        if t.get('label') not in ('pedestrian', 'vehicle'):
            continue
        for b in t.findall('box'):
            if b.get('outside') == '1':
                continue
            out.setdefault(int(b.get('frame')), []).append([float(b.get(k)) for k in ('xtl', 'ytl', 'xbr', 'ybr')])
    return out


def to_virtual(box):
    x0, y0, x1, y1 = box
    t = np.linspace(0, 1, 4)
    pts = np.concatenate([np.stack([x0 + (x1 - x0) * t, np.full(4, y0)], 1), np.stack([x0 + (x1 - x0) * t, np.full(4, y1)], 1),
                          np.stack([np.full(2, x0), y0 + (y1 - y0) * t[1:3]], 1), np.stack([np.full(2, x1), y0 + (y1 - y0) * t[1:3]], 1)])
    p = cv2.fisheye.undistortPoints(pts.reshape(-1, 1, 2), K0, D0, P=Knew).reshape(-1, 2)
    bx0, by0 = np.clip(p.min(0), 0, [W - 1, H - 1]); bx1, by1 = np.clip(p.max(0), 0, [W - 1, H - 1])
    return None if bx1 - bx0 < 2 or by1 - by0 < 2 else f'{bx0:.0f},{by0:.0f},{bx1:.0f},{by1:.0f}'


src, dst = sys.argv[1], sys.argv[2]
cache, n_box, out = {}, 0, []
for line in open(src):
    parts = line.split()
    if not parts:
        continue
    rel = os.path.relpath(parts[0], os.path.realpath(PREP)) if os.path.isabs(parts[0]) else parts[0]
    set_id, v, f = rel.split(os.sep)[-3:]
    vid = f'{set_id}/{v}'
    if vid not in cache:
        cache[vid] = boxes_for(vid)
    bs = [b for b in (to_virtual(b) for b in cache[vid].get(int(f[:-4]), [])) if b]
    n_box += len(bs)
    out.append(' '.join(parts[:5] + [';'.join(bs) if bs else '-']))
open(dst, 'w').write('\n'.join(out) + '\n')
print(f'{len(out)} lines, {n_box} boxes, {sum(l.endswith("-") for l in out)} frames without boxes')

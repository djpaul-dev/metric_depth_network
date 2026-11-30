"""PIE -> undistorted, downscaled frames for pseudo-labeling and training.

PIE's dashcam is a fisheye (~110 deg HFOV; calibration in PIE/camera_params/calibration_data.json).
Frames are re-projected to a virtual pinhole camera (W x H, focal --focal, principal point at the
center, same orientation) so that pinhole-based depth models apply. Pixels outside the source image
are recorded in <dst>/valid_mask.png (255 = valid).

Sampling: every --stride-th frame (30 fps / 15 = 2 fps); while the car is stopped (OBD speed < 1 km/h)
only every --stopped-keep-th sampled frame is kept. Split by video (HELDOUT below).

Outputs: <dst>/<set>/<video>/<frame:05d>.jpg, <dst>/{train,heldout}.txt with lines
"img_path set/video frame", <dst>/intrinsics.json, <dst>/valid_mask.png, hood_mask.png, eval_mask.png (valid and not hood)
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import cv2
import numpy as np

cv2.setNumThreads(1)

# spread over all six sets; includes the four videos shown in the README figures
HELDOUT = ['set01/video_0001', 'set02/video_0002', 'set03/video_0005', 'set03/video_0013',
           'set04/video_0004', 'set04/video_0010', 'set05/video_0002', 'set06/video_0003']


def build_maps(calib_path, W, H, f):
    c = json.load(open(calib_path))
    K, D = np.array(c['K']), np.array(c['D']).reshape(4, 1)
    Knew = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float64)
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Knew, (W, H), cv2.CV_16SC2)
    return m1, m2, Knew


def speeds(pie_root, set_id, vid):
    p = os.path.join(pie_root, 'annotations_vehicle', set_id, f'{vid}_obd.xml')
    return {int(fr.get('id')): float(fr.get('OBD_speed')) for fr in ET.parse(p).getroot().findall('frame')}


def process(job):
    pie_root, set_id, vid, dst, args = job
    out_dir = os.path.join(dst, set_id, vid)
    done = os.path.join(out_dir, 'frames.txt')
    if os.path.exists(done):
        return open(done).read().splitlines()
    # remap at 2x the target size, then area-downscale (avoids aliasing)
    m1, m2, _ = build_maps(os.path.join(pie_root, 'camera_params', 'calibration_data.json'),
                           2 * args.width, 2 * args.height, 2 * args.focal)
    sp = speeds(pie_root, set_id, vid)
    cap = cv2.VideoCapture(os.path.join(pie_root, 'PIE_clips', set_id, vid + '.mp4'))
    os.makedirs(out_dir, exist_ok=True)
    lines, idx, n_stopped = [], 0, 0
    while True:
        if idx % args.stride:
            if not cap.grab():
                break
            idx += 1
            continue
        ok, img = cap.read()
        if not ok:
            break
        keep = True
        if sp.get(idx, 99.0) < 1.0:
            keep = n_stopped % args.stopped_keep == 0
            n_stopped += 1
        if keep:
            und = cv2.remap(img, m1, m2, cv2.INTER_LINEAR)
            und = cv2.resize(und, (args.width, args.height), interpolation=cv2.INTER_AREA)
            p = os.path.join(out_dir, f'{idx:05d}.jpg')
            cv2.imwrite(p, und, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines.append(f'{os.path.abspath(p)} {set_id}/{vid} {idx}')
        idx += 1
    with open(done + '.tmp', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    os.replace(done + '.tmp', done)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pie', required=True, help='PIE repo root (with PIE_clips/, annotations_vehicle/, camera_params/)')
    ap.add_argument('--dst', required=True)
    ap.add_argument('--width', type=int, default=960)
    ap.add_argument('--height', type=int, default=540)
    ap.add_argument('--focal', type=float, default=403.0)
    ap.add_argument('--stride', type=int, default=15)
    ap.add_argument('--stopped-keep', type=int, default=10)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)

    m1, m2, Knew = build_maps(os.path.join(args.pie, 'camera_params', 'calibration_data.json'), args.width, args.height, args.focal)
    probe = np.full((1080, 1920), 255, np.uint8)
    valid = cv2.remap(probe, m1, m2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
    cv2.imwrite(os.path.join(args.dst, 'valid_mask.png'), valid)
    # ego-vehicle hood (conservative parametric curve, fitted by eye on the default 960x540 f=403 view)
    yy, xx = np.mgrid[:args.height, :args.width]
    hood = yy >= 455 + 28 * ((xx - args.width / 2) / (args.width / 2)) ** 2
    cv2.imwrite(os.path.join(args.dst, 'hood_mask.png'), hood.astype(np.uint8) * 255)
    cv2.imwrite(os.path.join(args.dst, 'eval_mask.png'), ((valid > 0) & ~hood).astype(np.uint8) * 255)
    json.dump({'fx': args.focal, 'fy': args.focal, 'cx': args.width / 2, 'cy': args.height / 2,
               'width': args.width, 'height': args.height, 'source': 'fisheye-undistorted PIE'},
              open(os.path.join(args.dst, 'intrinsics.json'), 'w'), indent=1)

    vids = []
    for set_id in sorted(os.listdir(os.path.join(args.pie, 'PIE_clips'))):
        for f in sorted(os.listdir(os.path.join(args.pie, 'PIE_clips', set_id))):
            if f.endswith('.mp4'):
                vids.append((set_id, f[:-4]))
    jobs = [(args.pie, s, v, args.dst, args) for s, v in vids]
    train, held = [], []
    with Pool(args.workers) as pool:
        for (s, v), lines in zip(vids, pool.imap(process, jobs)):
            (held if f'{s}/{v}' in HELDOUT else train).extend(lines)
            print(f'{s}/{v}: {len(lines)} frames', flush=True)
    for name, lines in [('train.txt', train), ('heldout.txt', held)]:
        with open(os.path.join(args.dst, name), 'w') as fh:
            fh.write('\n'.join(lines) + '\n')
    print(f'train {len(train)} frames / {len({l.split()[1] for l in train})} videos, '
          f'heldout {len(held)} frames / {len({l.split()[1] for l in held})} videos')


if __name__ == '__main__':
    main()

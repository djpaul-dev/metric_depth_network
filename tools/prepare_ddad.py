"""Convert DDAD scenes into (image, sparse metric depth) pairs for Depth Anything V2.

For every sample and every camera:
  - image  -> JPEG at `--scale` of original resolution
  - LiDAR  -> projected into the camera (z-buffered), ego-vehicle pixels masked out,
              saved as uint16 PNG with depth_m * 256 (KITTI convention, 0 = invalid)

Writes <dst>/<scene>/files.txt with lines "img_path depth_path camera", then
`--make-splits` assembles train/val lists (official DDAD split: scenes 0-149 train, 150-199 val).

--watch processes scenes as a streaming `tar -xv` (log at --extract-log) finishes them.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ddad_common import CAMERAS, load_scene, project  # noqa: E402

cv2.setNumThreads(1)


def process_scene(job):
    scene_dir, dst, masks_dir, scale = job
    scene = os.path.basename(scene_dir.rstrip('/'))
    out_dir = os.path.join(dst, scene)
    done = os.path.join(out_dir, 'files.txt')
    if os.path.exists(done):
        return scene, 0
    masks = {}
    for cam in CAMERAS:
        m = cv2.imread(os.path.join(masks_dir, cam[-2:] + '.png'), cv2.IMREAD_GRAYSCALE)
        masks[cam] = m
    lines = []
    for s in load_scene(scene_dir):
        pts = np.load(s['lidar'])['data']
        for cam, (img_path, K, T) in s['cams'].items():
            img = cv2.imread(img_path)
            if img is None:
                raise RuntimeError(f'unreadable {img_path}')
            h0, w0 = img.shape[:2]
            h, w = int(round(h0 * scale)), int(round(w0 * scale))
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            Ks = K.copy()
            Ks[0, :] *= w / w0
            Ks[1, :] *= h / h0
            depth = project(pts, Ks, T, h, w)
            m = cv2.resize(masks[cam], (w, h), interpolation=cv2.INTER_NEAREST)
            depth[m == 0] = 0
            depth = np.clip(depth * 256.0, 0, 65535).astype(np.uint16)
            stem = os.path.splitext(os.path.basename(img_path))[0]
            cdir = os.path.join(out_dir, cam)
            os.makedirs(cdir, exist_ok=True)
            ip, dp = os.path.join(cdir, stem + '.jpg'), os.path.join(cdir, stem + '_depth.png')
            cv2.imwrite(ip, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(dp, depth)
            lines.append(f'{os.path.abspath(ip)} {os.path.abspath(dp)} {cam}')
    with open(done + '.tmp', 'w') as f:
        f.write('\n'.join(sorted(lines)) + '\n')
    os.replace(done + '.tmp', done)
    return scene, len(lines)


def completed_scenes(extract_log, extract_err):
    """Scenes in a streaming tar are contiguous: a scene is complete once a later one starts."""
    if not os.path.exists(extract_log):
        return [], False
    order = []
    with open(extract_log) as f:
        for line in f:
            parts = line.strip().split('/')
            if len(parts) >= 2 and parts[1].isdigit() and (not order or order[-1] != parts[1]):
                order.append(parts[1])
    err = open(extract_err).read() if os.path.exists(extract_err) else ''
    finished = 'EXIT=' in err
    ok = 'EXIT=0' in err  # on a failed/aborted stream the last scene may be truncated
    return (order if ok else order[:-1]), finished


def make_splits(dst, val_every=8):
    train, val = [], []
    for scene in sorted(os.listdir(dst)):
        fl = os.path.join(dst, scene, 'files.txt')
        if not scene.isdigit() or not os.path.exists(fl):
            continue
        lines = open(fl).read().splitlines()
        if int(scene) < 150:
            train += lines
        else:
            by_cam = {}
            for l in lines:
                by_cam.setdefault(l.split(' ')[2], []).append(l)
            for cam_lines in by_cam.values():
                val += cam_lines[::val_every]
    for name, lines in [('train.txt', train), ('val.txt', val)]:
        with open(os.path.join(dst, name), 'w') as f:
            f.write('\n'.join(lines) + '\n')
    n_train_scenes = len({l.split('/')[-3] for l in train})
    n_val_scenes = len({l.split('/')[-3] for l in val})
    print(f'splits: train {len(train)} imgs / {n_train_scenes} scenes, val {len(val)} imgs / {n_val_scenes} scenes')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='.../ddad_train_val')
    ap.add_argument('--dst', required=True)
    ap.add_argument('--masks', required=True)
    ap.add_argument('--scale', type=float, default=0.5)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--watch', action='store_true')
    ap.add_argument('--extract-log')
    ap.add_argument('--extract-err')
    ap.add_argument('--make-splits', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)

    def run(scenes):
        jobs = [(os.path.join(args.src, s), args.dst, args.masks, args.scale) for s in scenes
                if not os.path.exists(os.path.join(args.dst, s, 'files.txt'))]
        if not jobs:
            return
        with Pool(args.workers) as pool:
            for scene, n in pool.imap_unordered(process_scene, jobs):
                print(f'{time.strftime("%H:%M:%S")} scene {scene}: {n} pairs', flush=True)

    if args.watch:
        while True:
            scenes, finished = completed_scenes(args.extract_log, args.extract_err)
            run(scenes)
            if finished:
                break
            time.sleep(60)
    else:
        run(sorted(s for s in os.listdir(args.src) if s.isdigit()))
    if args.make_splits:
        make_splits(args.dst)


if __name__ == '__main__':
    main()

"""Write per-(scene, camera) focal length at preprocessed resolution: <dst>/intrinsics.json
{scene: {camera: [fx, fy, cx, cy]}} scaled by --scale (default 0.5, matching prepare_ddad.py)."""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True)
ap.add_argument('--dst', required=True)
ap.add_argument('--scale', type=float, default=0.5)
args = ap.parse_args()
out, n_multi = {}, 0
for scene_dir in sorted(glob.glob(os.path.join(args.src, '[0-9]*'))):
    calibs = glob.glob(os.path.join(scene_dir, 'calibration', '*.json'))
    n_multi += len(calibs) > 1
    c = json.load(open(calibs[0]))
    out[os.path.basename(scene_dir)] = {
        n: [i['fx'] * args.scale, i['fy'] * args.scale, i['cx'] * args.scale, i['cy'] * args.scale]
        for n, i in zip(c['names'], c['intrinsics']) if n.startswith('CAMERA')}
json.dump(out, open(os.path.join(args.dst, 'intrinsics.json'), 'w'), indent=1)
print(f'{len(out)} scenes, {n_multi} with >1 calibration file')

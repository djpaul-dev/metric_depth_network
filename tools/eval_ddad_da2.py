"""Score Depth Anything V2 (vits, metric) checkpoints on DDAD val LiDAR. Run with .venv.
usage: eval_ddad_da2.py NAME=ckpt.pth [NAME=ckpt.pth ...] [--every 1] [--out results.json]"""
import argparse, os, sys
import cv2, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'Depth-Anything-V2', 'metric_depth')); sys.path.insert(0, os.path.join(ROOT, 'tools'))
from depth_anything_v2.dpt import DepthAnythingV2
from ddad_eval_common import Scorer, print_summary, save

ap = argparse.ArgumentParser(); ap.add_argument('ckpts', nargs='+'); ap.add_argument('--every', type=int, default=1)
ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'ddad_val.json')); args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
lines = [l.split() for l in open(f'{ROOT}/data/ddad_prep/val.txt') if l.strip()][::args.every]
for spec in args.ckpts:
    name, path = spec.split('=', 1)
    m = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384], max_depth=80)
    m.load_state_dict(torch.load(path, map_location='cpu')); m = m.cuda().eval()
    sc = Scorer()
    with torch.no_grad():
        for ip, dp, cam in lines:
            gt = cv2.imread(dp, -1).astype(np.float32) / 256
            sc.add(m.infer_image(cv2.imread(ip)), gt, cam, ip.split('/')[-3])
    s = sc.summary(); print_summary(name, s); save(args.out, name, s)

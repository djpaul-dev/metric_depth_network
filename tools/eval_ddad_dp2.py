"""Score Depth Pro 2 on DDAD val LiDAR (known focal length). Run with .venv-dp2.
usage: eval_ddad_dp2.py --size H [--every 1] [--out results.json]"""
import argparse, json, os, sys
import cv2, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor
from ddad_eval_common import Scorer, print_summary, save

ap = argparse.ArgumentParser(); ap.add_argument('--size', default='H'); ap.add_argument('--every', type=int, default=1)
ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'ddad_val.json')); args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
K = json.load(open(f'{ROOT}/data/ddad_prep/intrinsics.json'))
lines = [l.split() for l in open(f'{ROOT}/data/ddad_prep/val.txt') if l.strip()][::args.every]
dev = torch.device('cuda')
model = DepthPro2.from_pretrained(f'apple/DepthPro2-{args.size}', precision=torch.bfloat16).to(dev).eval()
sc = Scorer()
for ip, dp, cam in lines:
    scene = ip.split('/')[-3]
    rgb = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
    d = model.infer(to_normalized_tensor(rgb, dev), f_px=K[scene][cam][0])['depth'].float().cpu().numpy()
    sc.add(d, cv2.imread(dp, -1).astype(np.float32) / 256, cam, scene)
s = sc.summary(); name = f'DepthPro2-{args.size}'; print_summary(name, s); save(args.out, name, s)

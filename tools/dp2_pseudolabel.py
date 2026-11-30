"""Depth Pro 2 pseudo-labels for the DDAD train split (dense metric depth, known focal length).

Output: <dst>/<scene>/<camera>/<stem>_dp2.png, uint16 = depth_m * 256 (clipped < 256 m);
65535 marks infinite/very far (sky). Same resolution as data/ddad_prep images (968x608).
Even frames (per scene+camera) are labeled first, then odd frames, so a half-set is usable early.
Writes <dst>/train_half.txt and <dst>/train_full.txt ("img_path depth_path camera") as each phase ends.
Resumable: existing label files are skipped.
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, torch
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor

ap = argparse.ArgumentParser()
ap.add_argument('--train-list', required=True)
ap.add_argument('--intrinsics', required=True)
ap.add_argument('--dst', required=True)
ap.add_argument('--size', default='H')
args = ap.parse_args()

K = json.load(open(args.intrinsics))
lines = [l.split() for l in open(args.train_list) if l.strip()]
groups = {}
for l in lines:
    groups.setdefault((l[0].split('/')[-3], l[2]), []).append(l)
phases = {'half': [], 'odd': []}
for key in sorted(groups):
    for i, l in enumerate(sorted(groups[key])):
        phases['half' if i % 2 == 0 else 'odd'].append(l)

def out_path(ip, cam):
    scene, stem = ip.split('/')[-3], os.path.splitext(os.path.basename(ip))[0]
    return os.path.join(args.dst, scene, cam, stem + '_dp2.png')

def write(path, depth):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    enc = np.where(np.isfinite(depth), np.clip(depth * 256, 1, 65534), 65535).astype(np.uint16)
    cv2.imwrite(path + '.tmp.png', enc); os.replace(path + '.tmp.png', path)

dev = torch.device('cuda')
model = DepthPro2.from_pretrained(f'apple/DepthPro2-{args.size}', precision=torch.bfloat16).to(dev).eval()
pool = ThreadPoolExecutor(4)
done_lines = []
for phase, items in phases.items():
    t0, n_new = time.time(), 0
    for k, (ip, dp, cam) in enumerate(items):
        op = out_path(ip, cam)
        if not os.path.exists(op):
            rgb = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
            d = model.infer(to_normalized_tensor(rgb, dev), f_px=K[ip.split('/')[-3]][cam][0])['depth']
            pool.submit(write, op, d.float().cpu().numpy()); n_new += 1
        done_lines.append(f'{ip} {op} {cam}')
        if k % 1000 == 0:
            el = time.time() - t0
            eta = (len(items) - k) * el / max(n_new, 1) / 3600 if n_new else 0
            print(f'{time.strftime("%H:%M:%S")} {phase} {k}/{len(items)}  phase ETA {eta:.1f} h', flush=True)
    pool.shutdown(wait=True); pool = ThreadPoolExecutor(4)
    name = 'train_half.txt' if phase == 'half' else 'train_full.txt'
    with open(os.path.join(args.dst, name), 'w') as f:
        f.write('\n'.join(done_lines) + '\n')
    print(f'{time.strftime("%H:%M:%S")} wrote {name}: {len(done_lines)} images', flush=True)

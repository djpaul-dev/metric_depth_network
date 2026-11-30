"""Depth Pro 2 pseudo-labels for prepared PIE frames (tools/prepare_pie.py output), single-frame mode.

(Video mode was tested on DDAD val at 2 Hz spacing and was worse: AbsRel 0.190 vs 0.157 single-frame.)
Output: <dst>/<set>/<video>/<frame>_dp2.png, uint16 depth*256, 65535 = infinite (sky).
For each input list X.txt writes <dst>/X_dp2.txt with training lines
"img_path label_path PIE dp2 <valid_mask.png>". Resumable.
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, torch
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor

ap = argparse.ArgumentParser()
ap.add_argument('--prep', required=True, help='tools/prepare_pie.py output dir')
ap.add_argument('--dst', required=True)
ap.add_argument('--lists', nargs='+', default=['train.txt', 'heldout.txt'])
ap.add_argument('--size', default='H')
args = ap.parse_args()

f_px = json.load(open(os.path.join(args.prep, 'intrinsics.json')))['fx']
mask = os.path.abspath(os.path.join(args.prep, 'valid_mask.png'))
dev = torch.device('cuda')
model = DepthPro2.from_pretrained(f'apple/DepthPro2-{args.size}', precision=torch.bfloat16).to(dev).eval()


def write(path, depth):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    enc = np.where(np.isfinite(depth), np.clip(depth * 256, 1, 65534), 65535).astype(np.uint16)
    cv2.imwrite(path + '.tmp.png', enc); os.replace(path + '.tmp.png', path)


for name in args.lists:
    items = [l.split() for l in open(os.path.join(args.prep, name)) if l.strip()]
    pool, out, t0, n_new = ThreadPoolExecutor(4), [], time.time(), 0
    for k, (ip, vid, frame) in enumerate(items):
        op = os.path.join(args.dst, vid, f'{int(frame):05d}_dp2.png')
        if not os.path.exists(op):
            rgb = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
            with torch.no_grad():
                d = model.infer(to_normalized_tensor(rgb, dev), f_px=f_px)['depth']
            pool.submit(write, op, d.float().cpu().numpy()); n_new += 1
        out.append(f'{ip} {op} PIE dp2 {mask}')
        if k % 1000 == 0 and n_new:
            rate = n_new / (time.time() - t0)
            print(f'{time.strftime("%H:%M:%S")} {name} {k}/{len(items)}  {rate:.1f} img/s  ETA {(len(items)-k)/rate/3600:.1f} h', flush=True)
    pool.shutdown(wait=True)
    with open(os.path.join(args.dst, name.replace('.txt', '_dp2.txt')), 'w') as fh:
        fh.write('\n'.join(out) + '\n')
    print(f'{time.strftime("%H:%M:%S")} wrote {name.replace(".txt", "_dp2.txt")}: {len(out)}', flush=True)

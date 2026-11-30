"""Benchmark Depth Pro 2 sizes on DDAD val: speed + accuracy vs LiDAR (<=80 m), known focal length."""
import json, os, sys, time
import cv2, numpy as np, torch
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = json.load(open(f'{ROOT}/data/ddad_prep/intrinsics.json'))
lines = [l.split() for l in open(f'{ROOT}/data/ddad_prep/val.txt') if l.strip()]
by_cam = {}
for l in lines: by_cam.setdefault(l[2], []).append(l)
sample = [c[i] for c in by_cam.values() for i in np.linspace(0, len(c) - 1, 10).astype(int)]
dev = torch.device('cuda')
for size in sys.argv[1:]:
    model = DepthPro2.from_pretrained(f'apple/DepthPro2-{size}', precision=torch.bfloat16).to(dev).eval()
    torch.cuda.reset_peak_memory_stats(); times, res = [], {}
    for k, (ip, dp, cam) in enumerate(sample):
        scene = ip.split('/')[-3]
        rgb = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
        x = to_normalized_tensor(rgb, dev)
        torch.cuda.synchronize(); t = time.time()
        d = model.infer(x, f_px=K[scene][cam][0])['depth'].float().cpu().numpy()
        torch.cuda.synchronize(); times.append(time.time() - t)
        gt = cv2.imread(dp, -1).astype(np.float32) / 256
        m = (gt > 0) & (gt <= 80); g, p = gt[m], np.clip(d[m], 1e-3, 1e4)
        grp = 'front' if cam == 'CAMERA_01' else 'surround'
        for gg in (grp, 'all'):
            r = res.setdefault(gg, {'absrel': [], 'd1': [], 'ratio': []})
            r['absrel'].append(np.mean(np.abs(p - g) / g)); r['d1'].append(np.mean(np.maximum(p / g, g / p) < 1.25))
            r['ratio'].append(np.median(p / g))
    t = np.median(times[3:])
    print(f'DepthPro2-{size}: {t*1000:.0f} ms/img @968x608, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB, '
          f'75,900 imgs ≈ {75900*t/3600:.1f} h', flush=True)
    for gg in ('front', 'surround', 'all'):
        r = res[gg]; print(f'   {gg:9} AbsRel {np.mean(r["absrel"]):.3f}  d1 {np.mean(r["d1"]):.3f}  pred/gt {np.median(r["ratio"]):.2f}', flush=True)
    del model; torch.cuda.empty_cache()

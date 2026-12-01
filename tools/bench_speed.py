"""Inference cost of the student (DA-V2 Small) and the teacher (Depth Pro 2-H) on one PIE frame (960x540).

Reports parameters, GFLOPs per frame (torch FlopCounterMode, 1 multiply-add = 2 FLOPs), median latency at
batch 1 (end-to-end incl. CPU resize/normalize, and network only), throughput at batch 8 (student only), and peak GPU memory.

usage: .venv/bin/python tools/bench_speed.py da2        (main env)
       .venv-dp2/bin/python tools/bench_speed.py dp2    (Depth Pro 2 env, Python >= 3.11)
"""
import json, os, sys, time
import cv2, numpy as np, torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, 'data', 'pie_prep', 'set04', 'video_0010', '05580.jpg')
dev = torch.device('cuda')
img = cv2.imread(IMG)


def timeit(fn, n=50, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def gflops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 1e9


out = {'gpu': torch.cuda.get_device_name(), 'image': '960x540 (undistorted PIE frame)'}
if sys.argv[1] == 'da2':
    sys.path.insert(0, os.path.join(ROOT, 'Depth-Anything-V2', 'metric_depth'))
    from depth_anything_v2.dpt import DepthAnythingV2
    m = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384], max_depth=80)
    m.load_state_dict(torch.load(os.path.join(ROOT, 'exp', 'pie_dp2_run1', 'epoch_1.pth'), map_location='cpu'))
    m = m.to(dev).eval()
    x, _ = m.image2tensor(img, 518)
    x = x.to(dev)
    out.update(model='DA-V2 Small (all our checkpoints)', params_M=sum(p.numel() for p in m.parameters()) / 1e6,
               net_input=f'{x.shape[3]}x{x.shape[2]}')
    with torch.no_grad():
        out['gflops'] = gflops(lambda: m(x))
        for name, amp in [('fp32', False), ('bf16', True)]:
            torch.cuda.reset_peak_memory_stats()
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                out[f'latency_ms_{name}'] = 1000 * timeit(lambda: m.infer_image(img, 518))
                out[f'net_only_ms_{name}'] = 1000 * timeit(lambda: m(x))
                out[f'peak_mem_GB_{name}'] = torch.cuda.max_memory_allocated() / 2**30  # batch 1
                xb = x.repeat(8, 1, 1, 1)
                out[f'fps_batch8_{name}'] = 8 / timeit(lambda: m(xb), n=20)
else:
    from depth_pro_2 import DepthPro2
    from depth_pro_2.model import to_normalized_tensor
    f_px = json.load(open(os.path.join(ROOT, 'data', 'pie_prep', 'intrinsics.json')))['fx']
    m = DepthPro2.from_pretrained('apple/DepthPro2-H', precision=torch.bfloat16).to(dev).eval()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    run = lambda: m.infer(to_normalized_tensor(rgb, dev), f_px=f_px)['depth']
    out.update(model='Depth Pro 2-H (teacher)', params_M=sum(p.numel() for p in m.parameters()) / 1e6)
    with torch.no_grad():
        out['gflops'] = gflops(run)
        torch.cuda.reset_peak_memory_stats()
        out['latency_ms_bf16'] = 1000 * timeit(run, n=20, warm=5)
        out['peak_mem_GB_bf16'] = torch.cuda.max_memory_allocated() / 2**30

print(json.dumps(out, indent=1))
path = os.path.join(ROOT, 'results', 'speed.json')
allr = json.load(open(path)) if os.path.exists(path) else {}
allr[sys.argv[1]] = out
json.dump(allr, open(path, 'w'), indent=1)

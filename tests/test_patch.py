"""Sanity checks for patches/depth_anything_v2_ddad.patch (PyTorch).

Needs the patched upstream code from scripts/setup.sh (Depth-Anything-V2/ at the pinned commit + our patch).
No GPU, data or downloaded weights are required; checks that need them are skipped.

Run from the repo root:
    .venv/bin/python tests/test_patch.py        # plain runner
    .venv/bin/python -m pytest tests/ -q        # or with pytest, if installed

What is checked:
  1. util/loss.py      SiLogLoss with weight=None is unchanged; uniform weights equal no weights; box weights
                       change the loss and still give gradients.
  2. dataset/ddad.py   LiDAR depth: 0 and > max_depth are invalid. Teacher (dp2) depth: sky (65535) and
                       > max_depth become max_depth and stay valid; edges are dropped. Masks drop pixels.
                       Box weights survive Resize/Crop with the right values.
  3. train.py logic    --load-full loads encoder + head; default loads the encoder only; the plain best.pth
                       state dict (DDP 'module.' prefix stripped) loads strictly and gives the same output.
  4. Training step     a few AdamW steps on one batch lower the loss (bf16 autocast on CUDA, fp32 on CPU).
  5. util/metric.py    eval_depth gives AbsRel 0 and d1 1 for a perfect prediction.
"""
import os
import sys
import tempfile

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = os.path.join(ROOT, 'Depth-Anything-V2', 'metric_depth')
if not os.path.isdir(MD):
    sys.exit(f'{MD} not found: run scripts/setup.sh first')
sys.path.insert(0, MD)

from dataset.ddad import DDAD, DP2_FAR  # noqa: E402
from depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402
from util.loss import SiLogLoss  # noqa: E402
from util.metric import eval_depth  # noqa: E402

MAX_D = 80.0
VITS = {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
VKITTI_CKPT = os.path.join(ROOT, 'checkpoints', 'depth_anything_v2_metric_vkitti_vits.pth')


def _skip(msg):
    try:
        import pytest
        pytest.skip(msg)
    except ImportError:
        raise _Skipped(msg)


class _Skipped(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------
# 1. Loss
# ---------------------------------------------------------------------------------------------------------------

def _original_silog(pred, target, valid_mask, lambd=0.5):
    """Upstream SiLogLoss.forward before the patch."""
    diff_log = torch.log(target[valid_mask]) - torch.log(pred[valid_mask])
    return torch.sqrt(torch.pow(diff_log, 2).mean() - lambd * torch.pow(diff_log.mean(), 2))


def test_silog_unweighted_matches_upstream():
    g = torch.Generator().manual_seed(0)
    pred = torch.rand(2, 32, 32, generator=g) * 50 + 1
    target = torch.rand(2, 32, 32, generator=g) * 50 + 1
    valid = torch.rand(2, 32, 32, generator=g) > 0.3
    crit = SiLogLoss()
    assert torch.allclose(crit(pred, target, valid), _original_silog(pred, target, valid, crit.lambd))
    # uniform weights must give the same value as no weights
    assert torch.allclose(crit(pred, target, valid, torch.full_like(pred, 3.0)), crit(pred, target, valid), atol=1e-6)


def test_silog_box_weight_changes_loss_and_has_grad():
    g = torch.Generator().manual_seed(1)
    target = torch.rand(1, 32, 32, generator=g) * 50 + 1
    pred = target.clone()
    pred[:, :, :16] *= 1.5          # error only in the left half
    pred.requires_grad_(True)
    valid = torch.ones_like(target, dtype=torch.bool)
    w = torch.ones_like(target)
    w[:, :, :16] = 5.0              # "box" over the erroneous half
    crit = SiLogLoss()
    plain, weighted = crit(pred, target, valid), crit(pred, target, valid, w)
    assert torch.isfinite(weighted) and not torch.allclose(plain, weighted)
    weighted.backward()
    assert pred.grad is not None and pred.grad.abs().sum() > 0


# ---------------------------------------------------------------------------------------------------------------
# 2. Dataset
# ---------------------------------------------------------------------------------------------------------------

def _write_sample(d, depth_m, raw_override=None, mask=None, hw=(48, 64)):
    """Write an RGB image, a uint16 depth PNG (meters * 256) and an optional mask; return their paths."""
    h, w = hw
    img = (np.random.default_rng(0).random((h, w, 3)) * 255).astype(np.uint8)
    img_p = os.path.join(d, 'img.png')
    cv2.imwrite(img_p, img)
    raw = np.round(depth_m * 256).clip(0, 65534).astype(np.uint16)
    if raw_override is not None:
        raw[raw_override[0]] = raw_override[1]
    dep_p = os.path.join(d, 'depth.png')
    cv2.imwrite(dep_p, raw)
    mask_p = None
    if mask is not None:
        mask_p = os.path.join(d, 'mask.png')
        cv2.imwrite(mask_p, mask.astype(np.uint8) * 255)
    return img_p, dep_p, mask_p


def _dataset(d, line, mode='val', **kw):
    lst = os.path.join(d, f'{mode}.txt')
    with open(lst, 'w') as f:
        f.write(line + '\n')
    return DDAD(lst, mode, max_depth=MAX_D, **kw)


def test_lidar_depth_validity():
    with tempfile.TemporaryDirectory() as d:
        depth = np.full((48, 64), 20.0, np.float32)
        depth[0, :] = 0.0       # no LiDAR return
        depth[1, :] = 100.0     # beyond max depth
        img_p, dep_p, _ = _write_sample(d, depth)
        s = _dataset(d, f'{img_p} {dep_p} CAMERA_01 lidar')[0]
        # val mode keeps depth at its original size, so values can be compared exactly
        assert s['depth'].shape == (48, 64)
        assert not s['valid_mask'][0].any() and not s['valid_mask'][1].any()
        assert s['valid_mask'][2:].all()
        assert torch.allclose(s['depth'][2:], torch.tensor(20.0))
        assert s['camera'] == 'CAMERA_01'
        assert s['image'].shape[0] == 3 and s['image'].shape[1] % 14 == 0 and s['image'].shape[2] % 14 == 0


def test_teacher_depth_sky_far_and_edges_dropped():
    with tempfile.TemporaryDirectory() as d:
        depth = np.full((48, 64), 10.0, np.float32)
        depth[:, 32:] = 40.0                        # 4x jump between columns 31 and 32
        depth[0, :] = 100.0                         # beyond max depth -> max depth, still valid
        img_p, dep_p, _ = _write_sample(d, depth, raw_override=((slice(40, 48), slice(0, 8)), DP2_FAR))
        s = _dataset(d, f'{img_p} {dep_p} pie dp2')[0]
        dep, valid = s['depth'], s['valid_mask']
        assert torch.allclose(dep[44, 4], torch.tensor(MAX_D)) and valid[44, 4]      # sky
        assert torch.allclose(dep[0, 10], torch.tensor(MAX_D)) and valid[0, 10]      # > max depth
        assert not valid[20, 31] and not valid[20, 32]                                # edge pixels ignored
        assert valid[20, 10] and valid[20, 50]                                        # away from the edge
        assert torch.allclose(dep[20, 10], torch.tensor(10.0)) and torch.allclose(dep[20, 50], torch.tensor(40.0))


def test_mask_drops_pixels():
    with tempfile.TemporaryDirectory() as d:
        mask = np.ones((48, 64), bool)
        mask[40:, :] = False                        # e.g. the car's hood
        img_p, dep_p, mask_p = _write_sample(d, np.full((48, 64), 15.0, np.float32), mask=mask)
        s = _dataset(d, f'{img_p} {dep_p} pie dp2 {mask_p}')[0]
        assert not s['valid_mask'][40:].any() and s['valid_mask'][5:35].all()


def test_box_weight_survives_transforms():
    """The weight map rides through Resize/Crop under the 'mask' key; its values must stay {1, box_weight}."""
    with tempfile.TemporaryDirectory() as d:
        mask = np.ones((48, 64), bool)
        img_p, dep_p, mask_p = _write_sample(d, np.full((48, 64), 15.0, np.float32), mask=mask)
        box_w = 5.0
        line = f'{img_p} {dep_p} pie dp2 {mask_p} 0,0,31,47'   # box over the left half
        s = _dataset(d, line, mode='train', box_weight=box_w)[0]
        assert 'weight' in s, 'box_weight > 0 in train mode must add sample["weight"]'
        w = s['weight']
        assert w.shape == s['depth'].shape == (518, 518)
        vals = set(np.unique(w.numpy()).round(4).tolist())
        assert vals <= {1.0, box_w}, f'weight values changed by the transforms: {sorted(vals)}'
        assert box_w in vals, 'no pixel kept the box weight (the crop always overlaps the left half)'
        # without box_weight, or in val mode, there is no weight map
        assert 'weight' not in _dataset(d, line, mode='train')[0]
        assert 'weight' not in _dataset(d, line, mode='val', box_weight=box_w)[0]


# ---------------------------------------------------------------------------------------------------------------
# 3. Checkpoint loading (same logic as the patched train.py)
# ---------------------------------------------------------------------------------------------------------------

def _model(seed):
    torch.manual_seed(seed)
    return DepthAnythingV2(**VITS, max_depth=MAX_D).eval()


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_load_full_vs_encoder_only():
    src = _model(0).state_dict()
    full, enc = _model(1), _model(2)
    full.load_state_dict(src, strict=True)                                                 # --load-full
    enc.load_state_dict({k: v for k, v in src.items() if 'pretrained' in k}, strict=False)  # default recipe
    assert _same(full.state_dict(), src)
    enc_sd = enc.state_dict()
    assert all(torch.equal(enc_sd[k], src[k]) for k in src if 'pretrained' in k)
    assert any(not torch.equal(enc_sd[k], src[k]) for k in src if 'pretrained' not in k), \
        'encoder-only load should leave the depth head untouched'


def test_plain_best_pth_roundtrip():
    """train.py saves best.pth with the DDP 'module.' prefix stripped; it must load strictly and match outputs."""
    model = _model(0)

    class Wrapped(torch.nn.Module):     # stands in for DistributedDataParallel's key layout
        def __init__(self, m):
            super().__init__()
            self.module = m

    wrapped_sd = Wrapped(model).state_dict()
    assert all(k.startswith('module.') for k in wrapped_sd)
    plain = {k.replace('module.', '', 1): v for k, v in wrapped_sd.items()}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'best.pth')
        torch.save(plain, p)
        fresh = _model(1)
        fresh.load_state_dict(torch.load(p, map_location='cpu'), strict=True)
    x = torch.rand(1, 3, 140, 140)
    with torch.no_grad():
        assert torch.allclose(model(x), fresh(x))


def test_vkitti_checkpoint_loads_full():
    if not os.path.isfile(VKITTI_CKPT):
        _skip(f'{VKITTI_CKPT} not downloaded')
    m = _model(0)
    m.load_state_dict(torch.load(VKITTI_CKPT, map_location='cpu'), strict=True)
    with torch.no_grad():
        out = m(torch.rand(1, 3, 140, 140))
    assert out.shape == (1, 140, 140) and (out >= 0).all() and (out <= MAX_D).all()


# ---------------------------------------------------------------------------------------------------------------
# 4. Training step
# ---------------------------------------------------------------------------------------------------------------

def test_few_steps_lower_loss():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = dev == 'cuda'                 # --amp: bf16 autocast, as in the patched train.py
    model = _model(0).to(dev).train()
    crit = SiLogLoss()
    opt = torch.optim.AdamW(
        [{'params': [p for n, p in model.named_parameters() if 'pretrained' in n], 'lr': 5e-6},
         {'params': [p for n, p in model.named_parameters() if 'pretrained' not in n], 'lr': 5e-5}],
        weight_decay=0.01)
    g = torch.Generator().manual_seed(0)
    img = torch.rand(2, 3, 140, 140, generator=g).to(dev)
    depth = (torch.rand(2, 140, 140, generator=g) * 30 + 5).to(dev)
    mask = depth <= MAX_D
    losses = []
    for _ in range(5):
        opt.zero_grad()
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            pred = model(img)
        loss = crit(pred.float(), depth, mask)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(np.isfinite(losses)), losses
    assert losses[-1] < losses[0], f'loss did not go down on a fixed batch: {losses}'


# ---------------------------------------------------------------------------------------------------------------
# 5. Metrics
# ---------------------------------------------------------------------------------------------------------------

def test_eval_depth_perfect_prediction():
    gt = torch.rand(1000) * 70 + 1
    r = eval_depth(gt.clone(), gt)
    assert abs(float(r['abs_rel'])) < 1e-6 and abs(float(r['d1']) - 1.0) < 1e-6
    r2 = eval_depth(gt * 2.0, gt)       # everything twice too far, like the off-the-shelf model on DDAD
    assert abs(float(r2['abs_rel']) - 1.0) < 1e-5 and float(r2['d1']) == 0.0


# ---------------------------------------------------------------------------------------------------------------

if __name__ == '__main__':
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f'PASS  {name}')
        except _Skipped as e:
            print(f'SKIP  {name}: {e}')
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f'FAIL  {name}: {type(e).__name__}: {e}')
    print(f'\n{len(tests) - failed}/{len(tests)} passed or skipped')
    sys.exit(1 if failed else 0)

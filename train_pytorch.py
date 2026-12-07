"""Plain-PyTorch version of scripts/*.sh (train.sh, train_ddad_vits.sh, step1*, step3, step4*).

Single GPU, no torchrun/DDP. Re-implements the patched DA-V2 metric_depth train.py, dataset/ddad.py and
util/loss.py; only the DepthAnythingV2 network is imported from the upstream clone (scripts/setup.sh).

usage:
  python train_pytorch.py ddad_lidar      [--exp ddad_vits_run1]            # train_ddad_vits.sh
  python train_pytorch.py distill                                           # step1_ddad_distill.sh
  python train_pytorch.py distill_full                                      # step1b_ddad_distill_full.sh
  python train_pytorch.py pie_labels                                        # step3_pie_labels.sh   (.venv-dp2)
  python train_pytorch.py pie_finetune    [--replay 15000]                  # step4_pie_finetune.sh
  python train_pytorch.py pie_boxweight   [--box-weight 5]                  # step4b_pie_boxweight.sh
  python train_pytorch.py train --exp X --train-list A --val-list B --init C  # train.sh
"""
import argparse
import json
import logging
import os
import random
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'Depth-Anything-V2', 'metric_depth'))

MAX_DEPTH = 80.0
MIN_DEPTH = 1e-3
IMG_SIZE = 518
DP2_FAR = 65535  # uint16 sentinel for infinite depth (sky) in Depth Pro 2 labels
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
VITS = {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
METRICS = ['d1', 'd2', 'd3', 'abs_rel', 'sq_rel', 'rmse', 'rmse_log', 'log10', 'silog']

log = logging.getLogger('train')


def p(*parts):
    return os.path.join(ROOT, *parts)


# ----------------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------------

def lower_bound_size(h, w, size=IMG_SIZE, multiple=14):
    """Keep aspect, both sides >= size, rounded to a multiple of 14 (DA-V2 Resize, 'lower_bound')."""
    scale = max(size / h, size / w)

    def fit(x):
        y = int(np.round(x / multiple) * multiple)
        return y if y >= size else int(np.ceil(x / multiple) * multiple)

    return fit(scale * h), fit(scale * w)


def load_depth(path, kind, max_depth=MAX_DEPTH, edge_ratio=1.5):
    """uint16 PNG (m * 256, 0 = invalid) -> float32 meters, 0 = invalid.

    lidar: sparse; > max_depth is invalid.
    dp2:   dense teacher label; sky / > max_depth -> max_depth (valid); pixels on depth jumps > edge_ratio dropped.
    """
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    depth = raw.astype(np.float32) / 256.0
    if kind == 'lidar':
        depth[depth > max_depth] = 0
        return depth
    depth[(raw == DP2_FAR) | (depth > max_depth)] = max_depth
    depth[raw == 0] = 0
    if edge_ratio:
        logd = np.log(np.maximum(depth, 1e-3))
        k = np.ones((3, 3), np.uint8)
        depth[(cv2.dilate(logd, k) - cv2.erode(logd, k)) > np.log(edge_ratio)] = 0
    return depth


class DepthList(Dataset):
    """List file lines: 'img depth camera [lidar|dp2] [mask.png] [x0,y0,x1,y1;...|-]'.

    train: resize (image cubic, depth/weight nearest) so the short side is 518, random 518x518 crop.
    val:   image resized the same way, depth kept at full resolution (prediction is upsampled to it).
    """

    def __init__(self, list_path, train, max_depth=MAX_DEPTH, box_weight=0.0):
        self.train, self.max_depth, self.box_weight = train, max_depth, box_weight
        self.lines = [l.split(' ') for l in open(list_path).read().splitlines() if l.strip()]
        self._masks = {}

    def __len__(self):
        return len(self.lines)

    def _mask(self, path):
        if path not in self._masks:
            self._masks[path] = cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 0
        return self._masks[path]

    def __getitem__(self, i):
        parts = self.lines[i]
        img_path, depth_path, camera = parts[:3]
        kind = parts[3] if len(parts) > 3 else 'lidar'

        image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        depth = load_depth(depth_path, kind, self.max_depth)
        if len(parts) > 4:
            depth[~self._mask(parts[4])] = 0

        weight = None
        if self.train and self.box_weight > 0:
            weight = np.ones(depth.shape, np.float32)
            if len(parts) > 5 and parts[5] != '-':
                for b in parts[5].split(';'):
                    x0, y0, x1, y1 = map(int, b.split(','))
                    weight[y0:y1 + 1, x0:x1 + 1] = self.box_weight

        h, w = lower_bound_size(*image.shape[:2])
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_CUBIC)
        image = ((image - MEAN) / STD).transpose(2, 0, 1)
        if self.train:
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
            if weight is not None:
                weight = cv2.resize(weight, (w, h), interpolation=cv2.INTER_NEAREST)
            t, l = np.random.randint(0, h - IMG_SIZE + 1), np.random.randint(0, w - IMG_SIZE + 1)
            image = image[:, t:t + IMG_SIZE, l:l + IMG_SIZE]
            depth = depth[t:t + IMG_SIZE, l:l + IMG_SIZE]
            if weight is not None:
                weight = weight[t:t + IMG_SIZE, l:l + IMG_SIZE]

        depth = torch.from_numpy(np.ascontiguousarray(depth))
        sample = {
            'image': torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)),
            'depth': depth,
            'valid_mask': (depth > 0) & (depth <= self.max_depth),
            'camera': camera,
            'image_path': img_path,
        }
        if weight is not None:
            sample['weight'] = torch.from_numpy(np.ascontiguousarray(weight))
        return sample


# ----------------------------------------------------------------------------------------------------------------
# Loss and metrics
# ----------------------------------------------------------------------------------------------------------------

def silog_loss(pred, target, mask, weight=None, lambd=0.5):
    """Scale-invariant log loss; with weight, means become weighted means."""
    d = torch.log(target[mask]) - torch.log(pred[mask])
    if weight is None:
        return torch.sqrt((d ** 2).mean() - lambd * d.mean() ** 2)
    w = weight[mask]
    w = w / w.sum()
    return torch.sqrt((w * d ** 2).sum() - lambd * (w * d).sum() ** 2)


def eval_depth(pred, target):
    ratio = torch.max(target / pred, pred / target)
    diff, dlog = pred - target, torch.log(pred) - torch.log(target)
    return {
        'd1': (ratio < 1.25).float().mean(),
        'd2': (ratio < 1.25 ** 2).float().mean(),
        'd3': (ratio < 1.25 ** 3).float().mean(),
        'abs_rel': (diff.abs() / target).mean(),
        'sq_rel': (diff ** 2 / target).mean(),
        'rmse': torch.sqrt((diff ** 2).mean()),
        'rmse_log': torch.sqrt((dlog ** 2).mean()),
        'log10': (torch.log10(pred) - torch.log10(target)).abs().mean(),
        'silog': torch.sqrt((dlog ** 2).mean() - 0.5 * dlog.mean() ** 2),
    }


@torch.no_grad()
def evaluate(model, loader, amp=True, max_depth=MAX_DEPTH):
    """Per-image metrics averaged over 'all' and per camera."""
    model.eval()
    sums, counts = {}, {}
    for s in loader:
        img = s['image'].cuda(non_blocking=True)
        depth, valid = s['depth'].cuda()[0], s['valid_mask'].cuda()[0]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            pred = model(img)
        pred = F.interpolate(pred.float()[:, None], depth.shape[-2:], mode='bilinear', align_corners=True)[0, 0]
        valid = valid & (depth >= MIN_DEPTH) & (depth <= max_depth)
        if valid.sum() < 10:
            continue
        cur = eval_depth(pred[valid], depth[valid])
        for g in ('all', s['camera'][0]):
            acc = sums.setdefault(g, dict.fromkeys(METRICS, 0.0))
            for k in METRICS:
                acc[k] += float(cur[k])
            counts[g] = counts.get(g, 0) + 1
    model.train()
    return {g: {**{k: v / counts[g] for k, v in sums[g].items()}, 'n': counts[g]} for g in sorted(sums)}


def log_results(results, writer, step, tag):
    log.info(f'[{tag}] {"group":>10} {"n":>6} ' + ' '.join(f'{k:>8}' for k in METRICS))
    for g, r in results.items():
        log.info(f'[{tag}] {g:>10} {r["n"]:>6} ' + ' '.join(f'{r[k]:8.3f}' for k in METRICS))
        for k in METRICS:
            writer.add_scalar(f'eval/{k}' if g == 'all' else f'eval_{g}/{k}', r[k], step)


# ----------------------------------------------------------------------------------------------------------------
# Model and training
# ----------------------------------------------------------------------------------------------------------------

def build_model(init=None, load_full=True, max_depth=MAX_DEPTH):
    from depth_anything_v2.dpt import DepthAnythingV2
    model = DepthAnythingV2(**VITS, max_depth=max_depth)
    if init:
        sd = torch.load(init, map_location='cpu')
        if load_full:  # encoder + metric head (fine-tune an existing metric model)
            model.load_state_dict(sd, strict=True)
        else:          # encoder only (original DA-V2 recipe)
            model.load_state_dict({k: v for k, v in sd.items() if 'pretrained' in k}, strict=False)
    return model


def train(exp, train_list, val_list, init, epochs=2, bs=8, lr=5e-6, workers=6, box_weight=0.0,
          eval_first=False, save_every_epoch=True, amp=True, max_depth=MAX_DEPTH):
    save = p('exp', exp)
    os.makedirs(save, exist_ok=True)
    log.addHandler(logging.FileHandler(os.path.join(save, 'train.log')))
    writer = SummaryWriter(save)
    torch.backends.cudnn.benchmark = True

    trainset = DepthList(train_list, train=True, max_depth=max_depth, box_weight=box_weight)
    valset = DepthList(val_list, train=False, max_depth=max_depth)
    trainloader = DataLoader(trainset, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=True,
                             drop_last=True, persistent_workers=workers > 0)
    valloader = DataLoader(valset, batch_size=1, shuffle=False, num_workers=workers, pin_memory=True)
    log.info(f'{exp}: train {len(trainset)}, val {len(valset)}, iters/epoch {len(trainloader)}, init {init}')

    model = build_model(init, load_full=True, max_depth=max_depth).cuda()
    enc = [q for n, q in model.named_parameters() if 'pretrained' in n]
    head = [q for n, q in model.named_parameters() if 'pretrained' not in n]
    opt = torch.optim.AdamW([{'params': enc, 'lr': lr}, {'params': head, 'lr': lr * 10}],
                            lr=lr, betas=(0.9, 0.999), weight_decay=0.01)
    total_iters = epochs * len(trainloader)
    best = {k: (0.0 if k.startswith('d') else 100.0) for k in METRICS}

    if eval_first:
        log_results(evaluate(model, valloader, amp, max_depth), writer, -1, 'baseline')

    for epoch in range(epochs):
        model.train()
        for i, s in enumerate(trainloader):
            img, depth, valid = s['image'].cuda(), s['depth'].cuda(), s['valid_mask'].cuda()
            weight = s['weight'].cuda() if 'weight' in s else None
            if random.random() < 0.5:  # horizontal flip, per batch
                img, depth, valid = img.flip(-1), depth.flip(-1), valid.flip(-1)
                weight = weight.flip(-1) if weight is not None else None

            mask = valid & (depth >= MIN_DEPTH) & (depth <= max_depth)
            if mask.sum() < 10:  # sparse LiDAR crop with (almost) no points
                continue

            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                pred = model(img)
            loss = silog_loss(pred.float(), depth, mask, weight)
            loss.backward()
            opt.step()

            it = epoch * len(trainloader) + i
            cur_lr = lr * (1 - it / total_iters) ** 0.9  # poly decay, head at 10x
            opt.param_groups[0]['lr'], opt.param_groups[1]['lr'] = cur_lr, cur_lr * 10
            writer.add_scalar('train/loss', loss.item(), it)
            if i % 100 == 0:
                log.info(f'epoch {epoch} iter {i}/{len(trainloader)} lr {cur_lr:.7f} loss {loss.item():.3f}')

        results = evaluate(model, valloader, amp, max_depth)
        log_results(results, writer, epoch, f'epoch {epoch}')
        overall = results['all']
        improved = overall['abs_rel'] < best['abs_rel']
        for k in METRICS:
            best[k] = max(best[k], overall[k]) if k.startswith('d') else min(best[k], overall[k])

        sd = model.state_dict()
        torch.save({'model': sd, 'optimizer': opt.state_dict(), 'epoch': epoch, 'previous_best': best},
                   os.path.join(save, 'latest.pth'))
        if save_every_epoch:
            torch.save(sd, os.path.join(save, f'epoch_{epoch}.pth'))
        if improved:
            torch.save(sd, os.path.join(save, 'best.pth'))
            log.info(f'saved best.pth (abs_rel {overall["abs_rel"]:.4f})')
    writer.close()
    return model


def eval_checkpoints(val_list, **ckpts):
    """tools/eval_ddad_da2.py equivalent (train.py-style metrics, per camera)."""
    loader = DataLoader(DepthList(val_list, train=False), batch_size=1, num_workers=6)
    out = {}
    for name, path in ckpts.items():
        out[name] = evaluate(build_model(path).cuda(), loader)
        log.info(f'== {name}: ' + ', '.join(f'{k} {out[name]["all"][k]:.3f}' for k in ('abs_rel', 'd1', 'rmse')))
    os.makedirs(p('results'), exist_ok=True)
    json.dump(out, open(p('results', 'ddad_val_pytorch.json'), 'w'), indent=1)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Depth Pro 2 pseudo-labels (teacher; needs .venv-dp2 with depth_pro_2)
# ----------------------------------------------------------------------------------------------------------------

def write_label(path, depth):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    enc = np.where(np.isfinite(depth), np.clip(depth * 256, 1, 65534), DP2_FAR).astype(np.uint16)
    cv2.imwrite(path + '.tmp.png', enc)
    os.replace(path + '.tmp.png', path)


@torch.no_grad()
def dp2_label(items, size='H'):
    """items: [(rgb_path, out_png, f_px)]; skips labels that already exist."""
    from depth_pro_2 import DepthPro2
    from depth_pro_2.model import to_normalized_tensor
    dev = torch.device('cuda')
    teacher = DepthPro2.from_pretrained(f'apple/DepthPro2-{size}', precision=torch.bfloat16).to(dev).eval()
    t0 = time.time()
    for k, (ip, op, f_px) in enumerate(items):
        if not os.path.exists(op):
            rgb = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
            write_label(op, teacher.infer(to_normalized_tensor(rgb, dev), f_px=f_px)['depth'].float().cpu().numpy())
        if k % 1000 == 0:
            log.info(f'labeled {k}/{len(items)} ({time.time() - t0:.0f} s)')


def ddad_dp2_lists(dst=p('data', 'ddad_dp2_H')):
    """Even frames per (scene, camera) = half set; all frames = full set. Lines 'img label camera dp2'."""
    K = json.load(open(p('data', 'ddad_prep', 'intrinsics.json')))
    groups = {}
    for l in (l.split() for l in open(p('data', 'ddad_prep', 'train.txt')) if l.strip()):
        groups.setdefault((l[0].split('/')[-3], l[2]), []).append(l)
    half, odd = [], []
    for key in sorted(groups):
        for i, (ip, _, cam) in enumerate(sorted(groups[key])):
            scene, stem = ip.split('/')[-3], os.path.splitext(os.path.basename(ip))[0]
            (half if i % 2 == 0 else odd).append((ip, os.path.join(dst, scene, cam, stem + '_dp2.png'), K[scene][cam][0], cam))
    return half, odd


def write_list(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'w').write('\n'.join(lines) + '\n')
    return path


# ----------------------------------------------------------------------------------------------------------------
# Pipeline steps (one per script)
# ----------------------------------------------------------------------------------------------------------------

VKITTI = p('checkpoints', 'depth_anything_v2_metric_vkitti_vits.pth')
DDAD_TRAIN, DDAD_VAL = p('data', 'ddad_prep', 'train.txt'), p('data', 'ddad_prep', 'val.txt')
DDAD_DP2, PIE_DP2 = p('data', 'ddad_dp2_H'), p('data', 'pie_dp2_H')
RUN1 = p('exp', 'ddad_vits_run1', 'best.pth')


def step_ddad_lidar(a):
    """train_ddad_vits.sh: VKITTI metric init -> DDAD LiDAR, 5 epochs, eval first."""
    train(a.exp or 'ddad_vits_run1', DDAD_TRAIN, DDAD_VAL, VKITTI, epochs=a.epochs or 5, bs=a.bs,
          lr=a.lr or 5e-6, workers=a.workers, eval_first=True, save_every_epoch=False)


def step_distill(a):
    """step1_ddad_distill.sh: label even half with Depth Pro 2-H, train 2 epochs on labels only (no LiDAR)."""
    half, _ = ddad_dp2_lists()
    dp2_label([(ip, op, f) for ip, op, f, _ in half])
    lst = write_list(os.path.join(DDAD_DP2, 'train_half_dp2.txt'), [f'{ip} {op} {cam} dp2' for ip, op, _, cam in half])
    exp = a.exp or 'ddad_vits_dp2distill'
    train(exp, lst, DDAD_VAL, VKITTI, epochs=a.epochs or 2, bs=a.bs, lr=a.lr or 5e-6, workers=a.workers)
    eval_checkpoints(DDAD_VAL, vkitti_init=VKITTI, run1_lidar=RUN1,
                     dp2distill_ep0=p('exp', exp, 'epoch_0.pth'), dp2distill_ep1=p('exp', exp, 'epoch_1.pth'))


def step_distill_full(a):
    """step1b: label odd half too, continue dp2distill/epoch_1 for 4 epochs on all 75,900 images (= run1's steps)."""
    half, odd = ddad_dp2_lists()
    dp2_label([(ip, op, f) for ip, op, f, _ in odd])
    lst = write_list(os.path.join(DDAD_DP2, 'train_full_dp2.txt'),
                     [f'{ip} {op} {cam} dp2' for ip, op, _, cam in half + odd])
    exp = a.exp or 'ddad_vits_dp2distill_full'
    train(exp, lst, DDAD_VAL, p('exp', 'ddad_vits_dp2distill', 'epoch_1.pth'), epochs=a.epochs or 4, bs=a.bs,
          lr=a.lr or 5e-6, workers=a.workers)
    eval_checkpoints(DDAD_VAL, **{f'dp2distill_full_ep{k + 2}': p('exp', exp, f'epoch_{k}.pth') for k in range(4)})


def step_pie_labels(a):
    """step3_pie_labels.sh: Depth Pro 2-H labels for PIE held-out + train. Lines 'img label PIE dp2 valid_mask'."""
    prep = p('data', 'pie_prep')
    f_px = json.load(open(os.path.join(prep, 'intrinsics.json')))['fx']
    mask = os.path.join(prep, 'valid_mask.png')
    for name in ('heldout.txt', 'train.txt'):
        items = [l.split() for l in open(os.path.join(prep, name)) if l.strip()]
        jobs = [(ip, os.path.join(PIE_DP2, vid, f'{int(fr):05d}_dp2.png'), f_px) for ip, vid, fr in items]
        dp2_label(jobs)
        write_list(os.path.join(PIE_DP2, name.replace('.txt', '_dp2.txt')), [f'{ip} {op} PIE dp2 {mask}' for ip, op, _ in jobs])


def pie_mix(pie_list, out, replay=15000, seed=0):
    """PIE teacher labels + a fixed random subset of DDAD LiDAR lines (replay against forgetting), shuffled."""
    rng = random.Random(seed)
    replay_path = os.path.join(PIE_DP2, 'ddad_lidar_replay.txt')
    if not os.path.exists(replay_path):
        ddad = [l for l in open(DDAD_TRAIN).read().splitlines() if l.strip()]
        write_list(replay_path, rng.sample(ddad, replay))
    lines = [l for f in (pie_list, replay_path) for l in open(f).read().splitlines() if l.strip()]
    rng.shuffle(lines)
    return write_list(out, lines)


def step_pie_finetune(a):
    """step4_pie_finetune.sh: run1 -> PIE Depth Pro 2 labels + 15k DDAD LiDAR replay, 3 epochs, lr 2.5e-6."""
    lst = pie_mix(os.path.join(PIE_DP2, 'train_dp2.txt'), os.path.join(PIE_DP2, 'train_mix.txt'), a.replay)
    train(a.exp or 'pie_dp2_run1', lst, DDAD_VAL, RUN1, epochs=a.epochs or 3, bs=a.bs, lr=a.lr or 2.5e-6,
          workers=a.workers)


def step_pie_boxweight(a):
    """step4b: as step 4, with loss weight box_weight inside PIE pedestrian/vehicle boxes, 2 epochs."""
    boxes = os.path.join(PIE_DP2, 'train_dp2_boxes.txt')
    if not os.path.exists(boxes):
        subprocess.run([sys.executable, p('tools', 'pie_boxes.py'), os.path.join(PIE_DP2, 'train_dp2.txt'), boxes], check=True)
    lst = pie_mix(boxes, os.path.join(PIE_DP2, 'train_mix_boxes.txt'), a.replay)
    train(a.exp or 'pie_dp2_boxw5', lst, DDAD_VAL, RUN1, epochs=a.epochs or 2, bs=a.bs, lr=a.lr or 2.5e-6,
          workers=a.workers, box_weight=a.box_weight)


def step_train(a):
    """train.sh: generic run on list files."""
    train(a.exp, a.train_list, a.val_list, a.init, epochs=a.epochs or 2, bs=a.bs, lr=a.lr or 5e-6,
          workers=a.workers, box_weight=a.box_weight)


STEPS = {'ddad_lidar': step_ddad_lidar, 'distill': step_distill, 'distill_full': step_distill_full,
         'pie_labels': step_pie_labels, 'pie_finetune': step_pie_finetune, 'pie_boxweight': step_pie_boxweight,
         'train': step_train}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=STEPS)
    ap.add_argument('--exp')
    ap.add_argument('--train-list')
    ap.add_argument('--val-list', default=DDAD_VAL)
    ap.add_argument('--init')
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--replay', type=int, default=15000)
    ap.add_argument('--box-weight', type=float, default=0.0)
    args = ap.parse_args()
    if args.step == 'pie_boxweight' and not args.box_weight:
        args.box_weight = 5.0
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    STEPS[args.step](args)

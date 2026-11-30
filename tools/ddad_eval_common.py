"""Shared DDAD-val scoring: LiDAR GT <= 80 m, prediction capped to [1e-3, 80] (inf -> 80)."""
import json
import numpy as np

BINS = [(0, 10), (10, 20), (20, 40), (40, 80)]


class Scorer:
    def __init__(self):
        self.img = {}   # group -> metric -> list (per-image means, like train.py)
        self.px = {}    # group -> bin -> [sum_absrel, n]

    def add(self, pred, gt, camera, scene):
        m = (gt > 0) & (gt <= 80)
        if m.sum() < 10:
            return
        g = gt[m]
        p = np.clip(np.nan_to_num(pred[m].astype(np.float64), nan=80.0, posinf=80.0), 1e-3, 80.0)
        ratio = np.maximum(p / g, g / p)
        r = {'abs_rel': np.mean(np.abs(p - g) / g), 'd1': np.mean(ratio < 1.25),
             'rmse': np.sqrt(np.mean((p - g) ** 2)), 'pred_over_gt': np.median(p / g),
             'abs_rel_medscaled': np.mean(np.abs(p * np.median(g) / np.median(p) - g) / g), 'scene': scene}
        for grp in ('all', 'front' if camera == 'CAMERA_01' else 'surround', camera):
            d = self.img.setdefault(grp, {})
            for k, v in r.items():
                d.setdefault(k, []).append(v)
            for lo, hi in BINS:
                b = (g > lo) & (g <= hi)
                acc = self.px.setdefault(grp, {}).setdefault(f'{lo}-{hi}', [0.0, 0])
                acc[0] += float(np.sum(np.abs(p[b] - g[b]) / g[b])); acc[1] += int(b.sum())

    def summary(self, n_boot=1000, seed=0):
        rng = np.random.default_rng(seed)
        out = {}
        for grp, d in self.img.items():
            res = {k: float(np.mean(v)) for k, v in d.items() if k != 'scene'}
            res['n'] = len(d['abs_rel'])
            # scene-level bootstrap CI for abs_rel
            scenes = np.array(d['scene']); ar = np.array(d['abs_rel']); us = np.unique(scenes)
            per = {s: ar[scenes == s] for s in us}
            boots = [np.mean(np.concatenate([per[s] for s in rng.choice(us, len(us))])) for _ in range(n_boot)]
            res['abs_rel_ci95'] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            res['abs_rel_by_depth'] = {b: (a / n if n else None) for b, (a, n) in self.px[grp].items()}
            out[grp] = res
        return out


def print_summary(name, s):
    print(f'== {name}')
    print(f'{"group":10}{"n":>6}{"abs_rel":>9}{"95% CI":>16}{"d1":>7}{"rmse":>7}{"pred/gt":>8}{"medscl":>8}   abs_rel by depth 0-10/10-20/20-40/40-80')
    for g in ['all', 'front', 'surround'] + sorted(k for k in s if k.startswith('CAMERA')):
        if g not in s:
            continue
        r = s[g]; ci = r['abs_rel_ci95']; bd = r['abs_rel_by_depth']
        print(f'{g:10}{r["n"]:6d}{r["abs_rel"]:9.3f}  [{ci[0]:.3f},{ci[1]:.3f}]{r["d1"]:7.3f}{r["rmse"]:7.2f}{r["pred_over_gt"]:8.2f}'
              f'{r["abs_rel_medscaled"]:8.3f}   ' + ' / '.join(f'{bd[b]:.3f}' if bd[b] is not None else '  -  ' for b in bd))


def save(path, name, s):
    try:
        allres = json.load(open(path))
    except FileNotFoundError:
        allres = {}
    allres[name] = s
    json.dump(allres, open(path, 'w'), indent=1)

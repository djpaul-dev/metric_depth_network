"""Slide figure: inference cost of our model (Depth Anything V2 Small) vs. Depth Pro 2-H (results/speed.json).

Writes docs/figures/compute_comparison.png (light) and compute_comparison_dark.png (dark), 1920x1080.
Run from repo root:  .venv/bin/python tools/make_compute_figure.py
"""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
r = json.load(open(os.path.join(ROOT, 'results', 'speed.json')))
da2, dp2 = r['da2'], r['dp2']
net = da2['net_only_ms_bf16']; e2e = da2['latency_ms_bf16']; pre = e2e - net

PANELS = [  # title, unit, ours (list of stacked segments), teacher, callout
    ('Parameters', 'M', [da2['params_M']], dp2['params_M'], 'fmt0'),
    ('Compute per frame', 'GFLOPs', [da2['gflops']], dp2['gflops'], 'fmt0'),
    ('Peak GPU memory', 'GB', [da2['peak_mem_GB_bf16']], dp2['peak_mem_GB_bf16'], 'fmt1'),
    ('Time per frame', 'ms', [net, pre], dp2['latency_ms_bf16'], 'fmt0'),
]
THEMES = {
    'light': dict(bg='#ffffff', ink='#191919', ink2='#666666', grid='#e6e6e6', ours='#257de0', ours2='#9dc8f7', teach='#a3a3a3'),
    'dark': dict(bg='#191919', ink='#efefef', ink2='#9c9c9c', grid='#333333', ours='#338ced', ours2='#1b64be', teach='#6b6b6b'),
}


def fmt(v, kind):
    return f'{v:,.1f}' if kind == 'fmt1' else f'{v:,.0f}'


def draw(theme, path):
    t = THEMES[theme]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': t['ink'], 'axes.labelcolor': t['ink2'],
                         'xtick.color': t['ink2'], 'ytick.color': t['ink']})
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.4), dpi=200, facecolor=t['bg'])
    fig.subplots_adjust(left=0.12, right=0.93, top=0.72, bottom=0.08, hspace=0.80, wspace=0.42)
    fig.text(0.04, 0.93, 'Ours vs. Depth Pro 2-H', fontsize=19, weight='bold', color=t['ink'])
    fig.text(0.04, 0.875, 'Inference cost per 960 × 540 PIE frame (batch size 1, NVIDIA L4, bf16)', fontsize=11, color=t['ink2'])

    for ax, (title, unit, ours, teach, kind) in zip(axes.flat, PANELS):
        ax.set_facecolor(t['bg'])
        h = 0.56
        ax.barh(1, teach, height=h, color=t['teach'], edgecolor=t['bg'], linewidth=1)
        left = 0
        for k, seg in enumerate(ours):
            ax.barh(0, seg, left=left, height=h, color=t['ours'] if k == 0 else t['ours2'], edgecolor=t['bg'], linewidth=1)
            left += seg
        xmax = teach * 1.42
        ax.set_xlim(0, xmax); ax.set_ylim(-0.6, 1.6)
        ax.set_yticks([0, 1], ['Ours', 'Depth Pro 2-H'], fontsize=9.5)
        ax.tick_params(axis='y', length=0)
        ax.tick_params(axis='x', labelsize=8, length=0)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:,.0f}' if v >= 10 or v == 0 else f'{v:g}'))
        ax.grid(axis='x', color=t['grid'], linewidth=0.8); ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axvline(0, color=t['ink2'], linewidth=1)
        pad = xmax * 0.015
        ax.text(teach + pad, 1, f'{fmt(teach, kind)}{"" if unit == "M" else " "}{unit}', va='center', fontsize=10, color=t['ink'])
        ratio = teach / ours[0]
        if len(ours) == 1:
            v = f'{ours[0]:.1f}' if title == 'Parameters' else fmt(ours[0], kind)
            ax.text(sum(ours) + pad, 0, f'{v}{"" if unit == "M" else " "}{unit}', va='center', fontsize=10, color=t['ink'], weight='bold')
            call = f'{ratio:.0f}× fewer' if title != 'Peak GPU memory' else f'{ratio:.0f}× less memory'
            if title == 'Compute per frame':
                call = f'{ratio:.0f}× fewer FLOPs'
            if title == 'Parameters':
                call = f'{ratio:.0f}× fewer parameters'
        else:
            ax.text(sum(ours) + pad, 0, f'{fmt(ours[0], kind)} ms GPU + {fmt(ours[1], kind)} ms CPU preprocessing',
                    va='center', fontsize=8.5, color=t['ink'])
            call = f'{ratio:.0f}× faster on the GPU; {teach / sum(ours):.0f}× faster end to end'
        ax.set_title(title, loc='left', fontsize=12.5, weight='bold', color=t['ink'], pad=20)
        ax.text(0, 1.08, call, transform=ax.transAxes, fontsize=10.5, color=t['ours'], weight='bold', va='bottom')

    fig.text(0.04, 0.015, 'Ours is also more accurate on DDAD (AbsRel 0.143 vs. 0.158). All of our checkpoints use the Depth Anything V2 Small architecture.',
             fontsize=8, color=t['ink2'])
    fig.savefig(path, facecolor=t['bg'])
    plt.close(fig)
    print('wrote', path)


out = os.path.join(ROOT, 'docs', 'figures')
draw('light', os.path.join(out, 'compute_comparison.png'))
draw('dark', os.path.join(out, 'compute_comparison_dark.png'))

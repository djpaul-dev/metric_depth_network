"""Slide figure for the PIE pedestrian depth dataset (DJPAUL25/pie-pedestrian-depth).

Left: one PIE frame (undistorted view) with every annotated pedestrian box and its predicted depth.
Right: bird's-eye view of two of those pedestrians' tracks (lateral_m, forward_m) while the car is stopped,
as they cross in front of it. Bottom: what each row holds (inputs, outputs) and the splits.
Reads the exported Parquet files, so run after tools/export_pie_ped_depth.py.

Writes docs/figures/pie_ped_depth_dataset.png (light) and pie_ped_depth_dataset_dark.png (dark), 1920x1080.
--anim: instead write an animation of frames T0..T1 (the video plays on the left, A and B's tracks are traced
on the right) to docs/videos/pie_ped_depth_dataset{,_dark}.gif (1280x720) and .mp4 (1920x1080).
Options: --step 1 for 30 fps, --end-s 5 to stop after 5 s, --themes light to skip the dark version.
Run from repo root:  .venv/bin/python tools/make_dataset_figure.py [--anim] [--data /data/crosswatch/hf_pie_ped_depth/data]
"""
import argparse, glob, json, os, sys
import cv2, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from prepare_pie import build_maps  # noqa: E402

SET, VID, FRAME = 'set02', 'video_0002', 2890            # held-out video (project test split)
TRACKS = [('2_2_180', 'A'), ('2_2_182', 'B')]            # pedestrians shown in the bird's-eye view
T0, T1 = 2875, 3075                                       # tracks: the car is stopped (OBD speed 0) for this whole range
CROP_TOP, CROP_Y = 14, 478                                # cut the invalid top edge and the car hood

THEMES = {
    'light': dict(bg='#ffffff', ink='#191919', ink2='#666666', grid='#e6e6e6', other='#ffffff', pill='#f3f3f3',
                  ser=['#257de0', '#f47230']),
    'dark': dict(bg='#191919', ink='#efefef', ink2='#9c9c9c', grid='#333333', other='#ffffff', pill='#2a2a2a',
                 ser=['#338ced', '#e76624']),
}


def load_frames(first, last, step=1):
    """Yield (frame index, undistorted RGB crop) for frames first..last."""
    intr = json.load(open(os.path.join(ROOT, 'data', 'pie_prep', 'intrinsics.json')))
    W, H, F = intr['width'], intr['height'], intr['fx']
    m1, m2, _ = build_maps(os.path.join(ROOT, 'PIE', 'camera_params', 'calibration_data.json'), 2 * W, 2 * H, 2 * F)
    cap = cv2.VideoCapture(os.path.join(ROOT, 'PIE', 'PIE_clips', SET, VID + '.mp4'))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    for fr in range(first, last + 1):
        ok, raw = cap.read(); assert ok
        if (fr - first) % step == 0:
            img = cv2.resize(cv2.remap(raw, m1, m2, cv2.INTER_LINEAR), (W, H), interpolation=cv2.INTER_AREA)
            yield fr, img[CROP_TOP:CROP_Y, :, ::-1]


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


def draw(theme, img, df, stats, path=None, frame=FRAME, anim=False, dpi=200):
    """Still figure (anim=False), or one animation frame: the left shows `frame`, the tracks are drawn up to it."""
    t = THEMES[theme]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': t['ink'], 'axes.labelcolor': t['ink2'],
                         'xtick.color': t['ink2'], 'ytick.color': t['ink2']})
    fig = plt.figure(figsize=(9.6, 5.4), dpi=dpi, facecolor=t['bg'])
    fig.text(0.04, 0.935, 'PIE pedestrian depth dataset', fontsize=19, weight='bold')
    fig.text(0.04, 0.885, f'Metric depth and 3D position for every annotated PIE pedestrian:  '
             f'{stats["rows"]:,} boxes  ·  {stats["peds"]:,} pedestrians  ·  53 videos  ·  30 fps', fontsize=10.5, color=t['ink2'])

    # --- left: frame with boxes --------------------------------------------------------------------------------
    ax = fig.add_axes([0.04, 0.335, 0.53, 0.53 * 9.6 / 5.4 * (CROP_Y - CROP_TOP) / 960])
    ax.imshow(img); ax.set_axis_off()
    color = {pid: t['ser'][k] for k, (pid, _) in enumerate(TRACKS)}
    letter = dict(TRACKS)
    rows = df[(df.frame == frame) & df.in_view].sort_values('u0')
    for r in rows.itertuples():
        c = color.get(r.ped_id, t['other'])
        lw = 1.6 if r.ped_id in color else 1.0
        ax.add_patch(Rectangle((r.u0, r.v0 - CROP_TOP), r.u1 - r.u0, r.v1 - r.v0, fill=False, edgecolor=c, linewidth=lw))
        name = f'{letter[r.ped_id]}  ' if r.ped_id in letter else ''
        hi = r.ped_id in color      # highlighted boxes: label above; others: label below, so neighbours don't collide
        below = r.v1 + 4 - CROP_TOP
        inside = not hi and below > img.shape[0] - 16          # no room under the box: put the label inside its bottom
        y = r.v0 - 4 - CROP_TOP if hi else (r.v1 - 3 - CROP_TOP if inside else below)
        ax.text(max(r.u0, 0) + 1, y, f'{name}{r.depth_median_m:.1f} m', fontsize=6.3,
                color='#ffffff', va='bottom' if (hi or inside) else 'top',
                weight='bold' if r.ped_id in color else 'normal',
                bbox=dict(boxstyle='square,pad=0.18', facecolor=c if r.ped_id in color else '#000000',
                          edgecolor='none', alpha=0.85 if r.ped_id in color else 0.55))
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    fig.text(0.04, 0.825, ('Video' if anim else 'One frame') + ': PIE boxes  →  depth per pedestrian', fontsize=11.5, weight='bold')
    fig.text(0.04, 0.29, f'{SET}/{VID}, frame {frame} (held-out video), undistorted. Each frame predicted independently.',
             fontsize=7.5, color=t['ink2'])
    if anim:
        ax.text(img.shape[1] - 8, 8, f't = {(frame - T0) / 30:.1f} s', fontsize=8, color='#ffffff', ha='right', va='top',
                weight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='#000000', edgecolor='none', alpha=0.6))

    # --- right: bird's-eye tracks ------------------------------------------------------------------------------
    bx = fig.add_axes([0.665, 0.39, 0.30, 0.37], facecolor=t['bg'])
    for k, (pid, name) in enumerate(TRACKS):
        tr = df[(df.ped_id == pid) & df.in_view & (df.frame >= T0) & (df.frame <= T1)].sort_values('frame')
        c = t['ser'][k]
        sm = tr[['lateral_m', 'forward_m']].rolling(15, center=True, min_periods=5).median()   # 0.5 s
        if anim:                                     # trace up to the current frame; the dot follows the median line
            keep = (tr.frame <= frame).values
            tr, sm = tr[keep], sm[keep]
            if not len(tr):
                continue
        bx.scatter(tr.lateral_m, tr.forward_m, s=1.2, color=c, alpha=0.18, linewidths=0)
        bx.plot(sm.lateral_m, sm.forward_m, color=c, linewidth=2, solid_capstyle='round')
        if anim:
            now = sm.dropna().iloc[[-1]]
        else:
            now = tr[tr.frame == frame][['lateral_m', 'forward_m']]
        if len(now):
            bx.scatter(now.lateral_m, now.forward_m, s=46, color=c, edgecolors=t['bg'], linewidths=2, zorder=5)
        if not anim:
            end = sm.dropna().iloc[-1]
            bx.annotate('', xy=(end.lateral_m, end.forward_m), xytext=tuple(sm.dropna().iloc[-12]),
                        arrowprops=dict(arrowstyle='-|>', color=c, lw=2, mutation_scale=11))
        lab = now.iloc[0] if len(now) else sm.dropna().iloc[0]
        bx.text(lab.lateral_m, lab.forward_m + 1.2, name, fontsize=10, weight='bold', color=t['ink'], ha='center', va='bottom')
    # the car (camera at the origin, car body behind it)
    bx.add_patch(FancyBboxPatch((-0.95, -4.6), 1.9, 4.4, boxstyle='round,pad=0,rounding_size=0.5',
                                facecolor=t['ink2'], edgecolor='none'))
    bx.text(0, -6.2, 'car', ha='center', va='top', fontsize=8.5, color=t['ink2'])
    bx.set_xlim(-10, 10); bx.set_ylim(-7, 13); bx.set_aspect('equal', adjustable='box')
    bx.set_xlabel('lateral_m  (right +)', fontsize=8); bx.set_ylabel('forward_m', fontsize=8)
    bx.tick_params(labelsize=7.5, length=0)
    bx.grid(color=t['grid'], linewidth=0.8); bx.set_axisbelow(True)
    for s in bx.spines.values():
        s.set_visible(False)
    fig.text(0.62, 0.825, "Over time: A and B from above", fontsize=11.5, weight='bold')
    fig.text(0.62, 0.79, f'Car stopped; both cross ~8 m ahead ({(T1 - T0) / 30:.1f} s)', fontsize=8.5, color=t['ink2'])
    fig.text(0.62, 0.29, 'Dots: every frame · line: 0.5 s median · big dot: ' + ('now' if anim else 'left frame'),
             fontsize=7.5, color=t['ink2'])

    # --- bottom: what a row holds + splits ---------------------------------------------------------------------
    def strip(y, head, items, accent):
        fig.text(0.04, y, head, fontsize=9.5, weight='bold', color=accent, va='center')
        x = 0.175
        for it in items:
            tx = fig.text(x, y, it, fontsize=8.2, va='center', color=t['ink'],
                          bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.6', facecolor=t['pill'], edgecolor='none'))
            fig.canvas.draw()
            bb = tx.get_window_extent().transformed(fig.transFigure.inverted())
            x = bb.x1 + 0.017
    strip(0.225, 'Inputs (PIE)', ['box', 'occlusion', 'action · look · cross', 'crossing label 1 / 0 / −1',
                                  'intention prob.', 'event frames', 'ego speed'], t['ink'])
    strip(0.16, 'Outputs (ours)', ['median depth (m)', '10th / 90th percentile', 'box in undistorted view',
                                     'x · y · z (camera)', 'lateral · forward · distance'], t['ser'][0])
    s = stats['split']
    strip(0.095, 'Splits', [f'train  set01/02/04  ·  {s["train"]:,} rows', f'validation  set05/06  ·  {s["validation"]:,}',
                            f'test  set03  ·  {s["test"]:,}'], t['ink'])
    fig.text(0.04, 0.03, 'huggingface.co/datasets/DJPAUL25/pie-pedestrian-depth', fontsize=8, color=t['ink2'])

    if path is None:                                 # animation frame: return RGB pixels
        fig.canvas.draw()
        px = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        return px
    fig.savefig(path, facecolor=t['bg'])
    plt.close(fig)
    print('wrote', path)


def animate(df, stats, step=2, hold_s=2.0, end_s=None, themes=('light', 'dark')):
    import imageio.v2 as imageio
    global T1
    if end_s is not None:                            # shorten the clip (and the tracks) to the first end_s seconds
        T1 = min(T1, T0 + int(round(end_s * 30)))
    out = os.path.join(ROOT, 'docs', 'videos'); os.makedirs(out, exist_ok=True)
    fps = 30 // step
    clip = list(load_frames(T0, T1, step))
    for theme in themes:
        name = 'pie_ped_depth_dataset' + ('' if theme == 'light' else '_dark')
        mp4 = imageio.get_writer(os.path.join(out, name + '.mp4'), fps=fps, codec='libx264', quality=8,
                                 pixelformat='yuv420p', macro_block_size=8)
        gif = []
        for k, (fr, img) in enumerate(clip):
            px = draw(theme, img, df, stats, frame=fr, anim=True, dpi=200)
            n = 1 + (int(hold_s * fps) if k == len(clip) - 1 else 0)     # hold the last frame
            for _ in range(n):
                mp4.append_data(px)
                gif.append(cv2.resize(px, (1280, 720), interpolation=cv2.INTER_AREA))
        mp4.close()
        imageio.mimsave(os.path.join(out, name + '.gif'), gif, duration=1 / fps, loop=0)
        print('wrote', os.path.join(out, name + '.{gif,mp4}'), len(gif), 'frames')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default='/data/crosswatch/hf_pie_ped_depth/data')
    ap.add_argument('--anim', action='store_true')
    ap.add_argument('--end-s', type=float, help='animation: stop at this many seconds after T0')
    ap.add_argument('--step', type=int, default=2, help='animation: source frame step (1 = 30 fps, 2 = 15 fps)')
    ap.add_argument('--themes', nargs='+', default=['light', 'dark'])
    args = ap.parse_args(); data = args.data
    files = sorted(glob.glob(os.path.join(data, '*.parquet')))
    cols = ['ped_id', 'pie_benchmark_split']
    allrows = pd.concat(pd.read_parquet(f, columns=cols) for f in files)
    stats = dict(rows=len(allrows), peds=allrows.ped_id.nunique(),
                 split=allrows.pie_benchmark_split.value_counts().to_dict())
    df = pd.read_parquet(glob.glob(os.path.join(data, f'*-{SET}_{VID}.parquet'))[0])
    if args.anim:
        animate(df, stats, step=args.step, end_s=args.end_s, themes=args.themes)
        return
    img = next(load_frames(FRAME, FRAME))[1]
    out = os.path.join(ROOT, 'docs', 'figures')
    draw('light', img, df, stats, os.path.join(out, 'pie_ped_depth_dataset.png'))
    draw('dark', img, df, stats, os.path.join(out, 'pie_ped_depth_dataset_dark.png'))


if __name__ == '__main__':
    main()

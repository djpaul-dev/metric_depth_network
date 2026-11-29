"""Minimal DDAD (dgp format) reader: no dependency on TRI's dgp library."""
import glob
import json
import os

import numpy as np

CAMERAS = ['CAMERA_01', 'CAMERA_05', 'CAMERA_06', 'CAMERA_07', 'CAMERA_08', 'CAMERA_09']


def quat_to_rot(q):
    w, x, y, z = q['qw'], q['qx'], q['qy'], q['qz']
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose_to_mat(p):
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(p['rotation'])
    t = p['translation']
    T[:3, 3] = [t['x'], t['y'], t['z']]
    return T


def load_scene(scene_dir):
    """Yield per-sample dicts: {'lidar': path, 'cams': {name: (img_path, K, T_cam_from_lidar)}}."""
    scene_json = glob.glob(os.path.join(scene_dir, 'scene_*.json'))[0]
    scene = json.load(open(scene_json))
    datums = {d['key']: d for d in scene['data']}
    calibs = {}
    for sample in scene['samples']:
        ck = sample['calibration_key']
        if ck not in calibs:
            c = json.load(open(os.path.join(scene_dir, 'calibration', ck + '.json')))
            calibs[ck] = {n: (i, e) for n, i, e in zip(c['names'], c['intrinsics'], c['extrinsics'])}
        cal = calibs[ck]
        out = {'lidar': None, 'cams': {}}
        T_veh_from_lidar = pose_to_mat(cal['LIDAR'][1])
        for k in sample['datum_keys']:
            d = datums[k]
            name = d['id']['name']
            if name == 'LIDAR':
                out['lidar'] = os.path.join(scene_dir, d['datum']['point_cloud']['filename'])
            elif name in CAMERAS:
                intr, extr = cal[name]
                K = np.array([[intr['fx'], intr['skew'], intr['cx']], [0, intr['fy'], intr['cy']], [0, 0, 1]])
                T_veh_from_cam = pose_to_mat(extr)
                T_cam_from_lidar = np.linalg.inv(T_veh_from_cam) @ T_veh_from_lidar
                out['cams'][name] = (os.path.join(scene_dir, d['datum']['image']['filename']), K, T_cam_from_lidar)
        if out['lidar'] is not None:
            yield out


def project(points_lidar, K, T_cam_from_lidar, h, w):
    """Z-buffered sparse depth map (meters, 0 = invalid)."""
    P = points_lidar[:, :3] @ T_cam_from_lidar[:3, :3].T + T_cam_from_lidar[:3, 3]
    P = P[P[:, 2] > 0.1]
    uv = P @ K.T
    u = np.round(uv[:, 0] / uv[:, 2]).astype(np.int64)
    v = np.round(uv[:, 1] / uv[:, 2]).astype(np.int64)
    m = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[m], v[m], P[m, 2]
    order = np.argsort(-z)  # far first, so near points overwrite
    depth = np.zeros((h, w), np.float32)
    depth[v[order], u[order]] = z[order]
    return depth

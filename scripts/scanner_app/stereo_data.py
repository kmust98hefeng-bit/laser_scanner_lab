"""Station captures and metric triangulation in the first calibration camera frame."""
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np

from capture_stereo_board_pose import board_observations
from hikrobot_capture import save_frame
from solve_stereo_board_stations import align_upright_views, solve
from .camera_window import require_full_window
from .cloud_writer import StreamingCloud
from .core import ROOT, run_id


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _publish(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def capture_station(rig, role, root=None):
    if role not in ('pair', 'fit', 'holdout') or not rig.devices:
        raise ValueError('连接双机后选择采集类型')
    serials = [d['serial'] for d, _ in rig.devices]
    folder = (Path(root or ROOT) / 'captures' / 'stereo_workbench' / run_id())
    folder.mkdir(parents=True, exist_ok=False)
    source = 'demo' if rig.worker.demo else 'hardware'
    report = dict(pose_id=folder.name, serials=serials, role=role, source=source, frames=[],
                  timing='sequential software triggers', trigger_separation_ms=[])
    board = role != 'pair'
    path = folder / ('pose.json' if board else 'pair.json')
    try:
        groups = []
        for repeat in range(2 if board else 1):
            pair = rig.read()
            groups.append(pair)
            report['trigger_separation_ms'].append(trigger_gap(pair))
            for gray, meta in pair:
                serial = meta['camera']['serial']
                name = f'{serial}_{repeat}.png'
                save_frame(gray.tobytes(), dict(meta, pose_id=folder.name, role=role, repeat=repeat), folder / name)
                report['frames'].append(name)
        if board:
            report['pattern'] = [11, 8]
            report['observations'] = observations = {}
            for i, serial in enumerate(serials):
                observations[serial] = board_observations([group[i][0] for group in groups], (11, 8))
            if any(v['corner_counts'] != [88, 88] or v['repeat_max_px'] > .5 for v in observations.values()):
                raise ValueError('棋盘检测不完整或重复曝光间位移超过 0.5 px')
        report['status'] = 'captured'
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        _publish(path, report)
        raise RuntimeError(f'{exc}。采集记录：{path}') from exc
    _publish(path, report)
    return path, groups[0]


def trigger_gap(pair):
    return (pair[1][1]['trigger_monotonic_ns'] - pair[0][1]['trigger_monotonic_ns']) / 1e6


def _read_raw(image, meta, digest):
    raw = image.read_bytes()
    if (digest != meta['image_sha256'] or digest != hashlib.sha256(raw).hexdigest()
            or meta['pixel_format'] != 'Mono8'):
        raise ValueError(f'原图哈希或像素格式校验失败：{image}')
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if gray is None or gray.dtype != np.uint8 or gray.shape != (meta['height'], meta['width']):
        raise ValueError(f'原图格式或尺寸不符：{image}')
    return gray, meta


def station_names(path):
    report = _json(path)
    return [s['name'] for s in report['stations'] if s['name'] in report['stereo_stations']]


def load_pair(path, station=None):
    report = _json(path)
    if station is not None:
        if station not in {s['name'] for s in report['stations']}:
            raise ValueError('站位未完成')
        link = report['stereo_stations'][station]
        if link['encoder_span_counts'] > 8:
            raise ValueError('该站超出采集协议的静止范围')
        frames = []
        for camera, group in [('camera', station), ('secondary_camera', link['secondary_group'])]:
            entry = report['groups'][group][0]
            image = Path(entry['image'])
            meta = _json(image.with_suffix('.json'))
            if meta['camera']['serial'] != report[camera]['serial']:
                raise ValueError(f'相机与站位记录不匹配：{image}')
            frames.append(_read_raw(image, meta, entry['image_sha256']))
        return frames
    serials = report['serials']
    if (report['status'] != 'captured' or len(serials) != 2 or len(set(serials)) != 2 or
            not all(re.fullmatch(r'[A-Za-z0-9_-]+', s) for s in serials)):
        raise ValueError('图对未完整保存或序列号无效')
    frames = []
    for serial in serials:
        image = path.parent / f'{serial}_0.png'
        meta = _json(image.with_suffix('.json'))
        if (meta['camera']['serial'] != serial or meta['pose_id'] != report['pose_id'] or
                meta['role'] != report['role'] or meta['repeat'] != 0 or
                meta.get('source', 'hardware') != report.get('source', 'hardware')):
            raise ValueError(f'原图身份或哈希校验失败：{image}')
        frames.append(_read_raw(image, meta, meta['image_sha256']))
    return frames


def calibrate(paths, root=None):
    folder = Path(root or ROOT) / 'results' / 'calibration' / (run_id() + '_stereo_board')
    folder.mkdir(parents=True, exist_ok=False)
    try:
        result = solve(paths, folder)
    except Exception as exc:
        _publish(folder / 'failure.json', dict(error=str(exc), inputs=[str(p) for p in paths]))
        raise
    return folder / 'stereo.json', result


def matched_pixels(images, method):
    if method == 'board':
        grids = []
        for image in images:
            ok, corners = cv2.findChessboardCornersSB(image, (11, 8), cv2.CALIB_CB_NORMALIZE_IMAGE)
            if not ok:
                raise ValueError('两幅原图都需要完整的 11 × 8 内角点')
            grids.append(corners.reshape(8, 11, 2))
        return grids[0].reshape(-1, 2), align_upright_views(*grids).reshape(-1, 2)
    if method != 'texture':
        raise ValueError('未知双目重建模式')
    detector = cv2.SIFT_create(nfeatures=4500)
    features = [detector.detectAndCompute(image, None) for image in images]
    if any(desc is None or len(desc) < 2 for _, desc in features):
        raise ValueError('表面纹理不足，无法匹配')
    (ka, da), (kb, db) = features
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def matches(a, b):
        return {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(a, b, k=2)
                if m.distance < .72 * n.distance}
    ab, ba = matches(da, db), matches(db, da)
    pairs = [(ka[i].pt, kb[j].pt) for i, j in ab.items() if ba.get(j) == i]
    if not pairs:
        raise ValueError('未检出双向一致的纹理对应点')
    return np.asarray(pairs, dtype=np.float64).transpose(1, 0, 2)


def reconstruct(pair_path, model_path, method, root=None, station=None):
    model = _json(model_path)
    frames = {m['camera']['serial']: (im, m) for im, m in load_pair(pair_path, station)}
    order = model['serials']
    if len(order) != 2 or set(order) != set(frames) or len(model['intrinsics_files']) != 2:
        raise ValueError('图对与标定相机序列号不匹配')
    images, cameras = [], []
    for serial, model_file in zip(order, model['intrinsics_files']):
        path = Path(model_file)
        if not path.is_absolute():
            path = model_path.parent / path
        if not path.is_file():
            path = model_path.parent / path.parent.name / path.name
        cam = _json(path)
        image, meta = frames[serial]
        if (cam['serial'] != serial or cam['source'] != meta.get('source', 'hardware') or
                list(image.shape[::-1]) != cam['image_size'] or cam['image_size'] != model['image_size']):
            raise ValueError('内参与原图的来源、序列号或图像尺寸不一致')
        require_full_window(meta, cam['image_size'])
        images.append(image)
        cameras.append((np.asarray(cam['camera_matrix'], float), np.asarray(cam['distortion'], float)))
    rot, t = np.asarray(model['R'], float), np.asarray(model['t_mm'], float).reshape(3, 1)
    if (not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rot), 1)
            or not np.isfinite(t).all() or np.linalg.norm(t) < 1e-6):
        raise ValueError('双目外参无效')
    uv = matched_pixels(images, method)
    rays = [cv2.undistortPoints(np.asarray(u, float).reshape(-1, 1, 2), *cam).reshape(-1, 2)
            for u, cam in zip(uv, cameras)]
    h = cv2.triangulatePoints(np.eye(3, 4), np.column_stack((rot, t)), rays[0].T, rays[1].T)
    valid_w = np.isfinite(h).all(axis=0) & (np.abs(h[3]) > 1e-12)
    xyz = (h[:3, valid_w] / h[3, valid_w]).T
    if not len(xyz):
        raise ValueError('三角化未得到有限点')
    xb = xyz @ rot.T + t.ravel()
    valid = (xyz[:, 2] > 0) & (xb[:, 2] > 0)
    direction_a, direction_b = xyz, xb @ rot
    sin_angle = np.linalg.norm(np.cross(direction_a, direction_b), axis=1) / np.maximum(
        np.linalg.norm(direction_a, axis=1) * np.linalg.norm(direction_b, axis=1), 1e-12)
    valid &= sin_angle >= np.sin(np.deg2rad(1.0))
    errors = []
    for points, cam, observed in zip((xyz, xb), cameras, uv):
        projected = cv2.projectPoints(points, np.zeros(3), np.zeros(3), *cam)[0].reshape(-1, 2)
        error = np.linalg.norm(projected - observed[valid_w], axis=1)
        valid &= error <= 1.
        errors.append(error)
    xyz = xyz[valid]
    if not len(xyz):
        raise ValueError('没有点通过正深度、交会角及双机重投影检查')
    folder = Path(root or ROOT) / 'results' / 'stereo_clouds' / run_id()
    folder.mkdir(parents=True, exist_ok=False)
    pending = folder / 'points.partial'
    with StreamingCloud(pending) as cloud:
        cloud.append(xyz)
        cloud.finalize()
    result = dict(method=method, pair=str(pair_path.resolve()), station=station, calibration=str(model_path.resolve()),
                  frame_serial=order[0], units='mm', matches=len(uv[0]), points=len(xyz),
                  max_reprojection_px=1., min_ray_angle_deg=1.,
                  rms_reprojection_px=[float(np.sqrt(np.mean(e[valid]**2))) for e in errors])
    pending.rename(folder / 'points.ply')
    _publish(folder / 'result.json', result)
    return folder / 'points.ply', result


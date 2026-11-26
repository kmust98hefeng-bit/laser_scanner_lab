"""Estimate a fixed rotary axis from checkerboard poses and measured angles."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .core import ROOT, detect_board, run_id, utc_now
from .reconstruction import _camera, _capture_source, _json_file, _load_manifest, _read_frame
from .task_control import checkpoint


def rotation_error(first, second):
    return float(np.linalg.norm(cv2.Rodrigues(first @ second.T)[0]))


ANGLE_REPEAT_TOLERANCE_DEG = 1e-6


def axis_angle_coverage(entries):
    """Summarize the entered angles on a circle, independent of image detection."""
    groups = {'train': [], 'holdout': []}
    for row in entries:
        angle = float(row['angle_deg'])
        if row['role'] not in groups or not np.isfinite(angle):
            raise ValueError('角度须为有限数值，且用途须为求解或留出')
        groups[row['role']].append(angle % 360)
    training = np.sort(groups['train'])
    gaps = np.diff(training, append=training[0] + 360) if len(training) else np.empty(0)
    distinct = int(np.count_nonzero(gaps > ANGLE_REPEAT_TOLERANCE_DEG))
    held = np.asarray(groups['holdout'])
    overlap = 0
    if len(training) and len(held):
        before = np.searchsorted(training, held, side='right')
        distances = np.minimum((held - training[(before - 1) % len(training)]) % 360,
                               (training[before % len(training)] - held) % 360)
        overlap = int(np.count_nonzero(distances <= ANGLE_REPEAT_TOLERANCE_DEG))
    return dict(training_views=len(training), distinct_training_angles=distinct, holdout_views=len(held),
                holdout_at_training_angle=overlap, training_span_deg=max(0., float(360 - max(gaps))) if len(gaps) else None)


def require_axis_angle_coverage(coverage):
    if coverage['training_views'] < 3 or coverage['holdout_views'] < 1:
        raise ValueError('至少需要三个求解姿态和一个留出姿态')
    if coverage['distinct_training_angles'] < 3:
        raise ValueError('求解集需要至少三个不同的实测台面角度')


def fit_axis(observations, board_extent, cancel_event=None):
    coverage = axis_angle_coverage(observations)
    require_axis_angle_coverage(coverage)
    training = [row for row in observations if row['role'] == 'train']
    origin = training[0]
    r0, t0, angle0 = origin['rotation'], origin['translation'], origin['angle_deg']
    flip = np.diag([-1., -1., 1.])

    def candidates(row):
        rotation, translation = row['rotation'], row['translation']
        return ((rotation, translation, False),
                (rotation @ flip, translation + rotation @ board_extent, True))

    def expected(axis, row):
        delta = np.deg2rad((row['angle_deg'] % 360) - (angle0 % 360))
        return cv2.Rodrigues(axis * delta)[0]

    def choose(axis, row):
        target = expected(axis, row) @ r0
        return min(candidates(row), key=lambda candidate: rotation_error(candidate[0], target))

    axes = []
    for row in training[1:]:
        checkpoint(cancel_event)
        delta = np.deg2rad((row['angle_deg'] - angle0) % 360)
        if abs(np.sin(delta)) < 1e-6:
            continue
        for rotation, _, _ in candidates(row):
            vector = cv2.Rodrigues(rotation @ r0.T)[0].ravel()
            length = np.linalg.norm(vector)
            if length > 1e-8:
                axes.extend((vector / length, -vector / length))
    if not axes:
        raise ValueError('求解姿态缺少可辨识的旋转，请增加不同角度图像')
    def score(candidate):
        checkpoint(cancel_event)
        return sum(rotation_error(choose(candidate, row)[0], expected(candidate, row) @ r0) ** 2
                   for row in training)

    axis = min(axes, key=score)
    rotations = [choose(axis, row)[0] @ r0.T for row in training[1:]]
    _, singular, vectors = np.linalg.svd(np.vstack([rotation - np.eye(3) for rotation in rotations]))
    if singular[1] < 1e-8:
        raise ValueError('旋转轴方向不可辨识')
    refined = vectors[-1]
    if refined @ axis < 0:
        refined = -refined
    axis = refined
    blocks, offsets = [], []
    for row in training[1:]:
        rotation = expected(axis, row)
        _, translation, _ = choose(axis, row)
        blocks.append(np.eye(3) - rotation)
        offsets.append(translation - rotation @ t0)
    design = np.vstack([*blocks, axis.reshape(1, 3)])
    target = np.concatenate([*offsets, [0.]])
    point, _, rank, values = np.linalg.lstsq(design, target, rcond=None)
    if rank != 3 or not np.isfinite(point).all():
        raise ValueError('旋转轴位置不可辨识')
    residuals = []
    for row in observations:
        rotation, translation, reversed_order = choose(axis, row)
        motion = expected(axis, row)
        residuals.append({'frame_id': row['frame_id'], 'role': row['role'], 'angle_deg': row['angle_deg'],
                          'reversed_corner_order': reversed_order,
                          'rotation_error_deg': np.rad2deg(rotation_error(rotation, motion @ r0)),
                          'translation_error_mm': float(np.linalg.norm(translation - (point + motion @ (t0 - point)))),
                          'reprojection_rms_px': row['reprojection_rms_px']})
    return {'point_camera_mm': point.tolist(), 'axis_camera': axis.tolist(), 'reference_deg': angle0,
            'position_condition_number': float(values[0] / values[-1]), 'frames': residuals, 'angle_coverage': coverage}


def observe_board(record, directory, size, serial, template, columns, rows, matrix, distortion):
    key = record['frame_id']
    gray = _read_frame(record, directory, size, serial)
    board = detect_board(gray, columns, rows)
    if not board['found']:
        raise ValueError(f'图像 {key} 未检出完整棋盘')
    corners = np.asarray(board['corners'], dtype=np.float64).reshape(-1, 2)
    ok, vector, translation = cv2.solvePnP(template, corners, matrix, distortion)
    if not ok or not np.isfinite(vector).all() or not np.isfinite(translation).all():
        raise ValueError(f'图像 {key} 位姿求解失败')
    rotation = cv2.Rodrigues(vector)[0]
    if np.min((template @ rotation.T + translation.ravel())[:, 2]) <= 0:
        raise ValueError(f'图像 {key} 位姿深度异常')
    projected = cv2.projectPoints(template, vector, translation, matrix, distortion)[0].reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((projected - corners) ** 2, axis=1))))
    if not np.isfinite(rms):
        raise ValueError(f'图像 {key} 重投影误差无效')
    return dict(rotation=rotation, translation=translation.ravel(), reprojection_rms_px=rms)


def run_axis_calibration(manifest_path, intrinsics_path, *, columns, rows, square_mm, frames,
                         measurement_note, output_root=None, expected_intrinsics_sha256=None,
                         cancel_event=None, on_progress=None, inspect_only=False):
    checkpoint(cancel_event)
    if type(columns) is not int or type(rows) is not int or not 3 <= columns <= 30 or not 3 <= rows <= 30:
        raise ValueError('请填写实际棋盘内角点行列数')
    if not np.isfinite(square_mm) or square_mm <= 0 or (not inspect_only and not measurement_note.strip()):
        raise ValueError('请填写实测方格边长和角度测量来源')
    manifest, intrinsics_path = Path(manifest_path).resolve(), Path(intrinsics_path).resolve()
    records, manifest_hash = _load_manifest(manifest)
    intrinsics, intrinsics_hash = _json_file(intrinsics_path, '相机内参')
    if expected_intrinsics_sha256 is not None and intrinsics_hash != expected_intrinsics_sha256:
        raise ValueError('内参报告与工作台交接时不同，请重新载入并传入旋转轴标定。')
    source, serial = _capture_source(records, intrinsics)
    size, matrix, distortion = _camera(intrinsics)
    if set(frames) != set(records):
        raise ValueError('角度表必须与会话图像一一对应')
    coverage = axis_angle_coverage(frames.values())
    if not inspect_only:
        require_axis_angle_coverage(coverage)
    template = np.zeros((rows * columns, 3), np.float64)
    template[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_mm
    observations, seen, checks = [], set(), []
    for index, (key, record) in enumerate(records.items()):
        checkpoint(cancel_event, on_progress, index, len(records), '求解棋盘位姿')
        entry = frames[key]
        angle = float(entry['angle_deg'])
        row = dict(frame_id=key, role=entry['role'], angle_deg=angle)
        try:
            if entry['image_sha256'] != record['image_sha256'] or record['image_sha256'] in seen:
                raise ValueError('原图身份不符或原图重复')
            seen.add(record['image_sha256'])
            pose = observe_board(record, manifest.parent, size, serial, template, columns, rows, matrix, distortion)
        except (OSError, ValueError, cv2.error) as exc:
            if not inspect_only:
                raise
            checks.append(dict(row, status='failed', error=str(exc)))
        else:
            observations.append({**row, **pose})
            if inspect_only:
                checks.append(dict(row, status='passed', reprojection_rms_px=pose['reprojection_rms_px']))
    inputs = {'manifest': {'path': str(manifest), 'sha256': manifest_hash},
              'intrinsics': {'path': str(intrinsics_path), 'sha256': intrinsics_hash}}
    if inspect_only:
        from .cloud_io import hash_file
        checkpoint(cancel_event, on_progress, message='复核预检输入')
        if any(hash_file(item['path'], cancel_event) != item['sha256'] for item in inputs.values()):
            raise ValueError('输入文件在预检期间改变，请重新检查')
        return dict(schema_version=1, kind='axis_pose_preflight', checked_utc=utc_now(), source=source,
                    camera_serial=serial, image_size=size, target=dict(columns=columns, rows=rows, square_mm=square_mm),
                    inputs=inputs, checks=checks,
                    angle_coverage=axis_angle_coverage(observations))
    checkpoint(cancel_event, on_progress, message='求解旋转轴并检查留出姿态')
    result = fit_axis(observations, np.array([(columns - 1) * square_mm, (rows - 1) * square_mm, 0]), cancel_event)
    result.update(schema_version=1, status='completed', created_utc=utc_now(), source=source,
                  camera_serial=serial, image_size=size, units='mm', coordinate_frame='OpenCV camera frame',
                  measurement_note=measurement_note, target={'columns': columns, 'rows': rows, 'square_mm': square_mm},
                  inputs=inputs,
                  observations=frames)
    root = Path(output_root) if output_root else ROOT / 'results' / 'calibration'
    destination = root / ('axis_' + run_id())
    result['result_path'] = str((destination / 'axis.json').resolve())
    for item in result['inputs'].values():
        try:
            item['relative_path'] = Path(os.path.relpath(item['path'], destination)).as_posix()
        except ValueError:
            pass
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.axis_', dir=root) as temporary:
        staging = Path(temporary)
        (staging / 'axis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        checkpoint(cancel_event)
        staging.rename(destination)
    return result

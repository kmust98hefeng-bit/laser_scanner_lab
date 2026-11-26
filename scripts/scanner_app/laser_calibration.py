"""Calibrate one laser plane from stationary Mono8 checkerboard pairs."""
from itertools import combinations
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .core import ROOT, detect_board, run_id, utc_now
from .task_control import checkpoint
from .laser_capture import check_laser_frame
from .target_views import grid_orientations
from .reconstruction import (_camera, _capture_source, _json_file, _load_manifest, _object, _read_frame,
                             _stripe_profile, extract_stripe, intersect_camera_rays)


PAIR_RMS_LIMIT_PX = .5
PAIR_MAX_LIMIT_PX = 1.


def pair_camera_readback(off, on):
    """Check known settings, retaining missing readback as an explicit state."""
    fields = ('ExposureTime', 'Gain')
    verified = {}
    for key in fields:
        values = []
        for frame in (off, on):
            settings = frame.get('settings_readback')
            if settings is not None and not isinstance(settings, dict):
                raise ValueError(f"帧 {frame['frame_id']} 的相机读回记录无效")
            value = (settings or {}).get(key)
            if value is not None and (type(value) not in (float, int) or not math.isfinite(value)
                                      or (key == 'ExposureTime' and value <= 0)):
                raise ValueError(f"帧 {frame['frame_id']} 的 {key} 读回无效")
            values.append(value)
        if None not in values:
            if values[0] != values[1]:
                field = '曝光' if key == 'ExposureTime' else '增益'
                raise ValueError(f"配对 {off['frame_id']} / {on['frame_id']} 的{field}不一致（{values[0]:g} / {values[1]:g}）")
            verified[key] = values[0]
    return verified


def _target(pairing):
    target = _object(pairing.get("target"), "target")
    columns, rows, square_mm = (target.get(name) for name in ("columns", "rows", "square_mm"))
    if any(type(value) is not int or not 3 <= value <= 30 for value in (columns, rows)):
        raise ValueError("Target needs 3–30 inner columns and rows")
    if type(square_mm) not in (float, int) or not 0 < square_mm <= 1000:
        raise ValueError("Target requires the checkerboard square size in millimetres")
    points = np.zeros((rows * columns, 3), dtype=np.float64)
    points[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * square_mm
    return columns, rows, square_mm, points


def _pairs(pairing, records, *, require_complete=True):
    pairs = pairing.get("pairs")
    if not isinstance(pairs, list):
        raise ValueError("Pairing file requires a pairs list")
    assigned_ids, assigned_hashes = set(), set()
    for pair in pairs:
        _check_pair(pair, records, pairing.get('laser_id'), assigned_ids, assigned_hashes)
    if require_complete and (sum(pair["role"] == "train" for pair in pairs) < 3
                             or not any(pair["role"] == "holdout" for pair in pairs)):
        raise ValueError("Laser calibration requires at least three training pairs and one holdout pair")
    return pairs


def _check_pair(pair, records, laser_id, assigned_ids, assigned_hashes):
    pair = _object(pair, 'Pair')
    if pair.get('role') not in ('train', 'holdout'):
        raise ValueError("Each pair requires role 'train' or 'holdout'")
    if pair.get('source') != 'independent_stationary_capture':
        raise ValueError("Each pair requires source 'independent_stationary_capture'")
    pair_records = []
    for side in ('off', 'on'):
        frame_id = pair.get(f'{side}_frame_id')
        if not isinstance(frame_id, str) or frame_id not in records:
            raise ValueError(f'Unknown laser-{side} frame: {frame_id}')
        record = records[frame_id]
        check_laser_frame(record, side, laser_id)
        digest = record['image_sha256']
        if digest != pair.get(f'{side}_image_sha256'):
            raise ValueError(f'Laser-{side} frame SHA-256 differs from the manifest: {frame_id}')
        if frame_id in assigned_ids or digest in assigned_hashes or (pair_records and digest == pair_records[0]['image_sha256']):
            raise ValueError(f'Capture frames and image content may only be used once: {frame_id}')
        pair_records.append(record)
    readback = pair_camera_readback(*pair_records)
    assigned_ids.update(record['frame_id'] for record in pair_records)
    assigned_hashes.update(record['image_sha256'] for record in pair_records)
    return readback


def _measure_pair(pair, off, on, target, matrix, distortion, profile):
    label = f"Pair {pair['off_frame_id']} / {pair['on_frame_id']}"
    columns, rows, _, object_points = target
    board = detect_board(off, columns, rows)
    if not board["found"]:
        raise ValueError(f"{label}: checkerboard corners not found in the laser-off image")
    pixels = np.asarray(board["corners"], dtype=np.float64)
    illuminated = detect_board(on, columns, rows)
    if not illuminated['found']:
        raise ValueError(f'{label}：开光图未检出完整棋盘，无法核对配对位置')
    off_grid = pixels.reshape(rows, columns, 2)
    on_grid = np.asarray(illuminated['corners'], dtype=np.float64).reshape(rows, columns, 2)
    if not np.isfinite(off_grid).all() or not np.isfinite(on_grid).all():
        raise ValueError(f'{label}：棋盘角点坐标无效')
    distances = [np.linalg.norm(candidate - off_grid, axis=2) for candidate in grid_orientations(on_grid)]
    best = min(distances, key=lambda delta: np.mean(delta ** 2))
    pair_rms, pair_max = float(np.sqrt(np.mean(best ** 2))), float(best.max())
    if pair_rms > PAIR_RMS_LIMIT_PX or pair_max > PAIR_MAX_LIMIT_PX:
        raise ValueError(f'{label}：开关光棋盘角点偏移过大（RMS {pair_rms:.3f} px，最大 {pair_max:.3f} px），请停稳后重新采集这对图像')
    ok, rotation, translation = cv2.solvePnP(object_points, pixels, matrix, distortion)
    if not ok:
        raise ValueError(f"{label}: checkerboard pose could not be solved")
    board_rotation = cv2.Rodrigues(rotation)[0]
    board_corners_camera = object_points @ board_rotation.T + translation.ravel()
    if not np.isfinite(board_corners_camera).all() or np.min(board_corners_camera[:, 2]) <= 0:
        raise ValueError(f"{label}: checkerboard pose is not in front of the camera")
    normal = board_rotation[:, 2]
    board_plane = np.r_[normal, -normal @ translation.ravel()]
    projected = cv2.projectPoints(object_points, rotation, translation, matrix, distortion)[0].reshape(-1, 2)
    board_rms = np.sqrt(np.mean(np.sum((projected - pixels) ** 2, axis=1)))

    hull = cv2.convexHull(pixels.astype(np.float32))
    mask = np.zeros(off.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(hull).astype(np.int32), 1)
    difference = cv2.subtract(on, off)
    difference[on == 255] = 255
    difference[mask == 0] = 0
    stripe, counts = extract_stripe(difference, profile)
    inside = [point for point in stripe if cv2.pointPolygonTest(hull, tuple(point), True) > 2]
    inside = np.asarray(inside, dtype=np.float64).reshape(-1, 2)
    points = intersect_camera_rays(inside, matrix, distortion, board_plane)
    if len(points) < 6:
        raise ValueError(f"{label}: only {len(points)} usable on-board laser points, at least six required")
    # Run the reconstruction detector on the complete raw ROI, then compare
    # corresponding profiles. Masking the raw image would hide competing peaks.
    raw_stripe, _ = extract_stripe(on, profile)
    profile_axis = 1 if profile['scan_axis'] == 'rows' else 0
    lateral_axis = 1 - profile_axis
    raw_by_profile = {point[profile_axis]: point[lateral_axis] for point in raw_stripe}
    offsets = np.asarray([raw_by_profile[point[profile_axis]] - point[lateral_axis]
                          for point in inside if point[profile_axis] in raw_by_profile])
    comparison = dict(difference_on_board_points=len(inside), raw_points=len(raw_stripe),
                      common_profiles=len(offsets),
                      lateral_rms_px=float(np.sqrt(np.mean(offsets ** 2))) if len(offsets) else None,
                      lateral_max_px=float(np.max(np.abs(offsets))) if len(offsets) else None)
    details = {**pair, **counts, "inside_board_points": len(inside), "point_count": len(points),
               "board_reprojection_rms_px": float(board_rms), "board_plane_camera": board_plane.tolist(),
               'pair_corner_rms_px': pair_rms, 'pair_corner_max_px': pair_max, 'raw_stripe_comparison': comparison}
    return points, board_corners_camera, board_plane, details


def _require_distinct_poses(measured_pairs, square_mm):
    # Bound the observable change across the board, so a repeated coplanar view
    # cannot qualify just by translating its printed pattern within the plane.
    minimum_delta = .01 * square_mm
    for first, second in combinations(measured_pairs, 2):
        _, corners1, plane1, details1 = first
        _, corners2, plane2, details2 = second
        delta = max(np.max(np.abs(corners1 @ plane2[:3] + plane2[3])),
                    np.max(np.abs(corners2 @ plane1[:3] + plane1[3])))
        if delta < minimum_delta:
            raise ValueError(f"Checkerboard planes are too similar for frames "
                             f"{details1['off_frame_id']} and {details2['off_frame_id']}")


def _fit_plane(groups, square_mm):
    points = np.concatenate(groups)
    base_weights = np.concatenate([np.full(len(group), 1 / (len(groups) * len(group))) for group in groups])
    weights = base_weights.copy()
    spread = None
    for iteration in range(8):
        center = np.average(points, axis=0, weights=weights)
        _, singular_values, vectors = np.linalg.svd((points - center) * np.sqrt(weights[:, None]),
                                                    full_matrices=False)
        if iteration == 0:
            spread = float(singular_values[1])
            if spread < .1 * square_mm:
                raise ValueError("Training stripe points have insufficient transverse spread to fit a plane")
        normal = vectors[-1]
        offset = -normal @ center
        residuals = points @ normal + offset
        scale = max(1e-6, 1.4826 * np.median(np.abs(residuals - np.median(residuals))))
        weights = base_weights * np.minimum(1, 1.5 * scale / np.maximum(np.abs(residuals), 1e-9))
    if abs(offset) < 1e-9:
        raise ValueError("Fitted laser plane passes through the camera center")
    plane = np.r_[normal, offset]
    return -plane if offset > 0 else plane, spread


def _error_statistics(residuals):
    return {"rms_mm": float(np.sqrt(np.mean(residuals ** 2))),
            "max_abs_mm": float(np.max(np.abs(residuals)))}


def run_laser_calibration(manifest_path, intrinsics_path, pairing_path, output_root=None, *,
                          expected_intrinsics_sha256=None, cancel_event=None, on_progress=None, inspect_only=False):
    """Fit a camera-frame laser plane on train pairs and score untouched holdout pairs."""
    checkpoint(cancel_event, on_progress, message='核对输入文件')
    manifest_path, intrinsics_path, pairing_path = (
        Path(path).resolve() for path in (manifest_path, intrinsics_path, pairing_path)
    )
    records, manifest_hash = _load_manifest(manifest_path)
    intrinsics, intrinsics_hash = _json_file(intrinsics_path, "camera intrinsics")
    if expected_intrinsics_sha256 is not None and intrinsics_hash != expected_intrinsics_sha256:
        raise ValueError('内参报告与工作台交接时不同，请重新载入并传入光平面标定。')
    pairing, pairing_hash = _json_file(pairing_path, "laser calibration pairing")
    if type(pairing.get("schema_version")) is not int or pairing["schema_version"] != 1:
        raise ValueError("Laser calibration pairing requires schema_version 1")
    laser_id = pairing.get("laser_id")
    if not isinstance(laser_id, str) or not laser_id.strip():
        raise ValueError("Laser calibration requires an identified laser_id")
    source, serial = _capture_source(records, intrinsics)
    size, matrix, distortion = _camera(intrinsics)
    profile = _stripe_profile(pairing, size)
    target = _target(pairing)
    pairs = pairing.get('pairs') if inspect_only else _pairs(pairing, records)
    if not isinstance(pairs, list):
        raise ValueError('配对文件需要图像配对列表')
    measured = []
    checks = []
    assigned_ids, assigned_hashes = set(), set()
    for index, pair in enumerate(pairs):
        checkpoint(cancel_event, on_progress, index, len(pairs), '检测靶标与激光条纹')
        row = dict(index=index + 1)
        if inspect_only and isinstance(pair, dict):
            row.update({key: pair.get(key) for key in ('off_frame_id', 'on_frame_id', 'role')})
        try:
            if inspect_only:
                _check_pair(pair, records, laser_id, assigned_ids, assigned_hashes)
            off_record, on_record = (records[pair[f'{side}_frame_id']] for side in ('off', 'on'))
            off = _read_frame(off_record, manifest_path.parent, size, serial)
            on = _read_frame(on_record, manifest_path.parent, size, serial)
            measurement = _measure_pair(pair, off, on, target, matrix, distortion, profile)
            measurement[-1]['matched_camera_readback'] = pair_camera_readback(off_record, on_record)
        except (OSError, ValueError, TypeError, KeyError, cv2.error) as exc:
            if not inspect_only:
                raise
            checks.append(dict(row, error=str(exc)))
            continue
        measured.append(measurement)
        if inspect_only:
            details = measurement[-1]
            checks.append(dict(row, **{key: details[key] for key in ('point_count', 'pair_corner_rms_px',
                                                                   'pair_corner_max_px', 'matched_camera_readback',
                                                                   'raw_stripe_comparison')}))
    if inspect_only:
        checkpoint(cancel_event)
        issues = []
        train = sum(row.get('role') == 'train' and 'error' not in row for row in checks)
        held = sum(row.get('role') == 'holdout' and 'error' not in row for row in checks)
        if train < 3 or held < 1:
            issues.append(f'通过配对中有 {train} 对求解、{held} 对留出，至少需要 3 对求解和 1 对留出。')
        try:
            _require_distinct_poses(measured, target[2])
        except ValueError as exc:
            issues.append(str(exc))
        return dict(pairs=checks, issues=issues, train=train, holdout=held, laser_id=laser_id,
                    inputs={str(path): digest for path, digest in ((manifest_path, manifest_hash),
                            (intrinsics_path, intrinsics_hash), (pairing_path, pairing_hash))})
    checkpoint(cancel_event, on_progress, len(pairs), len(pairs), '拟合光平面')
    square_mm = target[2]
    _require_distinct_poses(measured, square_mm)
    plane, spread = _fit_plane([points for points, _, _, details in measured if details["role"] == "train"], square_mm)

    split_residuals = {"train": [], "holdout": []}
    for points, _, _, details in measured:
        residuals = points @ plane[:3] + plane[3]
        details.update(_error_statistics(residuals))
        split_residuals[details["role"]].append(residuals)
    split_statistics = {}
    for role, groups in split_residuals.items():
        combined = np.concatenate(groups)
        split_statistics[role] = {"pair_count": len(groups), "point_count": len(combined),
                                  **_error_statistics(combined)}

    identifier = "laser_" + run_id()
    output_root = Path(output_root).resolve() if output_root else ROOT / "results" / "calibration"
    destination = output_root / identifier
    report = {"schema_version": 1, "run_id": identifier, "created_utc": utc_now(), "status": "completed",
              "source": source, "camera_serial": serial, "image_size": size, "units": "mm",
              "coordinate_frame": "OpenCV camera frame",
              "laser_plane": {"laser_id": laser_id, "coefficients": plane.tolist()},
              "stripe": profile, "target": {"type": "checkerboard", "columns": target[0],
                                             "rows": target[1], "square_mm": square_mm},
              "training_transverse_rms_mm": spread, **split_statistics,
              'pair_corner_limits_px': {'rms': PAIR_RMS_LIMIT_PX, 'maximum': PAIR_MAX_LIMIT_PX},
              "pairs": [details for _, _, _, details in measured],
              "evaluation": "Point-to-plane residuals from complete held-out board pairs",
              "inputs": {name: {"path": str(path), "sha256": digest} for name, path, digest in (
                  ("manifest", manifest_path, manifest_hash), ("intrinsics", intrinsics_path, intrinsics_hash),
                  ("pairing", pairing_path, pairing_hash))},
              "result_path": str(destination / "laser_plane.json")}
    for item in report['inputs'].values():
        try:
            item['relative_path'] = Path(os.path.relpath(item['path'], destination)).as_posix()
        except ValueError:  # Separate Windows volumes retain their original path.
            pass
    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".laser_", dir=output_root) as temp:
        staging = Path(temp)
        (staging / "laser_plane.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                                 encoding="utf-8")
        checkpoint(cancel_event, on_progress, message='保存标定结果')
        staging.rename(destination)
    return report

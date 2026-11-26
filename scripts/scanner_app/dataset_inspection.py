"""Read-only pre-solve inspection of recorded calibration images."""
import copy
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

from .calibration_dataset import dataset_compatibility
from .camera_window import require_full_window
from .core import detect_board, detect_circle_grid, image_statistics, utc_now
from .dataset_history import snapshot
from .image_import import import_failure_reason, verify_import_identity
from .task_control import checkpoint
from .target_views import MAX_CORNER_DELTA_PX, MIN_FIT_VIEWS, TargetViewIndex, planar_constraint_summary


def capture_settings(metadata):
    """Display only historical device readback from the verified sidecar."""
    settings = (metadata or {}).get('settings_readback') or {}
    result = dict(source='verified_capture_metadata' if metadata is not None else 'unbound',
                  exposure_us=None, gain_db=None, invalid_fields=[])
    for key, node in (('exposure_us', 'ExposureTime'), ('gain_db', 'Gain')):
        value = settings.get(node)
        if value is None:
            continue
        if (type(value) not in (int, float) or not math.isfinite(value)
                or (key == 'exposure_us' and value <= 0)):
            result['invalid_fields'].append(key)
        else:
            result[key] = value
    return result


def inspection_key(records, holdout_hashes, columns, rows, target_type):
    return [snapshot(records, holdout_hashes)[0], columns, rows, target_type]


def inspect_dataset(records, columns, rows, *, target_type='checkerboard', holdout_hashes=(),
                    cancel_event=None, on_progress=None):
    if any(type(value) is not int or not 3 <= value <= 30 for value in (columns, rows)):
        raise ValueError('请填写靶标特征行列数（3 至 30）')
    detectors = dict(checkerboard=detect_board, symmetric_circle_grid=detect_circle_grid)
    if target_type not in detectors:
        raise ValueError('不支持的标定靶标类型')
    records = copy.deepcopy(list(records))
    holdout = set(holdout_hashes)
    if not records:
        raise ValueError('请先加入标定原图')
    if not holdout <= {r['image_sha256'] for r in records}:
        raise ValueError('留出分组包含不在数据集的图像')
    result = dict(schema=1, kind='calibration_dataset_inspection', checked_utc=utc_now(),
                  selection_key=inspection_key(records, holdout, columns, rows, target_type),
                  target=dict(type=target_type, columns=columns, rows=rows),
                  compatibility=dataset_compatibility(records), items=[], groups={},
                  note='仅反映检查时的原图及特征检测；不求解、不改分组、不剔除图像。位置分布不能证明姿态多样性或标定精度。')
    feature_points = {}
    for index, record in enumerate(records):
        checkpoint(cancel_event, on_progress, index, len(records), f'检查原图 {index + 1}/{len(records)}')
        item = dict(index=index, record=record, role='holdout' if record['image_sha256'] in holdout else 'fit',
                    status='error', reason='', found=False)
        try:
            metadata = verify_import_identity(record)
            path = Path(record['image_path'])
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != record['image_sha256']:
                raise ValueError('原图 SHA256 与数据集记录不一致')
            checkpoint(cancel_event)
            gray = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError('无法解码原图')
            size = list(gray.shape[::-1])
            if any(record.get(key) is not None and record[key] != value
                   for key, value in zip(('width', 'height'), size)):
                raise ValueError('原图尺寸与数据集记录不一致')
            require_full_window(record, size)
            item['capture_settings'] = capture_settings(metadata)
            item['image_size'] = size
            metrics = image_statistics(gray)
            item['statistics'] = {key: metrics[key] for key in ('mean', 'std', 'saturated_pct', 'dark_pct', 'sharpness')}
            detected = detectors[target_type](gray, columns, rows)
            checkpoint(cancel_event)
            points = np.asarray(detected['corners'], dtype=float).reshape(-1, 2)
            if detected['found']:
                if (len(points) != columns * rows or not np.isfinite(points).all()
                        or (points < 0).any() or (points[:, 0] >= size[0]).any()
                        or (points[:, 1] >= size[1]).any()):
                    raise ValueError('检测器返回的靶标特征坐标无效')
                center = points.mean(axis=0) / np.asarray(size)
                region = [min(2, int(center[0] * 3)), min(2, int(center[1] * 3))]
                coverage = float(cv2.contourArea(cv2.convexHull(points.astype(np.float32))) * 100 / gray.size)
                item.update(status='detected', found=True, feature_count=len(points), coverage_pct=coverage,
                            center_normalized=center.tolist(), center_region=region,
                            reason='已检出完整靶标；仍需检查不同距离、倾角与成像质量')
                feature_points[index] = points.astype(np.float32)
            else:
                item.update(status='not_detected', reason='未检出完整靶标；核对类型、行列数、遮挡、对焦及曝光')
        except (OSError, ValueError, cv2.error) as exc:
            item['reason'] = import_failure_reason(exc)
        result['items'].append(item)
    views = TargetViewIndex(columns, rows)
    fit_views = []
    result['view_comparison'] = dict(maximum_corner_delta_px=MAX_CORNER_DELTA_PX, minimum_fit_views=MIN_FIT_VIEWS)
    for role in ('fit', 'holdout'):
        group = [row for row in result['items'] if row['role'] == role]
        found = {row['record']['image_sha256']: row for row in group if row['found']}
        regions = [[0] * 3 for _ in range(3)]
        feature_regions = np.zeros((3, 3), dtype=int)
        footprint_sizes = []
        repeated = 0
        for row in found.values():
            checkpoint(cancel_event)
            match = views.match_or_add(feature_points[row['index']], tuple(row['image_size']), row)
            if match is not None:
                repeated += 1
                row['near_duplicate_of'] = match['index'] + 1
                row['reason'] = f"与第 {match['index'] + 1} 张靶标投影近重复，归入同一视图"
            else:
                cells = np.minimum(2, (feature_points[row['index']] * 3 / row['image_size']).astype(int))
                touched = np.unique(cells, axis=0)
                feature_regions[touched[:, 1], touched[:, 0]] += 1
                footprint_sizes.append(row['coverage_pct'])
                if role == 'fit':
                    fit_views.append((feature_points[row['index']], row['image_size']))
            x, y = row['center_region']
            regions[y][x] += 1
        result['groups'][role] = dict(total=len(group), unique_images=len({row['record']['image_sha256'] for row in group}),
                                      detected_unique=len(found), center_regions=regions,
                                      feature_regions=feature_regions.tolist(),
                                      footprint_range_pct=[min(footprint_sizes), max(footprint_sizes)] if footprint_sizes else None,
                                      usable_views=len(found) - repeated, near_duplicate_views=repeated,
                                      not_detected=sum(row['status'] == 'not_detected' for row in group),
                                      errors=sum(row['status'] == 'error' for row in group))
    checkpoint(cancel_event, on_progress, len(records), len(records), '检查求解组的平面几何约束')
    result['planar_constraints'] = planar_constraint_summary(fit_views, columns, rows, cancel_event)
    checkpoint(cancel_event, on_progress, len(records), len(records), '数据集检查完成；未求解内参')
    return result

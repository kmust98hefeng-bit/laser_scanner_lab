"""Map measured output-table angles into a fixed reference pose."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .core import ROOT, run_id, utc_now
from .reconstruction import _array, _load_manifest


ANGLE_INPUT_LABELS = dict(scan_record='扫描记录', manual='手动填写', csv='角度表导入', unspecified='旧几何未记录')


def rotary_transforms(point_mm, direction, angles_deg, reference_deg):
    point = _array(point_mm, '旋转轴上的点', (3,))
    axis = _array(direction, '旋转轴正方向', (3,))
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length <= 0:
        raise ValueError('旋转轴方向必须为非零有限向量')
    axis = axis / length
    angles = _array(angles_deg, '实测台面角度')
    if angles.ndim != 1 or not len(angles):
        raise ValueError('请填写每帧的实测台面角度')
    reference = float(reference_deg)
    if not np.isfinite(reference):
        raise ValueError('参考角度必须为有限数值')
    transforms = []
    for angle in angles:
        # Reduce before subtraction to avoid overflow for finite input angles.
        delta = np.remainder(angle, 360) - np.remainder(reference, 360)
        rotation = cv2.Rodrigues(-np.deg2rad(delta) * axis)[0]
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = point - rotation @ point
        if not np.isfinite(transform).all():
            raise ValueError('旋转轴坐标超出可计算范围')
        transforms.append(transform.tolist())
    return transforms, axis.tolist()


def save_rotary_geometry(manifest_path, *, point_mm, direction, angles_deg, reference_deg,
                         measurement_note, expected_manifest_sha256=None, axis_binding=None, output_root=None,
                         angle_inputs=None):
    manifest = Path(manifest_path).resolve()
    records, digest = _load_manifest(manifest)
    if expected_manifest_sha256 is not None and digest != expected_manifest_sha256:
        raise ValueError('采集清单已变化，请重新打开几何设置')
    if set(angles_deg) != set(records):
        raise ValueError('实测角度必须与当前会话的每帧一一对应')
    if angle_inputs is None:
        angle_inputs = dict.fromkeys(records, 'manual')
    if set(angle_inputs) != set(records) or any(value not in ('scan_record', 'manual', 'csv') for value in angle_inputs.values()):
        raise ValueError('逐帧角度来源无效或不完整')
    sources = {record.get('source') for record in records.values()}
    if len(sources) != 1 or not sources <= {'hardware', 'demo'}:
        raise ValueError('请选择来源一致的硬件或演示采集会话')
    if not isinstance(measurement_note, str) or not measurement_note.strip():
        raise ValueError('请填写轴标定与台面角度的测量来源')
    note = measurement_note.strip()
    source = next(iter(sources))
    angles = [float(angles_deg[key]) for key in records]
    matrices, unit_axis = rotary_transforms(point_mm, direction, angles, reference_deg)
    geometry = {'schema_version': 1, 'created_utc': utc_now(),
                'rotary_measurement': {'point_camera_mm': list(point_mm), 'axis_camera': unit_axis,
                                      'reference_deg': float(reference_deg), 'measurement_note': note,
                                      'angle_convention': 'right-hand rotation about axis_camera',
                                      'manifest_path': str(manifest), 'manifest_sha256': digest},
                'poses': []}
    if axis_binding is not None:
        geometry['rotary_measurement']['axis_calibration'] = dict(axis_binding)
    for (key, record), angle, matrix in zip(records.items(), angles, matrices):
        if angle_inputs[key] == 'scan_record' and (record.get('association') != 'verified_station_capture'
                or record.get('stage_measured_output_deg') != angle):
            raise ValueError(f'帧 {key} 的使用角度与扫描记录不符')
        geometry['poses'].append({'frame_id': key, 'image_sha256': record['image_sha256'],
                                  'source': 'synthetic' if source == 'demo' else 'independent_measurement',
                                  'measured_output_deg': angle, 'angle_input': angle_inputs[key],
                                  'reference_from_camera': matrix})
    root = Path(output_root) if output_root else ROOT / 'results' / 'reconstruction_geometry'
    root.mkdir(parents=True, exist_ok=True)
    destination = root / run_id()
    with TemporaryDirectory(prefix='.geometry_', dir=root) as temporary:
        staging = Path(temporary)
        (staging / 'geometry.json').write_text(json.dumps(geometry, ensure_ascii=False, indent=2, allow_nan=False),
                                               encoding='utf-8')
        staging.rename(destination)
    return str((destination / 'geometry.json').resolve())

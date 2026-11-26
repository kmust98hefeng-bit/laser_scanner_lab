"""Validate and summarize frozen laser-plane and rotary-axis reports without recomputing them."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from .reconstruction import _array, _laser_plane, _stripe_profile


def number(value, label, *, nonnegative=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(label + '不是有效数值')
    return value


def digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def load_calibration_report(path, kind):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        payload = stream.read(20 * 1024 * 1024 + 1)
    if len(payload) > 20 * 1024 * 1024:
        raise ValueError('标定报告超过 20 MB')
    try:
        report = json.loads(payload)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError('标定报告无法解析') from exc
    try:
        if (not isinstance(report, dict) or type(report.get('schema_version')) is not int
                or report['schema_version'] != 1 or report.get('status') != 'completed'
                or report.get('units') != 'mm' or report.get('coordinate_frame') != 'OpenCV camera frame'
                or report.get('source') not in ('demo', 'hardware')):
            raise ValueError('报告版本、完成状态、来源或坐标系无效')
        size = report['image_size']
        if not isinstance(size, list) or len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
            raise ValueError('报告图像尺寸无效')
        if report['source'] == 'hardware' and (not isinstance(report.get('camera_serial'), str) or not report['camera_serial']):
            raise ValueError('硬件报告缺少相机序列号')
        for name in (('manifest', 'intrinsics', 'pairing') if kind == 'laser' else ('manifest', 'intrinsics')):
            item = report['inputs'][name]
            if not isinstance(item.get('path'), str) or not item['path'] or not digest(item.get('sha256')):
                raise ValueError('输入文件引用或哈希无效：' + name)
        for item in report['inputs'].values():
            if not isinstance(item, dict) or not isinstance(item.get('path'), str) or not digest(item.get('sha256')):
                raise ValueError('报告输入引用格式无效')
        rows = report['pairs' if kind == 'laser' else 'frames']
        if not isinstance(rows, list) or not 4 <= len(rows) <= 10000:
            raise ValueError('逐组记录数量无效')
        roles = [row['role'] for row in rows]
        if any(role not in ('train', 'holdout') for role in roles) or roles.count('train') < 3 or roles.count('holdout') < 1:
            raise ValueError('求解与留出分组无效')
        seen = set()
        if kind == 'laser':
            _laser_plane(report); _stripe_profile(report, size)
            number(report['training_transverse_rms_mm'], '横向分布', nonnegative=True)
            limits = report.get('pair_corner_limits_px')
            if limits is not None:
                for key in ('rms', 'maximum'):
                    number(limits[key], '配对偏差上限', nonnegative=True)
            for row in rows:
                for side in ('off', 'on'):
                    key = row[f'{side}_frame_id']
                    if not isinstance(key, str) or not key or key in seen or not digest(row[f'{side}_image_sha256']):
                        raise ValueError('配对帧身份无效或重复')
                    seen.add(key)
                if type(row['point_count']) is not int or row['point_count'] < 6:
                    raise ValueError('配对点数无效')
                for key in ('rms_mm', 'max_abs_mm', 'board_reprojection_rms_px'):
                    number(row[key], key, nonnegative=True)
                if limits is not None:
                    if (number(row['pair_corner_rms_px'], '配对 RMS', nonnegative=True) > limits['rms']
                            or number(row['pair_corner_max_px'], '配对最大偏差', nonnegative=True) > limits['maximum']):
                        raise ValueError('报告中的配对偏差超过记录上限')
                    settings = row['matched_camera_readback']
                    if not isinstance(settings, dict) or set(settings) - {'ExposureTime', 'Gain'}:
                        raise ValueError('报告中的配对读回记录无效')
                    for value in settings.values():
                        number(value, '配对读回参数')
                if 'raw_stripe_comparison' in row:
                    comparison = row['raw_stripe_comparison']
                    if not isinstance(comparison, dict) or any(
                            type(comparison.get(key)) is not int or comparison[key] < 0
                            for key in ('difference_on_board_points', 'raw_points', 'common_profiles')):
                        raise ValueError('报告中的单帧条纹计数无效')
                    common = comparison['common_profiles']
                    if common > min(comparison['raw_points'], comparison['difference_on_board_points']):
                        raise ValueError('报告中的共有剖面计数无效')
                    for key in ('lateral_rms_px', 'lateral_max_px'):
                        if common:
                            number(comparison[key], '条纹中心偏差', nonnegative=True)
                        elif comparison.get(key) is not None:
                            raise ValueError('条纹中心偏差缺少对应剖面')
            for role in ('train', 'holdout'):
                group = [row for row in rows if row['role'] == role]
                summary = report[role]
                if (type(summary['pair_count']) is not int or summary['pair_count'] != len(group)
                        or type(summary['point_count']) is not int
                        or summary['point_count'] != sum(row['point_count'] for row in group)):
                    raise ValueError('汇总数量与逐对记录不一致')
                number(summary['rms_mm'], role + ' RMS', nonnegative=True)
                number(summary['max_abs_mm'], role + ' 最大误差', nonnegative=True)
        elif kind == 'axis':
            _array(report['point_camera_mm'], '轴上点', (3,))
            axis = _array(report['axis_camera'], '轴方向', (3,))
            length = np.linalg.norm(axis)
            if not np.isfinite(length) or length < 1e-12:
                raise ValueError('旋转轴方向为零')
            number(report['reference_deg'], '参考角度')
            if number(report['position_condition_number'], '条件数', nonnegative=True) < 1:
                raise ValueError('位置求解条件数无效')
            if 'angle_coverage' in report:
                from .axis_calibration import axis_angle_coverage
                if report['angle_coverage'] != axis_angle_coverage(rows):
                    raise ValueError('旋转轴报告的角度覆盖与逐帧记录不一致')
            for row in rows:
                key = row['frame_id']
                if not isinstance(key, str) or not key or key in seen:
                    raise ValueError('轴标定帧标识无效或重复')
                seen.add(key)
                number(row['angle_deg'], '台面角度')
                for key in ('rotation_error_deg', 'translation_error_mm', 'reprojection_rms_px'):
                    number(row[key], key, nonnegative=True)
        else:
            raise ValueError('未知的标定报告类型')
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('标定报告缺少必要记录或结构无效：' + str(exc)) from exc
    report['result_path'] = str(path)
    report['viewer_report_sha256'] = hashlib.sha256(payload).hexdigest()
    return dict(kind=kind, report=report, sha256=report['viewer_report_sha256'], rows=rows)


def _report_content(report):
    return {key: value for key, value in report.items() if key != 'result_path' and not key.startswith('viewer_')}


def bind_saved_report(result, kind):
    """Do not display solver output under a hash belonging to different disk bytes."""
    review = load_calibration_report(result['result_path'], kind)
    if _report_content(review['report']) != _report_content(result):
        raise ValueError('报告写出后内容发生变化，未替换当前显示结果')
    return review['report']


def verify_displayed_report(result, kind):
    review = load_calibration_report(result['result_path'], kind)
    expected = result.get('viewer_report_sha256')
    if ((expected is not None and expected != review['sha256'])
            or _report_content(review['report']) != _report_content(result)):
        raise ValueError('报告文件与当前显示结果不同，请重新载入并核对')
    return review


def resolve_report_intrinsics(result, override=None):
    """Resolve only the exact intrinsics bytes the calibration records as its input."""
    reference = result['inputs']['intrinsics']
    parent = Path(result['result_path']).resolve().parent
    candidates = []
    if override:
        candidates.append(Path(override).resolve())
    else:
        relative = reference.get('relative_path')
        if isinstance(relative, str) and relative and not Path(relative).anchor:
            candidates.append((parent / relative).resolve())
        candidates.append((parent / reference['path']).resolve())
    for path in dict.fromkeys(candidates):
        try:
            with path.open('rb') as stream:
                payload = stream.read(20 * 1024 * 1024 + 1)
        except OSError:
            continue
        if len(payload) <= 20 * 1024 * 1024 and hashlib.sha256(payload).hexdigest() == reference['sha256']:
            return str(path)
    raise ValueError('找不到与报告哈希匹配的相机内参，请重新定位原内参文件')

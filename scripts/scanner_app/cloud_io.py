"""Bounded, cancellable reading of Luma's ASCII XYZ point-cloud results."""
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from .task_control import checkpoint


COORDINATE_TOKEN = re.compile(rb'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')


def hash_file(path, cancel_event=None):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            checkpoint(cancel_event)
            block = stream.read(1024 * 1024)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def read_cloud(path, count, limit=20000, *, expected_sha256=None, cancel_event=None, on_progress=None, on_vertex=None):
    if type(count) is not int or not 0 <= count <= 100_000_000 or type(limit) is not int or limit < 1:
        raise ValueError('点云顶点数量或预览上限无效')
    stride = max(1, (count + limit - 1) // limit)
    points, indices = [], []
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        def line():
            raw = stream.readline(1025)
            if len(raw) > 1024:
                raise ValueError('点云行长度异常')
            digest.update(raw)
            return raw.strip()
        if line() != b'ply' or line() != b'format ascii 1.0':
            raise ValueError('仅支持 Luma 导出的 ASCII XYZ PLY 点云')
        properties, declared = [], None
        for _ in range(64):
            row = line()
            if row == b'end_header':
                break
            if row.startswith(b'comment '):
                continue
            if row.startswith(b'element vertex ') and declared is None:
                declared = int(row.split()[-1])
            elif row.startswith(b'property '):
                fields = row.split()
                if len(fields) != 3 or fields[1] not in (b'float', b'double'):
                    raise ValueError('点云属性格式不支持')
                properties.append(fields[2])
            else:
                raise ValueError('点云头部格式不支持或不完整')
        else:
            raise ValueError('点云头部过长')
        if declared != count or properties != [b'x', b'y', b'z']:
            raise ValueError('点云顶点数量或 XYZ 属性与报告不符')
        for index in range(count):
            if index % 10000 == 0:
                checkpoint(cancel_event, on_progress, index, count, '读取点云并核对完整性')
            fields = line().split()
            if len(fields) != 3:
                raise ValueError(f'点云第 {index + 1} 个顶点不完整')
            point = np.array([float(value) for value in fields])
            if not np.isfinite(point).all() or np.max(np.abs(point)) > 1e150:
                raise ValueError(f'点云第 {index + 1} 个顶点坐标无效')
            if on_vertex is not None:
                if any(COORDINATE_TOKEN.fullmatch(value) is None for value in fields):
                    raise ValueError(f'点云第 {index + 1} 个顶点包含无法导出的数字格式')
                on_vertex(fields)
            lower = np.minimum(lower, point)
            upper = np.maximum(upper, point)
            if index % stride == 0:
                points.append(point)
                indices.append(index)
        if stream.read(1):
            raise ValueError('点云实际顶点数量大于报告或含额外数据')
    actual_hash = digest.hexdigest()
    if expected_sha256 is not None and actual_hash != expected_sha256:
        raise ValueError('点云 SHA256 与重建报告不符，文件可能被修改')
    checkpoint(cancel_event, on_progress, count, count, '点云读取完成')
    return dict(points=np.asarray(points, dtype=float).reshape(-1, 3), indices=np.asarray(indices, dtype=int),
                bounds_mm=[lower.tolist(), upper.tolist()] if count else None, sha256=actual_hash)


def read_result_report(path, *, expected_result=None, cancel_event=None, on_progress=None):
    """Bind the parsed report and its hash to one bounded read of the same bytes."""
    path = Path(path).resolve()
    checkpoint(cancel_event, on_progress, message='读取重建报告')
    with path.open('rb') as stream:
        content = stream.read(20 * 1024 * 1024 + 1)
    if len(content) > 20 * 1024 * 1024:
        raise ValueError('重建报告超过 20 MB')
    try:
        report = json.loads(content)
        if (type(report['schema_version']) is not int or report['schema_version'] != 1
                or report['units'] != 'mm' or report['source'] not in ('demo', 'hardware')
                or report['coordinate_frame'] != 'pose-defined fixed reference frame'
                or report['status'] not in ('completed', 'partial', 'no_valid_points')):
            raise ValueError('请选择 Luma 生成的毫米单位重建报告')
        for key in ('vertex_count', 'accepted_frames', 'rejected_frames'):
            if type(report[key]) is not int or report[key] < 0:
                raise ValueError('重建报告中的计数无效')
        if 'scan_coverage' in report:
            from .scan_coverage import validate_report_coverage
            validate_report_coverage(report['scan_coverage'], report)
        if 'laser_channels' in report:
            from .reconstruction_review import review_frames
            review_frames(report)
        if 'vertex_order' in report:
            from .reconstruction_review import frame_vertex_boundaries
            frame_vertex_boundaries(report)
        from .rotary_geometry import ANGLE_INPUT_LABELS
        frames = report.get('frames')
        for frame in frames if isinstance(frames, list) else ():
            if isinstance(frame, dict) and ('reconstruction_angle_deg' in frame or 'reconstruction_angle_input' in frame):
                angle, origin = frame.get('reconstruction_angle_deg'), frame.get('reconstruction_angle_input')
                if (type(angle) not in (int, float) or not math.isfinite(angle)
                        or not isinstance(origin, str) or origin not in ANGLE_INPUT_LABELS):
                    raise ValueError('重建报告的逐帧角度或来源无效')
    except (KeyError, TypeError, UnicodeError, RecursionError) as exc:
        raise ValueError('重建报告格式不完整') from exc
    if expected_result is not None:
        def content_only(value):
            return {key: item for key, item in value.items()
                    if key != 'result_path' and not key.startswith('viewer_')}
        if content_only(report) != content_only(expected_result):
            raise ValueError('重建报告写出后内容发生变化，未替换当前显示结果')
    # Viewer metadata belongs to this read, never to untrusted saved JSON.
    report = {key: value for key, value in report.items() if not key.startswith('viewer_')}
    report['result_path'] = str(path)
    report['viewer_report_sha256'] = hashlib.sha256(content).hexdigest()
    checkpoint(cancel_event)
    return report


def read_result_cloud(report, *, cancel_event=None, on_progress=None, on_vertex=None):
    """Resolve and verify a cloud against an already bound report snapshot."""
    report = dict(report)
    path = Path(report['result_path'])
    if not report['vertex_count']:
        report['ply_path'] = None
        return report, None
    relative = report.get('ply_relative_path')
    if relative is not None:
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise ValueError('点云相对路径无效')
        cloud = (path.parent / relative).resolve()
        if not cloud.is_relative_to(path.parent):
            raise ValueError('点云相对路径超出结果目录')
    else:
        # Older reports used absolute paths; prefer the immutable sibling when moved.
        cloud = path.parent / 'cloud.ply'
        if not cloud.is_file():
            raw = report.get('ply_path')
            if not isinstance(raw, str) or not raw:
                raise ValueError('重建报告缺少点云路径')
            cloud = (path.parent / raw).resolve()
    expected = report.get('ply_sha256')
    if expected is not None and (not isinstance(expected, str) or len(expected) != 64
                                 or any(c not in '0123456789abcdef' for c in expected)):
        raise ValueError('重建报告中的点云 SHA256 无效')
    preview = read_cloud(cloud, report['vertex_count'], limit=1 if on_vertex is not None else 20000,
                         expected_sha256=expected, cancel_event=cancel_event, on_progress=on_progress, on_vertex=on_vertex)
    report['ply_path'] = str(cloud)
    report['viewer_ply_sha256'] = preview['sha256']
    report['viewer_integrity'] = 'verified' if expected else 'legacy_without_hash'
    delivery = report.get('delivery')
    legacy_source = isinstance(delivery, dict) and delivery.get('source_integrity') == 'legacy_without_hash'
    report['viewer_source_integrity'] = 'legacy_without_hash' if legacy_source else report['viewer_integrity']
    if legacy_source:
        report['viewer_notice'] = '结果包点云哈希已核对；原始旧报告没有点云哈希，不能证明打包前未被修改。'
    return report, preview


def load_result(path, *, cancel_event=None, on_progress=None):
    report = read_result_report(path, cancel_event=cancel_event, on_progress=on_progress)
    return read_result_cloud(report, cancel_event=cancel_event, on_progress=on_progress)

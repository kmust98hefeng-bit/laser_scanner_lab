"""Device-independent scan planning. Loading a draft never creates or runs a job."""
import json
import math
import os
from pathlib import Path
import tempfile


DEFAULT_DRAFT = dict(start_angle_deg=0., step_angle_deg=5., station_count=12,
                     settle_s=.3, angle_tolerance_deg=.05, stability_deg=.01)
LIMITS = dict(start_angle_deg=(-1e6, 1e6), step_angle_deg=(-360, 360), station_count=(1, 10000),
              settle_s=(.1, 60), angle_tolerance_deg=(.001, 180), stability_deg=(.001, 180))


def validate_draft(value):
    if not isinstance(value, dict) or set(value) != set(DEFAULT_DRAFT):
        raise ValueError('扫描计划字段不完整或包含不支持的设备设置')
    for key, (low, high) in LIMITS.items():
        item = value[key]
        if (type(item) not in (int, float) or not math.isfinite(item) or not low <= item <= high
                or (key == 'station_count' and type(item) is not int)
                or abs(item - round(item, 3)) > 1e-9):
            raise ValueError('扫描计划数值无效：' + key + '（最多三位小数）')
    return dict(value)


def draft_angles(value):
    value = validate_draft(value)
    angles = tuple(round(value['start_angle_deg'] + i * value['step_angle_deg'], 3)
                   for i in range(value['station_count']))
    if any(abs(angle) > 1e6 for angle in angles):
        raise ValueError('终点超出支持的角度范围，请调整起点、增量或站点数量。')
    if value['stability_deg'] > value['angle_tolerance_deg']:
        raise ValueError('停稳波动范围不能大于到位容差。')
    return angles


def save_draft(path, value):
    payload = json.dumps(dict(format='luma_scan_plan', version=1, draft=validate_draft(value)),
                         ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8')
    path = Path(path)
    descriptor, name = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_draft(path):
    with Path(path).open('rb') as stream:
        payload = stream.read(65537)
    if len(payload) > 65536:
        raise ValueError('扫描计划文件超过 64 KB')
    try:
        value = json.loads(payload)
        if (not isinstance(value, dict) or set(value) != {'format', 'version', 'draft'}
                or value['format'] != 'luma_scan_plan' or type(value['version']) is not int or value['version'] != 1):
            raise ValueError('不支持此扫描计划格式')
        return validate_draft(value['draft'])
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('扫描计划文件无法解析') from exc

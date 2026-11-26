"""Read-only review of recorded intrinsic calibration statistics and source images."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from io import BytesIO

import cv2
import numpy as np
from PIL import Image
from .reconstruction import _camera
from .task_control import checkpoint


REASONS = {'target_not_detected': '未检出完整靶标', 'pose_estimation_failed': '留出位姿求解失败',
           'near_duplicate_view': '靶标投影与已计入的图像近重复'}
ROLES = {'fit': '求解', 'holdout': '留出验证'}
MAX_REVIEW_BYTES = 256 * 1024 * 1024
MAX_REVIEW_PIXELS = 100_000_000


def load_intrinsics_review(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        payload = stream.read(20 * 1024 * 1024 + 1)
    if len(payload) > 20 * 1024 * 1024:
        raise ValueError('内参报告超过 20 MB')
    report = json.loads(payload)
    if not isinstance(report, dict):
        raise ValueError('内参报告格式无效')
    _camera(report)
    used, errors = report.get('used_images'), report.get('per_image_rms_px')
    if not isinstance(used, list) or not isinstance(errors, list) or len(used) != len(errors) or not used:
        raise ValueError('求解图像与逐图误差数量不一致')
    holdout = report.get('holdout', {})
    if not isinstance(holdout, dict):
        raise ValueError('留出统计格式无效')
    held, rejected = holdout.get('images', []), report.get('rejected_images', [])
    if not isinstance(held, list) or not isinstance(rejected, list) or len(used) + len(held) + len(rejected) > 10000:
        raise ValueError('逐图记录格式无效或超过 10000 项')
    rows, seen = [], set()

    def append(item, role, rms, reason=''):
        if not isinstance(item, dict) or role not in ROLES:
            raise ValueError('逐图记录或用途无效')
        filename, digest = item.get('path'), item.get('sha256')
        if not isinstance(filename, str) or not filename or '\0' in filename:
            raise ValueError('原图路径无效')
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in '0123456789abcdef' for char in digest) or digest in seen):
            raise ValueError('原图哈希无效或在求解与留出记录中重复')
        if rms is not None and (type(rms) not in (int, float) or not math.isfinite(rms) or rms < 0):
            raise ValueError('逐图误差无效')
        if not isinstance(reason, str):
            raise ValueError('未采用原因格式无效')
        seen.add(digest)
        rows.append(dict(path=filename, sha256=digest, role=role, rms_px=rms, reason=reason))

    for item, rms in zip(used, errors):
        if rms is None:
            raise ValueError('求解图像缺少误差')
        append(item, 'fit', rms)
    for item in held:
        if not isinstance(item, dict) or item.get('rms_reprojection_px') is None:
            raise ValueError('留出图像缺少误差')
        append(item, 'holdout', item['rms_reprojection_px'])
    for item in rejected:
        if not isinstance(item, dict) or not item.get('reason'):
            raise ValueError('未采用图像缺少原因')
        append(item, item.get('role'), None, item['reason'])
    if holdout and (type(holdout.get('evaluated')) is not int or holdout['evaluated'] != len(held)
                    or type(holdout.get('selected')) is not int
                    or holdout['selected'] != len(held) + sum(r['role'] == 'holdout' and bool(r['reason']) for r in rows)):
        raise ValueError('留出统计与逐图记录不一致')
    return dict(report=report, report_path=str(path), report_sha256=hashlib.sha256(payload).hexdigest(),
                rows=rows, has_holdout_statistics=bool(holdout))


def read_review_image(review, index, replacement=None, *, cancel_event=None):
    checkpoint(cancel_event)
    row = review['rows'][index]
    path = Path(replacement).resolve() if replacement else (Path(review['report_path']).parent / row['path']).resolve()
    digest, parts, size = hashlib.sha256(), [], 0
    try:
        with path.open('rb') as stream:
            while chunk := stream.read(1024 * 1024):
                checkpoint(cancel_event)
                size += len(chunk)
                if size > MAX_REVIEW_BYTES: raise ValueError('单张原图超过 256 MiB，当前检查不支持')
                digest.update(chunk); parts.append(chunk)
    except FileNotFoundError as exc:
        raise ValueError('找不到报告引用的原图，请使用“重新定位所选原图”选择同一文件。') from exc
    if digest.hexdigest() != row['sha256']:
        raise ValueError('原图 SHA256 与报告不符，未显示替换内容')
    checkpoint(cancel_event)
    payload = b''.join(parts)
    with Image.open(BytesIO(payload)) as header:
        if header.width * header.height > MAX_REVIEW_PIXELS: raise ValueError('原图超过一亿像素，当前检查不支持')
    checkpoint(cancel_event)
    gray = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or list(gray.shape[::-1]) != review['report']['image_size']:
        raise ValueError('原图无法解码或尺寸与报告不符')
    checkpoint(cancel_event)
    return dict(gray=gray, path=str(path))


def export_review_csv(review, path, *, protected_paths=()):
    """Export report statistics only; neither original report nor images are edited."""
    target = Path(path).resolve()
    if target.suffix.lower() != '.csv':
        raise ValueError('请使用 .csv 文件扩展名')
    protected = {Path(review['report_path']).resolve()}
    protected.update((Path(review['report_path']).parent / row['path']).resolve() for row in review['rows'])
    protected.update(Path(value).resolve() for value in protected_paths)
    if target in protected:
        raise ValueError('导出文件不能覆盖报告或原图')
    def cell(value):
        value = str(value)
        return "'" + value if value.lstrip().startswith(('=', '+', '-', '@')) else value
    descriptor, temporary = tempfile.mkstemp(prefix='.' + target.name, dir=target.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('role', 'status', 'rms_px', 'reason', 'image_path', 'image_sha256', 'report_sha256'))
            for row in review['rows']:
                writer.writerow((row['role'], 'rejected' if row['reason'] else 'evaluated',
                                 '' if row['rms_px'] is None else row['rms_px'], cell(row['reason']),
                                 cell(row['path']), row['sha256'], review['report_sha256']))
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)

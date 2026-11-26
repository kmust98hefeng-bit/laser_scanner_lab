"""Read calibration images and explicitly validate adjacent capture metadata."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from .task_control import checkpoint
from .camera_window import require_full_window


def import_failure_reason(error):
    if isinstance(error, FileNotFoundError):
        return '原图或对应采集元数据不存在，请检查路径或恢复文件。'
    if isinstance(error, PermissionError):
        return '无法读取文件，请检查访问权限或文件占用。'
    return str(error) or type(error).__name__


def _metadata(path):
    with path.open('rb') as stream:
        payload = stream.read(1024 * 1024 + 1)
    if len(payload) > 1024 * 1024:
        raise ValueError('采集元数据超过 1 MB')
    try:
        value = json.loads(payload)
    except (ValueError, UnicodeError) as exc:
        raise ValueError('同名采集元数据无法解析') from exc
    if not isinstance(value, dict):
        raise ValueError('同名采集元数据必须为对象')
    return value, hashlib.sha256(payload).hexdigest()


def _identity(metadata, digest, width, height):
    if metadata.get('image_sha256') != digest:
        raise ValueError('采集元数据与原图 SHA256 不符')
    if (type(metadata.get('width')) is not int or type(metadata.get('height')) is not int
            or (metadata['width'], metadata['height']) != (width, height)):
        raise ValueError('采集元数据与原图尺寸不符')
    if metadata.get('pixel_format') != 'Mono8':
        raise ValueError('采集元数据不是 Mono8')
    settings = metadata.get('settings_readback') or {}
    if not isinstance(settings, dict):
        raise ValueError('相机参数记录格式无效')
    if metadata.get('capture_window') is not None or settings.get('capture_window') is not None:
        raise ValueError('裁剪采集图像不能作为当前全幅内参输入')
    require_full_window(metadata, (width, height))
    camera = metadata.get('camera')
    nested_serial = camera.get('serial') if isinstance(camera, dict) else None
    serial = metadata.get('serial', nested_serial)
    if not isinstance(serial, str) or not serial.strip():
        raise ValueError('采集元数据缺少相机序列号')
    if nested_serial is not None and nested_serial != serial:
        raise ValueError('采集元数据中的相机序列号相互矛盾')
    source = metadata.get('source')
    if source is None and isinstance(camera, dict) and camera.get('transport') in ('gige', 'usb'):
        source = 'hardware'  # Existing hikrobot_capture.py sidecar format.
    if source not in ('hardware', 'demo'):
        raise ValueError('无法识别采集元数据的图像来源')
    return dict(source=source, serial=serial, pixel_format='Mono8')


def read_image_record(path):
    path = Path(path).resolve()
    payload = path.read_bytes()
    raw = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED) if payload else None
    if raw is None or raw.ndim not in (2, 3):
        raise ValueError('无法读取原图')
    digest = hashlib.sha256(payload).hexdigest()
    height, width = raw.shape[:2]
    record = dict(image_path=str(path), image_sha256=digest, width=width, height=height, source='import')
    sidecar = path.with_suffix('.json')
    if sidecar.exists():
        metadata, metadata_hash = _metadata(sidecar)
        if raw.ndim != 2 or raw.dtype != np.uint8:
            raise ValueError('有采集身份的原图必须是单通道 8 位图像')
        record.update(_identity(metadata, digest, width, height))
        record['capture_metadata'] = dict(path=str(sidecar), sha256=metadata_hash)
    return record


def verify_import_identity(record):
    """Recheck bound metadata and return that verified snapshot, or None if unbound."""
    reference = record.get('capture_metadata')
    if reference is None:
        return
    if not isinstance(reference, dict) or not isinstance(reference.get('path'), str):
        raise ValueError('导入图像的采集元数据引用无效')
    metadata, digest = _metadata(Path(reference['path']))
    if digest != reference.get('sha256'):
        raise ValueError('导入后采集元数据已改变，请重新导入并核对')
    identity = _identity(metadata, record['image_sha256'], record['width'], record['height'])
    if any(record.get(key) != value for key, value in identity.items()):
        raise ValueError('图像来源或相机身份与绑定的采集元数据不符')
    return metadata


def import_image_records(paths, known_hashes=(), *, cancel_event=None, on_progress=None):
    known = set(known_hashes)
    records, rejected, duplicates, items = [], [], 0, []
    for index, name in enumerate(paths):
        checkpoint(cancel_event, on_progress, index, len(paths), '读取原图与采集身份')
        try:
            record = read_image_record(name)
        except (OSError, ValueError, cv2.error) as exc:
            reason = import_failure_reason(exc)
            rejected.append(dict(path=str(name), reason=reason))
            items.append(dict(path=str(name), status='rejected', reason=reason))
            continue
        item = dict(path=record['image_path'], image_sha256=record['image_sha256'],
                    size=f'{record["width"]} × {record["height"]}', serial=record.get('serial'))
        if record['image_sha256'] in known:
            duplicates += 1
            items.append(dict(item, status='duplicate', reason='图像内容已在数据集或本批次中'))
            continue
        items.append(dict(item, status='added', reason='采集元数据已核对' if record.get('capture_metadata') else '外部导入，未绑定采集身份'))
        known.add(record['image_sha256'])
        records.append(record)
    checkpoint(cancel_event, on_progress, len(paths), len(paths), '导入核对完成')
    return dict(records=records, rejected=rejected, duplicates=duplicates, items=items)

"""Compose calibrated single-laser reports into one self-contained input."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .core import run_id, utc_now


def save_laser_bundle(paths, directory):
    from .calibration_report import load_calibration_report

    if not 2 <= len(paths) <= 16:
        raise ValueError('请选择 2 至 16 份不同激光的光平面报告')
    channels = []
    identity = None
    used_ids = set()
    for path in paths:
        review = load_calibration_report(path, 'laser')
        report = review['report']
        current = {key: report[key] for key in ('source', 'camera_serial', 'image_size')}
        current['intrinsics_sha256'] = report['inputs']['intrinsics']['sha256']
        if identity is not None and current != identity:
            raise ValueError('各路光平面须使用同一相机、采集来源、分辨率和内参')
        identity = current
        laser_id = report['laser_plane']['laser_id']
        if laser_id in used_ids:
            raise ValueError('光平面报告的激光编号重复：' + laser_id)
        used_ids.add(laser_id)
        channels.append(dict(laser_plane=report['laser_plane'], stripe=report['stripe'],
                             calibration_report=dict(path=report['result_path'], sha256=review['sha256'])))
    payload = dict(schema_version=1, kind='luma_laser_bundle', created_utc=utc_now(), units='mm',
                   coordinate_frame='OpenCV camera frame', **identity, channels=channels)
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / run_id()
    with TemporaryDirectory(prefix='.laser_bundle_', dir=root) as temporary:
        staging = Path(temporary)
        (staging / 'laser_bundle.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
                                                  encoding='utf-8')
        staging.rename(destination)
    return destination / 'laser_bundle.json'

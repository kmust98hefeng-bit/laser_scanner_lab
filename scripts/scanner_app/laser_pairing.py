"""Editable pairing drafts; each save publishes a new immutable revision."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .core import run_id
from .laser_calibration import _pairs, _target
from .reconstruction import _stripe_profile


def validate_pairing_draft(payload, records):
    if not isinstance(payload, dict) or type(payload.get('schema_version')) is not int or payload['schema_version'] != 1:
        raise ValueError('配对文件版本无效')
    if not isinstance(payload.get('laser_id'), str) or not payload['laser_id'].strip():
        raise ValueError('请填写激光编号')
    if not records:
        raise ValueError('采集清单中没有图像')
    first = next(iter(records.values()))
    size = [first.get('width'), first.get('height')]
    if any(type(n) is not int or n <= 0 for n in size) or any(
            [r.get('width'), r.get('height')] != size for r in records.values()):
        raise ValueError('配对清单中的图像尺寸无效或不一致')
    _target(payload)
    _stripe_profile(payload, size)
    _pairs(payload, records, require_complete=False)
    return deepcopy(payload)


def load_pairing_draft(path, records):
    with Path(path).open('rb') as stream:
        content = stream.read(20 * 1024 * 1024 + 1)
    if len(content) > 20 * 1024 * 1024:
        raise ValueError('配对文件超过 20 MB')
    return validate_pairing_draft(json.loads(content), records)


def save_pairing_revision(directory, payload, records):
    payload = validate_pairing_draft(payload, records)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / ('pairing_' + run_id())
    # A directory rename publishes only a complete JSON; no existing pairing is overwritten.
    with TemporaryDirectory(prefix='.pairing_', dir=directory) as temporary:
        staging = Path(temporary)
        with (staging / 'pairing.json').open('w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        staging.rename(destination)
    return destination / 'pairing.json'

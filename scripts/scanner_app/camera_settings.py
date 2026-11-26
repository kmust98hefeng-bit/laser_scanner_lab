"""Camera-specific requested settings; loading never writes to a device."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile


def validate_preset(value):
    if (not isinstance(value, dict) or type(value.get('schema_version')) is not int
            or value['schema_version'] != 1 or value.get('kind') != 'camera_exposure_preset'
            or value.get('source') not in ('hardware', 'demo')
            or value.get('intent') != 'requested_settings'
            or not isinstance(value.get('serial'), str) or not value['serial'].strip()
            or len(value['serial']) > 256 or any(ord(c) < 32 for c in value['serial'])):
        raise ValueError('相机参数方案格式或设备身份无效')
    for key, low, high in (('exposure_us', 1, 1000000), ('gain_db', 0, 48)):
        number = value.get(key)
        if type(number) not in (int, float) or not math.isfinite(number) or not low <= number <= high:
            raise ValueError('方案曝光或增益超出允许范围')
    return dict(value)


def make_preset(source, serial, exposure, gain):
    return validate_preset(dict(schema_version=1, kind='camera_exposure_preset', source=source,
        serial=serial, exposure_us=exposure, gain_db=gain, intent='requested_settings',
        created_utc=datetime.now(timezone.utc).isoformat()))


def load_preset(path):
    with Path(path).open('rb') as stream:
        content = stream.read(65537)
    if len(content) > 65536:
        raise ValueError('参数方案超过 64 KB')
    try:
        return validate_preset(json.loads(content))
    except (UnicodeError, RecursionError) as exc:
        raise ValueError('参数方案编码或结构无效') from exc


def save_preset(path, value):
    value = validate_preset(value)
    content = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='.camera_preset_',
                                         suffix='.tmp', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

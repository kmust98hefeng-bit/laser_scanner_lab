"""Compatibility checks for recorded camera windows. Older records omit this field."""


def require_full_window(record, size):
    settings = record.get('settings_readback')
    if isinstance(settings, dict) and settings.get('capture_window') is not None:
        legacy = settings['capture_window']
        if (not isinstance(legacy, (list, tuple)) or len(legacy) != 4
                or any(type(value) is not int for value in legacy)
                or list(legacy) != [0, 0, *size]):
            raise ValueError('acquisition window 与标定图像尺寸或起点不一致')
    if 'acquisition_window' not in record:
        return
    window = record['acquisition_window']
    if not isinstance(window, dict):
        raise ValueError('acquisition window 回读格式无效')
    offset = window.get('offset_px')
    actual = window.get('size_px')
    limit = window.get('max_size_px')
    for pair in (offset, actual, limit) if 'max_size_px' in window else (offset, actual):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(type(value) is not int for value in pair):
            raise ValueError('acquisition window 回读格式无效')
    if list(actual) != list(size) or min(actual) <= 0 or min(offset) < 0:
        raise ValueError('acquisition window 回读与原图尺寸不符')
    if any(offset) or (limit is not None and list(limit) != list(actual)):
        raise ValueError('acquisition window 不是当前相机模式的全幅，请使用全幅原图')

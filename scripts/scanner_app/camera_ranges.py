"""Device-reported float bounds; unknown limits never masquerade as hardware limits."""
import math

FIELDS = (('ExposureTime', '曝光', 'μs'), ('Gain', '增益', 'dB'))


def valid_bounds(low, high, current):
    if (all(type(v) in (float, int) and math.isfinite(v) for v in (low, high, current))
            and low <= current <= high):
        return dict(minimum=low, maximum=high)
    return None


def range_error(ranges, exposure, gain):
    for (key, label, unit), value in zip(FIELDS, (exposure, gain)):
        bounds = ranges.get(key)
        if bounds and not bounds['minimum'] <= value <= bounds['maximum']:
            return f'{label}输入 {value:g} {unit} 超出当前设备范围 {bounds["minimum"]:g}–{bounds["maximum"]:g} {unit}'
    return ''


def range_summary(ranges):
    return '\n'.join(f'{label}：{ranges[key]["minimum"]:g}–{ranges[key]["maximum"]:g} {unit}'
        if ranges.get(key) else f'{label}：设备未提供有效范围' for key, label, unit in FIELDS)

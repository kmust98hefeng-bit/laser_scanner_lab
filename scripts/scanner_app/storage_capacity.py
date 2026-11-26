"""Read-only disk snapshots and explicit acquisition budgets; never reserve space."""
from datetime import datetime, timezone
from pathlib import Path
import shutil

MIB = 1024 * 1024


def format_bytes(value):
    for suffix, divisor in (('GiB', 1024 ** 3), ('MiB', MIB), ('KiB', 1024)):
        if value >= divisor:
            return f'{value / divisor:.1f} {suffix}'
    return f'{value} B'


def scan_budget(image_size, remaining):
    if (len(image_size) != 2 or any(type(v) is not int or not 1 <= v <= 65536 for v in image_size)
            or type(remaining) is not int or not 0 <= remaining <= 10000):
        raise ValueError('存储预算的图像尺寸或剩余站数无效')
    # Planning allowance, not a PNG compression prediction or worst-case journal bound.
    raw = image_size[0] * image_size[1]
    return remaining * ((raw * 110 + 99) // 100 + 256 * 1024) + (16 * MIB if remaining else 0)


def capacity_snapshot(directory, required_bytes):
    if type(required_bytes) is not int or required_bytes < 0:
        raise ValueError('存储预算无效')
    target = Path(directory).resolve()
    probe = target
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not probe.is_dir():
        raise OSError(f'保存目录不可用：{probe}')
    try:
        usage = shutil.disk_usage(probe)
    except OSError as exc:
        raise OSError(f'无法查询保存目录的可用空间，请检查磁盘连接与权限：{target}；{exc}') from exc
    return dict(directory=str(target), checked_directory=str(probe), free_bytes=usage.free,
                required_bytes=required_bytes, enough=usage.free >= required_bytes,
                checked_utc=datetime.now(timezone.utc).isoformat())


def require_capacity(directory, required_bytes):
    snapshot = capacity_snapshot(directory, required_bytes)
    if not snapshot['enough']:
        raise OSError(f'保存空间不足：可用 {format_bytes(snapshot["free_bytes"])}，'
                      f'本次需要预算 {format_bytes(required_bytes)}。'
                      f'请释放空间后重试，已有原图保留。目录：{snapshot["directory"]}')
    return snapshot

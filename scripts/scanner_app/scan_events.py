"""Bounded, read-only attempt snapshots, parsed by the history summary rules."""
import hashlib
import io
import os
from pathlib import Path

from .core import utc_now
from .scan_history import _parse_attempt
from .task_control import checkpoint


PHASE_NAMES = dict(started='开始执行', storage_checked='存储容量检查', positioning='定位',
                   trigger_requested='请求采图', committed='原图已保存',
                   rejected_frame_preserved='未采用图像已保留', finished='执行结束')


def signature(value):
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def read_scan_events(job, path, cancel_event=None):
    path = Path(path).resolve()
    if path.parent != job.directory or not path.match('attempt_*.jsonl'):
        raise ValueError('执行记录不在当前任务目录内')
    checkpoint(cancel_event)
    with path.open('rb') as stream:
        before = signature(os.fstat(stream.fileno()))
        if before[2] > 20 * 1024 * 1024:
            raise ValueError('单次执行记录超过 20 MB')
        blocks, size = [], 0
        while True:
            checkpoint(cancel_event)
            block = stream.read(1024 * 1024)
            if not block: break
            size += len(block)
            if size > 20 * 1024 * 1024: raise ValueError('单次执行记录超过 20 MB')
            blocks.append(block)
        if before != signature(os.fstat(stream.fileno())):
            raise ValueError('执行记录在读取期间变化，请重新读取')
    raw = b''.join(blocks)
    result = _parse_attempt(job, path, io.BytesIO(raw), len(raw), cancel_event, events=[])
    checkpoint(cancel_event)
    if before != signature(path.stat()):
        raise ValueError('执行记录在读取期间变化，请重新读取')
    result.update(sha256=hashlib.sha256(raw).hexdigest(), checked_utc=utc_now(), bytes=len(raw))
    return result

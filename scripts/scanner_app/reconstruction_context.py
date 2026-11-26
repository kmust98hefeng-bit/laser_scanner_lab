"""Compare displayed reconstruction provenance with explicitly selected input bytes."""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import re
from threading import Event

from PyQt5.QtCore import QThread, pyqtSignal
from .core import utc_now
from .task_control import checkpoint, TaskCancelled

INPUTS = (('manifest', 'manifest_path', '采集清单'), ('intrinsics', 'intrinsics_path', '相机内参'),
          ('geometry', 'geometry_path', '几何文件'), ('laser_calibration', 'laser_calibration_path', '光平面报告'))


def content_hash(path, cancel_event=None):
    digest, size = hashlib.sha256(), 0
    with Path(path).open('rb') as stream:
        before = os.fstat(stream.fileno())
        while True:
            checkpoint(cancel_event)
            block = stream.read(1024 * 1024)
            if not block: break
            size += len(block)
            if size > 64 * 1024 * 1024:
                raise ValueError('文件超过本次核对上限 64 MiB')
            digest.update(block)
        after = os.fstat(stream.fileno())
    current = Path(path).stat()
    identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)
    if identity(before) != identity(after) or identity(after) != identity(current):
        raise ValueError('文件在核对期间改变，请重试')
    checkpoint(cancel_event)
    return digest.hexdigest()


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def recorded_input_paths(result):
    """Use absolute paths recorded by reconstruction, independent of the working directory."""
    entries = result.get('inputs')
    if not isinstance(entries, dict):
        return {}
    paths = {}
    for key, field, _ in INPUTS:
        entry = entries.get(key)
        path = entry.get('path') if isinstance(entry, dict) else None
        if isinstance(path, str) and '\x00' not in path and Path(path).is_absolute():
            paths[field] = path
    return paths


def compare_result_inputs(result, paths, cancel_event=None, on_progress=None):
    expected_report = result.get('viewer_report_sha256')
    if not valid_hash(expected_report):
        raise ValueError('显示结果缺少已核对的报告哈希，请重新载入结果')
    report_path = result['result_path']
    if content_hash(report_path, cancel_event) != expected_report:
        raise ValueError('报告已改变，与当前显示结果不符，请重新载入结果')
    inputs = result.get('inputs')
    inputs = inputs if isinstance(inputs, dict) else {}
    checks = []
    for index, (key, field, label) in enumerate(INPUTS):
        checkpoint(cancel_event, on_progress, index, len(INPUTS), '核对' + label)
        entry, path = inputs.get(key), paths.get(field, '')
        row = dict(key=key, label=label, path=str(path), status='unknown', message='')
        if key == 'laser_calibration' and key not in inputs:
            row.update(status='different' if path else 'matched',
                       message='此结果未使用独立光平面报告' + ('，当前已选择报告' if path else ''))
        elif not isinstance(entry, dict) or not valid_hash(entry.get('sha256')):
            row['message'] = '报告缺少有效输入哈希，无法核对'
        elif not path:
            row.update(status='different', message='当前未选择此输入', expected_sha256=entry['sha256'])
        else:
            row['expected_sha256'] = entry['sha256']
            try:
                actual = content_hash(path, cancel_event)
            except (OSError, ValueError) as exc:
                row['message'] = '无法读取：' + str(exc)
            else:
                row.update(actual_sha256=actual, status='matched' if actual == entry['sha256'] else 'different',
                           message='内容哈希一致' if actual == entry['sha256'] else '内容哈希不同')
        checks.append(row)
    if content_hash(report_path, cancel_event) != expected_report:
        raise ValueError('报告在核对期间改变，请重新载入结果')
    checkpoint(cancel_event, on_progress, len(INPUTS), len(INPUTS), '输入对应关系核对完成')
    status = ('different' if any(row['status'] == 'different' for row in checks) else
              'unknown' if any(row['status'] == 'unknown' for row in checks) else 'matched')
    return dict(status=status, checked_utc=utc_now(), report_path=report_path,
                report_sha256=expected_report, checks=checks)


class ResultContextWorker(QThread):
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()
    progress = pyqtSignal(int, int, str)

    def __init__(self, result, paths, parent, *, restore=False):
        super().__init__(parent)
        self.result = deepcopy(result)
        self.paths = recorded_input_paths(self.result) if restore else dict(paths)
        self.cancel_event = Event()

    def run(self):
        try:
            outcome = compare_result_inputs(self.result, self.paths, self.cancel_event, self.progress.emit)
        except TaskCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)
        else:
            self.completed.emit(outcome)

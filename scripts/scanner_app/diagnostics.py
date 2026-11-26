"""Local diagnostic snapshots and bounded event presentation; no device I/O."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from threading import Event
from PyQt5.QtCore import QThread, pyqtSignal
from .task_control import checkpoint, TaskCancelled

MAX_EVENTS = 1000
MAX_MESSAGE_CHARS = 8192
MAX_EXPORT_BYTES = 40 * 1024 * 1024
LEVEL_NAMES = dict(info='信息', success='成功', warning='警告', error='错误')


def filtered_events(events, level='', query=''):
    query = query.casefold()
    return [item for item in events if (not level or item['level'] == level)
            and query in (item['utc'] + ' ' + item['level'] + ' ' + item['message']).casefold()]


def event_text(events):
    return '\n'.join(f'{item["utc"]}  {LEVEL_NAMES.get(item["level"], item["level"])}  {item["message"]}'
                     for item in events)


def write_diagnostics(path, snapshot, *, overwrite=False, cancel_event=None):
    """Serialize the captured snapshot before touching the destination, then publish atomically."""
    checkpoint(cancel_event)
    payload = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8')
    if len(payload) > MAX_EXPORT_BYTES:
        raise ValueError('诊断快照超过 40 MiB，请减少事件内容后重新导出')
    path = Path(path).resolve()
    if path.exists() and not overwrite:
        raise FileExistsError('诊断文件已存在，请选择新文件名')
    descriptor, name = tempfile.mkstemp(prefix='.luma_diagnostics_', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            for offset in range(0, len(payload), 1024 * 1024):
                checkpoint(cancel_event)
                block = payload[offset:offset + 1024 * 1024]
                if stream.write(block) != len(block):
                    raise OSError('诊断文件写入不完整')
            stream.flush(); os.fsync(stream.fileno())
        if temporary.read_bytes() != payload:
            raise OSError('诊断文件回读不一致，未替换已有文件')
        checkpoint(cancel_event)
        if overwrite:
            os.replace(temporary, path)
        elif os.name == 'nt':
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
        return dict(path=str(path), bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    finally:
        temporary.unlink(missing_ok=True)


class DiagnosticExportWorker(QThread):
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, path, snapshot, overwrite=False, parent=None):
        super().__init__(parent)
        self.path, self.snapshot, self.overwrite = path, snapshot, overwrite
        self.cancel_event = Event()

    def run(self):
        try:
            result = write_diagnostics(self.path, self.snapshot, overwrite=self.overwrite, cancel_event=self.cancel_event)
            result['events'] = len(self.snapshot['recent_events'])
            self.completed.emit(result)
        except TaskCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)

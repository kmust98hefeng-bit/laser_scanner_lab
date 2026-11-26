"""Read-only, cancellable original preview bound to a geometry input snapshot."""
from copy import deepcopy
import hashlib
from pathlib import Path
from threading import Event

from PyQt5.QtCore import QThread, pyqtSignal
from .image_review import read_bound_image
from .task_control import checkpoint, TaskCancelled
from .session_paths import session_image_path


def verify_manifest(path, expected, cancel_event):
    digest, size = hashlib.sha256(), 0
    with Path(path).open('rb') as stream:
        while True:
            checkpoint(cancel_event)
            block = stream.read(1024 * 1024)
            if not block: break
            size += len(block)
            if size > 64 * 1024 * 1024:
                raise ValueError('清单超过当前预览上限 64 MiB')
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError('采集清单已变化，请关闭并重新打开当前窗口')


def read_rotary_preview(manifest, expected, record, cancel_event=None):
    manifest = Path(manifest).resolve()
    verify_manifest(manifest, expected, cancel_event)
    if (record.get('source') not in ('hardware', 'demo') or record.get('pixel_format') != 'Mono8'
            or any(type(record.get(key)) is not int or record[key] <= 0 for key in ('width', 'height'))):
        raise ValueError('原图记录须为有效尺寸的 Mono8 硬件或演示采集')
    if record['source'] == 'hardware' and not str(record.get('serial') or '').strip():
        raise ValueError('硬件原图缺少相机序列号')
    path = session_image_path(manifest.parent, record)
    result = read_bound_image(dict(record, image_path=str(path)), cancel_event)
    verify_manifest(manifest, expected, cancel_event)
    return result


class RotaryPreviewWorker(QThread):
    loaded = pyqtSignal(int, dict)
    failed = pyqtSignal(int, str)

    def __init__(self, manifest, digest, record, generation, parent):
        super().__init__(parent)
        self.manifest, self.digest = manifest, digest
        self.record, self.generation = deepcopy(record), generation
        self.cancel_event = Event()

    def run(self):
        try:
            result = read_rotary_preview(self.manifest, self.digest, self.record, self.cancel_event)
        except TaskCancelled:
            return
        except Exception as exc:
            self.failed.emit(self.generation, str(exc) or type(exc).__name__)
        else:
            self.loaded.emit(self.generation, result)

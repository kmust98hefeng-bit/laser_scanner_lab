"""One nonmodal runtime incident, bounded evidence and best-effort stop requests."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import traceback

from PyQt5.QtCore import QObject, QThread, QTimer, Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QApplication, QDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QVBoxLayout
from PyQt5 import sip
from luma_runtime import APP_VERSION


def safe_text(value, limit=8192):
    try: text = str(value)
    except Exception: text = '<错误信息无法转换为文本>'
    return text if len(text) <= limit else text[:limit] + '\n…（已截断）'


def error_record(kind, value, tb):
    try: details = ''.join(traceback.format_exception(kind, value, tb, limit=40))
    except Exception: details = safe_text(value)
    return dict(schema_version=1, kind='luma_runtime_error', version=APP_VERSION,
        occurred_utc=datetime.now(timezone.utc).isoformat(), process_id=os.getpid(),
        thread=safe_text(threading.current_thread().name, 256), error_type=safe_text(getattr(kind, '__name__', kind), 256),
        message=safe_text(value), traceback=safe_text(details, 128 * 1024),
        scope='first_unhandled_error_in_this_process', raw_images_included=False)


def write_runtime_error(record, root, fallback=None):
    payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    failures = []
    directories = [Path(root) / 'results/workbench/errors', Path(fallback or tempfile.gettempdir())]
    for index, directory in enumerate(directories):
        temporary = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(prefix='luma_runtime_', suffix='.tmp', dir=directory, delete=False) as stream:
                temporary = Path(stream.name); stream.write(payload); stream.flush(); os.fsync(stream.fileno())
            if temporary.read_bytes() != payload: raise OSError('错误记录回读不一致')
            final = temporary.with_suffix('.json'); os.rename(temporary, final)
            return dict(path=str(final.resolve()), fallback=bool(index), errors=failures)
        except (OSError, ValueError) as exc:
            failures.append(safe_text(exc))
        finally:
            if temporary is not None:
                try: temporary.unlink(missing_ok=True)
                except OSError: pass
    raise OSError('错误记录未能保存：' + '；'.join(failures))


class ErrorRecordWorker(QThread):
    saved = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, record, root, parent):
        super().__init__(parent); self.record, self.root = deepcopy(record), root

    def run(self):
        try: result = write_runtime_error(self.record, self.root)
        except Exception as exc: self.failed.emit(safe_text(exc))
        else: self.saved.emit(result)


class RuntimeErrorDialog(QDialog):
    def __init__(self, controller, parent):
        super().__init__(parent)
        self.controller = controller
        self.setWindowTitle('程序错误 · 处理与记录'); self.setWindowModality(Qt.NonModal)
        self.resize(850, 640); self.setMinimumSize(650, 510)
        layout = QVBoxLayout(self)
        note = QLabel('程序发生未处理错误。失败操作未自动重试。请先核对设备状态，再将需要保留的工作方案另存并重启。\n'
                      '软件停止请求不等于已停稳；此窗口不会自动关闭程序或覆盖工作方案。')
        note.setWordWrap(True); note.setTextFormat(Qt.PlainText); layout.addWidget(note)
        self.summary = QLabel(); self.summary.setWordWrap(True); self.summary.setTextFormat(Qt.PlainText); layout.addWidget(self.summary)
        self.path = QLineEdit(); self.path.setReadOnly(True); layout.addWidget(self.path)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True); layout.addWidget(self.details, 1)
        actions = QHBoxLayout()
        self.copy_button = QPushButton('复制错误详情'); self.copy_button.clicked.connect(self.copy)
        self.folder_button = QPushButton('打开记录目录'); self.folder_button.clicked.connect(self.open_folder)
        close = QPushButton('关闭提示'); close.clicked.connect(self.reject)
        for button in (self.copy_button, self.folder_button, close): actions.addWidget(button)
        layout.addLayout(actions); self.refresh()

    def refresh(self):
        c = self.controller
        first = c.first or {}
        self.summary.setText(safe_text(first.get('message', ''), 160) +
            f'\n本进程累计 {c.count} 次未处理错误；保存首次错误记录。\n' + safe_text(c.record_status, 300))
        self.summary.setToolTip(c.record_status)
        self.path.setText(c.record_path); self.path.setCursorPosition(0); self.path.setToolTip(c.record_path)
        self.folder_button.setEnabled(bool(c.record_path))
        self.details.setPlainText(c.detail_text())

    def copy(self): QApplication.clipboard().setText(self.controller.detail_text())

    def open_folder(self):
        if self.controller.record_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.controller.record_path).parent)))


class RuntimeErrorController(QObject):
    received = pyqtSignal(dict)

    def __init__(self, root, *, show_dialogs=True):
        super().__init__()
        self.root, self.show_dialogs = root, show_dialogs
        self.window = self.worker = self.dialog = None
        self.first = None; self.count = 0; self.latest_message = ''
        self.record_path = ''; self.record_status = '尚无程序错误'
        self._lock = threading.Lock(); self._queued = False; self._received_count = 0
        self.previous_hook = self.previous_thread_hook = None
        self.received.connect(self.receive, Qt.QueuedConnection)
        self.refresh_timer = QTimer(self); self.refresh_timer.setSingleShot(True)
        self.refresh_timer.timeout.connect(self.refresh)

    def install(self):
        self.previous_hook, self.previous_thread_hook = sys.excepthook, threading.excepthook
        sys.excepthook = self.hook; threading.excepthook = self.thread_hook

    def restore(self):
        if sys.excepthook == self.hook: sys.excepthook = self.previous_hook
        if threading.excepthook == self.thread_hook: threading.excepthook = self.previous_thread_hook

    def attach(self, window):
        self.window = window; window.runtime_errors = self
        window.runtime_error_button.clicked.connect(self.show_dialog)

    def thread_hook(self, args): self.hook(args.exc_type, args.exc_value, args.exc_traceback)

    def hook(self, kind, value, tb):
        # Repeated timer/worker errors share one queued notification and never make a dialog/log storm.
        message = safe_text(value, 2048)
        with self._lock:
            self._received_count += 1
            self.latest_message = message
            if self._queued: return
            self._queued = True
            first = self._received_count == 1
        try: self.received.emit(error_record(kind, value, tb) if first else {})
        except Exception: pass  # Interpreter shutdown may have already deleted the Qt object.

    def receive(self, record):
        with self._lock:
            self.count = self._received_count; self._queued = False
        if self.first is not None:
            if not self.refresh_timer.isActive(): self.refresh_timer.start(200)
            return
        self.first = record
        actions = []
        def attempt(name, action):
            try:
                result = action()
                actions.append(dict(action=name, status='no_active_task' if result is False else 'requested'))
            except Exception as exc: actions.append(dict(action=name, status='request_failed', error=safe_text(exc)))
        w = self.window
        if w is not None:
            attempt('stage_stop', lambda: w.stage.request_stop())
            if hasattr(w, 'calibration_workflow_page'):
                attempt('cancel_calibration_workflow', lambda: w.calibration_workflow_page.request_cancel())
            def cancel(name):
                worker = w.analysis if name == 'analysis' else getattr(w, name).worker
                if worker is None: return False
                worker.cancel_event.set()
            for name in ('analysis', 'reconstruction_page', 'laser_calibration_page', 'axis_calibration_page', 'scan_page'):
                attempt('cancel_' + name, lambda name=name: cancel(name))
            attempt('cancel_image_review', lambda: w.image_review.invalidate())
            if getattr(w, 'camera_state', {}).get('connected'):
                attempt('pause_camera_preview', lambda: w.camera.submit('live', enabled=False))
            try:
                snapshot = json.dumps(dict(camera=w.camera_state, stage=w.stage_state), ensure_ascii=False, allow_nan=False)
                self.first['last_observed_device_state'] = safe_text(snapshot, 64 * 1024)
            except Exception as exc: self.first['device_snapshot_error'] = safe_text(exc)
        self.first['stop_requests'] = actions
        self.first['stop_verified'] = False
        self.record_status = '正在后台保存首次错误记录；可以先复制详情。'
        try:
            self.worker = worker = ErrorRecordWorker(self.first, self.root, self)
            worker.saved.connect(self.saved); worker.failed.connect(self.failed); worker.finished.connect(self.finished)
            worker.start()
        except Exception as exc:
            self.worker = None
            self.failed(safe_text(exc))
        self.refresh()
        if self.show_dialogs: self.show_dialog()

    def saved(self, result):
        self.record_path = result['path']
        self.record_status = '首次错误记录已保存。' + (' 数据目录不可写，已保存到临时目录。' if result['fallback'] else '')
        self.refresh()

    def failed(self, error):
        self.record_status = '错误记录未保存，请复制详情：' + safe_text(error, 2048)
        self.refresh()

    def finished(self):
        worker, self.worker = self.worker, None; worker.deleteLater()

    def state(self):
        return dict(count=self.count, first_error_utc=(self.first or {}).get('occurred_utc'),
                    record_path=self.record_path, record_status=self.record_status,
                    latest_message=self.latest_message, writing=self.worker is not None,
                    scope='first_unhandled_error_in_this_process', stop_verified=False)

    def detail_text(self):
        return json.dumps(dict(first_error=self.first, current_session=self.state()), ensure_ascii=False, indent=2)

    def refresh(self):
        # This recovery UI must not recursively raise if the original failure affected widgets.
        try:
            with self._lock: self.count = self._received_count
            if self.window is not None:
                self.window.runtime_error_button.setEnabled(bool(self.count))
                self.window.runtime_error_button.setText(f'查看程序错误（{self.count}）')
            if self.dialog is not None: self.dialog.refresh()
        except Exception: pass

    def show_dialog(self):
        if not self.first: return
        try:
            if self.dialog is not None and sip.isdeleted(self.dialog): self.dialog = None
            if self.dialog is None:
                parent = QApplication.activeModalWidget() or self.window
                dialog = RuntimeErrorDialog(self, parent); self.dialog = dialog
                dialog.finished.connect(self.close_dialog)
            self.dialog.refresh(); self.dialog.show(); self.dialog.raise_(); self.dialog.activateWindow()
        except Exception: self.dialog = None

    def close_dialog(self, result):
        dialog = self.sender()
        if self.dialog is dialog: self.dialog = None
        dialog.deleteLater()

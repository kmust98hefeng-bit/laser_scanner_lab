"""Recover a committed calibration report without rerunning the solver."""
from copy import deepcopy
from pathlib import Path
from threading import Event

from PyQt5.QtCore import QThread, Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .task_control import TaskCancelled, checkpoint


def bind_intrinsics_result(result):
    from .intrinsics_review import load_intrinsics_review
    saved = load_intrinsics_review(result['result_path'])
    expected = {key: value for key, value in result.items() if key != 'result_path' and not key.startswith('viewer_')}
    if saved['report'] != expected:
        raise ValueError('报告写出后内容发生变化，未替换当前显示结果')
    return {**saved['report'], 'result_path': saved['report_path'], 'viewer_report_sha256': saved['report_sha256']}


class SavedReportWorker(QThread):
    progress = pyqtSignal(int, int, str)
    action = 'recover_intrinsics'

    def __init__(self, kind, result, parent):
        super().__init__(parent)
        self.kind, self.expected = kind, deepcopy(result)
        self.cancel_event = Event(); self.loaded = None; self.error = None

    def run(self):
        try:
            checkpoint(self.cancel_event, self.progress.emit, message='核对已写出的标定报告')
            if self.kind == 'intrinsics': result = bind_intrinsics_result(self.expected)
            else:
                from .calibration_report import bind_saved_report
                result = bind_saved_report(self.expected, self.kind)
            checkpoint(self.cancel_event)
            self.loaded = result
        except TaskCancelled: pass
        except Exception as exc: self.error = str(exc) or type(exc).__name__


class SavedResultNotice(QWidget):
    retry_requested = pyqtSignal()
    recovered = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.pending = None
        box = QVBoxLayout(self); box.setContentsMargins(0, 0, 0, 0)
        self.message = QLabel(); self.message.setWordWrap(True); self.message.setTextFormat(Qt.PlainText)
        self.message.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.path = QLineEdit(); self.path.setReadOnly(True); self.path.setAccessibleName('已写出但尚未核对的报告')
        box.addWidget(self.message); box.addWidget(self.path)
        actions = QHBoxLayout()
        self.retry_button = QPushButton('重新核对已写出报告'); self.retry_button.clicked.connect(self.retry_requested)
        self.folder_button = QPushButton('打开所在目录'); self.folder_button.clicked.connect(self.open_folder)
        actions.addWidget(self.retry_button); actions.addWidget(self.folder_button); actions.addStretch()
        box.addLayout(actions); self.hide()

    def offer(self, result, reason):
        self.pending = deepcopy(result)
        path = str(result['result_path']); self.path.setText(path); self.path.setCursorPosition(0); self.path.setToolTip(path)
        self.set_message('报告曾成功写出，尚未核对；保留当前已确认结果。无需重新求解，可重试核对。\n' + reason)
        self.show()

    def set_message(self, text):
        self.message.setText(text[:500]); self.message.setToolTip(text)

    def set_available(self, available): self.retry_button.setEnabled(bool(available and self.pending))

    def clear_matching(self, result):
        if self.pending and str(result.get('result_path')) == str(self.pending.get('result_path')):
            self.pending = None; self.hide()

    def open_folder(self):
        if self.pending: QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.pending['result_path']).parent)))

    def make_worker(self, kind, progress):
        worker = SavedReportWorker(kind, self.pending, self)
        worker.progress.connect(progress.update_progress)
        worker.finished.connect(self.recovery_finished)
        worker.finished.connect(worker.deleteLater)
        progress.start(worker.cancel_event)
        self.set_message('正在重新读取并核对已写出报告；不重新求解，不修改原文件。')
        return worker

    def recovery_finished(self):
        worker = self.sender()
        if worker.cancel_event.is_set():
            self.set_message('核对已取消，报告文件与当前显示结果未修改；可再次核对。')
        elif worker.error:
            self.set_message('报告尚未通过核对，当前显示结果保持不变；可修复文件访问后重试。\n' + worker.error)
        elif worker.loaded is not None:
            self.recovered.emit(worker.loaded)
            self.clear_matching(worker.loaded)

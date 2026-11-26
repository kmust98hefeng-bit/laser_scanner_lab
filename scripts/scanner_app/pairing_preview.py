"""Independent, latest-selection-only original views for laser on/off pairing."""
from copy import deepcopy
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QHBoxLayout, QLineEdit, QPushButton, QVBoxLayout, QWidget
from .rotary_preview import RotaryPreviewWorker
from .widgets import PreviewCanvas, PreviewControls


class PairingPreview(QWidget):
    idle = pyqtSignal()

    def __init__(self, manifest, digest, parent=None):
        super().__init__(parent)
        self.manifest, self.digest = manifest, digest
        self.record = self.worker = self.pending = None
        self.generation = 0
        self.closing = False
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = PreviewCanvas(empty_text='选择关光或开光原图\n核对成功后显示原始像素')
        self.canvas.setMinimumSize(300, 170)
        layout.addWidget(self.canvas, 1)
        self.controls = PreviewControls(self.canvas); layout.addWidget(self.controls)
        row = QHBoxLayout()
        self.retry = QPushButton('重新核对'); self.retry.clicked.connect(self.reload)
        self.cancel = QPushButton('取消读取'); self.cancel.clicked.connect(self.cancel_read)
        row.addWidget(self.retry); row.addWidget(self.cancel)
        layout.addLayout(row)
        self.status = QLineEdit('尚未选择原图'); self.status.setReadOnly(True)
        self.status.setAccessibleName('配对原图读取状态'); layout.addWidget(self.status)
        self.refresh()

    def message(self, text):
        self.status.setText(text); self.status.setCursorPosition(0); self.status.setToolTip(text)

    def refresh(self):
        self.retry.setEnabled(self.record is not None and not self.closing)
        self.cancel.setEnabled((self.worker is not None or self.pending is not None) and not self.closing)

    def invalidate(self):
        self.generation += 1; self.pending = None
        if self.worker is not None: self.worker.cancel_event.set()
        self.canvas.clear_frame()

    def select(self, record):
        if self.closing: return
        self.record = deepcopy(record) if record else None
        self.reload()

    def reload(self):
        if self.closing: return
        self.invalidate()
        if self.record:
            self.pending = (self.generation, self.record)
            self.message('正在后台核对清单与原图 · ' + self.record['frame_id'])
            self.start()
        else: self.message('尚未选择原图')
        self.refresh()

    def start(self):
        if self.closing or self.worker is not None or self.pending is None: return
        generation, record = self.pending; self.pending = None
        self.worker = worker = RotaryPreviewWorker(self.manifest, self.digest, record, generation, self)
        worker.loaded.connect(self.loaded); worker.failed.connect(self.failed)
        worker.finished.connect(self.finished); worker.start()

    def loaded(self, generation, result):
        if generation != self.generation or self.closing: return
        self.canvas.set_frame(result['gray'])
        self.message(f'已核对 {self.record["width"]} × {self.record["height"]} · 帧 {self.record["frame_id"]}')

    def failed(self, generation, error):
        if generation != self.generation or self.closing: return
        self.canvas.clear_frame(); self.message('原图未载入：' + error)

    def finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater(); self.start(); self.refresh()
        if self.worker is None: self.idle.emit()

    def cancel_read(self):
        self.invalidate(); self.message('读取已取消，可重新核对。'); self.refresh()

    def shutdown(self):
        self.closing = True; self.invalidate(); self.refresh()

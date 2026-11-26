"""Latest-request-wins, hash-bound inline original-image review."""
from copy import deepcopy
import hashlib
import time
from io import BytesIO
from pathlib import Path
from threading import Event
import cv2
import numpy as np
from PIL import Image
from PyQt5.QtCore import QObject, QThread, pyqtSignal
from .core import image_statistics
from .image_import import verify_import_identity, import_failure_reason
from .task_control import checkpoint, TaskCancelled


def read_bound_image(record, cancel_event=None):
    digest = record.get('image_sha256')
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('图像记录缺少有效 SHA256，请重新导入原图')
    blocks, total, hasher = [], 0, hashlib.sha256()
    with Path(record['image_path']).open('rb') as stream:
        while True:
            checkpoint(cancel_event)
            block = stream.read(1024 * 1024)
            if not block: break
            total += len(block)
            if total > 256 * 1024 * 1024: raise ValueError('单张原图超过 256 MiB，当前回看不支持')
            blocks.append(block); hasher.update(block)
    if hasher.hexdigest() != digest:
        raise ValueError('原图 SHA256 与所选记录不符')
    payload = b''.join(blocks)
    with Image.open(BytesIO(payload)) as header:
        width, height = header.size
        if width * height > 100_000_000: raise ValueError('原图超过一亿像素，当前回看不支持')
    checkpoint(cancel_event)
    raw = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None: raise ValueError('无法解码原图')
    if any(record.get(key) is not None and record[key] != value for key, value in (('width', raw.shape[1]), ('height', raw.shape[0]))):
        raise ValueError('原图尺寸与所选记录不符')
    if record.get('source') in ('hardware', 'demo'):
        if raw.ndim != 2 or raw.dtype != np.uint8: raise ValueError('采集原图必须为单通道 8 位图像')
        gray = raw
    else:
        gray = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    verify_import_identity(record)
    checkpoint(cancel_event)
    statistics = image_statistics(gray)
    checkpoint(cancel_event)
    return dict(gray=gray, record=record, statistics=statistics)


class ImageReviewWorker(QThread):
    loaded = pyqtSignal(int, dict)
    failed = pyqtSignal(int, str)

    def __init__(self, record, generation, parent):
        super().__init__(parent)
        self.record, self.generation, self.cancel_event = record, generation, Event()

    def run(self):
        try:
            result = read_bound_image(self.record, self.cancel_event)
        except TaskCancelled:
            return
        except Exception as exc:
            self.failed.emit(self.generation, import_failure_reason(exc))
        else:
            self.loaded.emit(self.generation, result)


class ImageReviewController(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.worker = self.pending = None
        self.generation = 0
        self.active = self.applying = False
        self.live_roi = None
        self.resume_after_ns = None
        self.cancelling = False

    def status(self, text):
        for label in (self.window.image_review_status, self.window.calibration_image_status):
            label.setText(text); label.setVisible(bool(text))

    def request(self, record):
        w = self.window
        if w.closing or w.analysis is not None or w.scan_page.worker is not None or w.stage_state.get('busy'):
            w.log('warning', '请先结束当前处理、运动或扫描，再回看原图。'); return
        if not self.active:
            self.live_roi = deepcopy(w.canvas.roi)
            if w.camera_state.get('connected'): w.camera.submit('live', enabled=False)
        self.active = True
        self.cancelling = False
        self.resume_after_ns = None
        self.generation += 1
        self.pending = (self.generation, deepcopy(record))
        self.status('正在后台读取并核对原图，当前画面保持不变…')
        w.live_label.setText('○  原图回看')
        if self.worker is not None: self.worker.cancel_event.set()
        else: self.launch_pending()
        w.refresh_controls()

    def launch_pending(self):
        if self.pending is None or self.window.closing: return
        generation, record = self.pending; self.pending = None
        worker = ImageReviewWorker(record, generation, self)
        self.worker = worker
        worker.loaded.connect(self.loaded); worker.failed.connect(self.failed); worker.finished.connect(self.finished)
        worker.start()

    def loaded(self, generation, result):
        w = self.window
        if generation != self.generation or not self.active or w.closing: return
        gray, record = result['gray'], result['record']
        self.applying = True
        try:
            w.viewing_record = True
            w.current_gray, w.current_metadata = gray, record
            w.canvas.clear_roi(); w.canvas.corners = []; w.calibration_canvas.corners = []
            w.canvas.set_frame(gray); w.calibration_canvas.set_frame(gray)
        finally:
            self.applying = False
        w.frame_label.setText(f'历史原图 · {gray.shape[1]} × {gray.shape[0]} · {Path(record["image_path"]).name}')
        w.frame_label.setToolTip(record['image_path'])
        w.stat_frame.value.setText(f'{gray.shape[1]}×{gray.shape[0]}')
        w.stat_frame.detail.setText('历史原图 · SHA256 已核对')
        w.show_image_statistics(result['statistics'], historical=True)
        w.board_result.setText('原图已核对，可检测当前图特征。')
        self.status('已核对原图 SHA256 · ' + Path(record['image_path']).name
                    + (' · 外部图像灰度预览' if record.get('source') == 'import' else ''))
        w.log('info', '回看已核对原图：' + record['image_path'])
        w.refresh_controls()

    def failed(self, generation, error):
        if generation != self.generation or self.window.closing: return
        self.status('原图未载入：' + error + '；保留当前画面。')
        self.window.log('error', '原图回看失败：' + error)

    def finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.launch_pending()
        self.window.refresh_controls()

    def invalidate(self):
        self.generation += 1; self.pending = None
        if self.worker is not None: self.worker.cancel_event.set()

    def cancel(self):
        self.invalidate(); self.cancelling = True
        self.status('回看读取已取消，保留当前画面。')
        self.window.refresh_controls()

    def resume(self):
        self.invalidate(); self.active = False; self.status('')
        self.resume_after_ns = time.perf_counter_ns()
        self.window.canvas.roi = deepcopy(self.live_roi)
        roi = self.live_roi
        self.window.roi_label.setText(f'ROI {roi[2]} × {roi[3]} @ {roi[0]}, {roi[1]}' if roi else 'ROI 未设置')
        self.window.canvas.update()

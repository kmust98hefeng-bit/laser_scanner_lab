"""Stage-scoped progress with monotonic timing and cooperative cancellation."""
from datetime import datetime, timezone
import time
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout, QWidget


def duration(seconds):
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


class TaskProgress(QWidget):
    def __init__(self):
        super().__init__()
        self.cancel_event = None
        self.started = self.last_update = self.cancel_requested = None
        self.started_utc = None
        self.last_snapshot = None
        self.phase, self.done_count, self.total_count = '', 0, 0
        self.phase_label = QLineEdit()
        self.phase_label.setReadOnly(True)
        self.phase_label.setAccessibleName('当前任务阶段')
        self.timing = QLabel()
        self.timing.setTextFormat(Qt.PlainText)
        self.timing.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.timing.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.bar = QProgressBar()
        self.bar.setAccessibleName('当前阶段进度')
        self.cancel_button = QPushButton('取消任务')
        self.cancel_button.clicked.connect(self.request_cancel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.phase_label)
        row = QHBoxLayout(); row.addWidget(self.bar, 1); row.addWidget(self.cancel_button)
        layout.addLayout(row); layout.addWidget(self.timing)
        self.timer = QTimer(self); self.timer.setInterval(500); self.timer.timeout.connect(self.refresh_timing)
        self.hide()

    def start(self, cancel_event):
        self.cancel_event = cancel_event
        self.started = self.last_update = time.monotonic()
        self.started_utc = datetime.now(timezone.utc).isoformat()
        self.cancel_requested = self.last_snapshot = None
        self.cancel_button.setText('取消任务')
        self.cancel_button.setEnabled(True)
        self.update_progress(0, 0, '准备中')
        self.timer.start()
        self.show()

    def update_progress(self, done, total, message):
        if self.cancel_event is None: return
        self.phase = str(message)
        self.total_count = max(0, int(total))
        self.done_count = max(0, min(int(done), self.total_count)) if self.total_count else 0
        self.last_update = time.monotonic()
        maximum = min(self.total_count, 1_000_000)
        self.bar.setRange(0, maximum)
        self.bar.setValue(round(maximum * self.done_count / self.total_count) if maximum else 0)
        self.bar.setFormat(f'当前阶段 {self.done_count:,} / {self.total_count:,} · %p%' if maximum else '当前阶段未提供数量')
        self.bar.setToolTip('当前阶段的已处理数量；阶段切换时计数会重新开始，最终结果以任务状态为准。')
        self.refresh_timing()

    def snapshot(self):
        if self.cancel_event is None:
            return dict(self.last_snapshot) if self.last_snapshot else None
        now = time.monotonic()
        if self.cancel_event.is_set() and self.cancel_requested is None: self.cancel_requested = now
        return dict(running=True, started_utc=self.started_utc, finished_utc=None,
            elapsed_seconds=max(0., now - self.started), last_progress_age_seconds=max(0., now - self.last_update),
            phase=self.phase, phase_done=self.done_count, phase_total=self.total_count,
            cancellation_requested=self.cancel_requested is not None,
            cancellation_wait_seconds=max(0., now - self.cancel_requested) if self.cancel_requested is not None else None)

    def refresh_timing(self):
        state = self.snapshot()
        if not state or not state['running']: return
        text = '已用 ' + duration(state['elapsed_seconds']) + ' · 距上次进度 ' + duration(state['last_progress_age_seconds'])
        phase = self.phase
        if state['cancellation_requested']:
            phase = '已请求取消，等待当前操作返回 · ' + phase
            text += ' · 取消等待 ' + duration(state['cancellation_wait_seconds'])
            self.cancel_button.setText('等待取消…'); self.cancel_button.setEnabled(False)
        elif not self.total_count:
            phase += ' · 当前阶段未提供数量'
        if self.phase_label.text() != phase:
            self.phase_label.setText(phase); self.phase_label.setCursorPosition(0)
        self.phase_label.setToolTip(phase)
        self.timing.setText(text)
        self.timing.setToolTip(text + '\n计时不表示后台仍有新进度，也不据等待时间判定任务失败。取消在当前操作返回后响应。')

    def request_cancel(self):
        if self.cancel_event is not None:
            if self.cancel_requested is None: self.cancel_requested = time.monotonic()
            self.cancel_event.set()
            self.refresh_timing()

    def finish(self):
        self.timer.stop()
        if self.cancel_event is not None:
            self.last_snapshot = self.snapshot()
            self.last_snapshot.update(running=False, finished_utc=datetime.now(timezone.utc).isoformat())
        self.cancel_event = None
        self.hide()

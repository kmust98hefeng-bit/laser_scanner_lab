"""Paged attempt events with background refresh and explicit historical scope."""
import json
from threading import Event

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from .scan_events import PHASE_NAMES, read_scan_events
from .scan_history import STATUS_NAMES
from .task_control import TaskCancelled
from .task_progress import TaskProgress


class EventsWorker(QThread):
    loaded = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, job, path, parent):
        super().__init__(parent)
        self.job, self.path, self.cancel_event = job, path, Event()

    def run(self):
        try:
            self.loaded.emit(read_scan_events(self.job, self.path, self.cancel_event))
        except TaskCancelled:
            self.failed.emit('读取已取消')
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)


class ScanEventsDialog(QDialog):
    PAGE_SIZE = 200

    def __init__(self, job, path, parent=None):
        super().__init__(parent)
        self.job, self.path = job, path
        self.worker = self.snapshot = self.pending_result = self.pending_done = None
        self.filtered, self.page = [], 0
        self.setWindowTitle('扫描任务 · 事件时间线')
        self.resize(1020, 760); self.setMinimumSize(800, 620)
        layout = QVBoxLayout(self)
        note = QLabel('按文件顺序查看历史事件。表格站点从 1 开始，原始 JSON 的 station 从 0 开始。\n记录不是当前设备状态，也不替代原图与停稳核对。')
        note.setWordWrap(True); layout.addWidget(note)
        self.path_field = QLineEdit(str(path)); self.path_field.setReadOnly(True)
        self.path_field.setToolTip(str(path)); self.path_field.setCursorPosition(0); layout.addWidget(self.path_field)
        self.status = QLabel('尚未读取'); self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True); self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        row = QHBoxLayout()
        self.filter = QComboBox(); self.filter.addItem('全部事件', '')
        for key, name in PHASE_NAMES.items(): self.filter.addItem(name, key)
        self.reload_button = QPushButton('重新读取'); self.reload_button.clicked.connect(self.reload)
        row.addWidget(self.filter, 1); row.addWidget(self.reload_button); layout.addLayout(row)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(('文件行', '记录时间（含时区）', '站点', '事件'))
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().hide(); self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        layout.addWidget(self.table, 2)
        paging = QHBoxLayout()
        self.previous = QPushButton('上一页'); self.next = QPushButton('下一页'); self.count = QLabel()
        self.previous.clicked.connect(lambda: self.change_page(-1)); self.next.clicked.connect(lambda: self.change_page(1))
        paging.addWidget(self.previous); paging.addWidget(self.count, 1); paging.addWidget(self.next)
        layout.addLayout(paging)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True)
        self.details.setPlaceholderText('选中事件可查看并复制完整 JSON 字段。'); layout.addWidget(self.details, 1)
        self.progress = TaskProgress(); layout.addWidget(self.progress)
        actions = QHBoxLayout()
        self.copy_button = QPushButton('复制选中事件'); self.copy_button.clicked.connect(self.copy_event)
        close = QPushButton('关闭'); close.clicked.connect(self.reject)
        actions.addWidget(self.copy_button); actions.addStretch(); actions.addWidget(close); layout.addLayout(actions)
        self.filter.currentIndexChanged.connect(self.filter_events)
        self.table.itemSelectionChanged.connect(self.select_event)
        self.render_page(); QTimer.singleShot(0, self.reload)

    def reload(self):
        if self.worker is not None or self.pending_done is not None: return
        self.pending_result = None
        self.status.setText('正在读取；下方如有旧列表，仅为上次读取快照。')
        self.worker = worker = EventsWorker(self.job, self.path, self)
        worker.loaded.connect(self.received); worker.failed.connect(self.failed); worker.finished.connect(self.finished)
        self.reload_button.setEnabled(False); self.progress.start(worker.cancel_event)
        self.progress.update_progress(0, 0, '读取执行记录与事件'); worker.start()

    def received(self, result):
        self.pending_result = result

    def failed(self, error):
        self.status.setText('本次未读取成功：' + error + ('。保留上次快照，请重新读取。' if self.snapshot else '。可重新读取。'))

    def finished(self):
        worker, self.worker = self.worker, None
        result, self.pending_result = self.pending_result, None
        self.progress.finish(); worker.deleteLater()
        if self.pending_done is not None:
            super().done(self.pending_done); return
        if worker.cancel_event.is_set(): self.failed('读取已取消')
        elif result is not None:
            self.snapshot = result
            self.status.setText('读取 UTC：' + result['checked_utc'] + ' · 记录状态：' + STATUS_NAMES[result['status']]
                + '\n' + ('记录存在问题：' + (result['error'] or '结束记录缺失') + '；下方仅显示截至问题处可解析的事件，不据此认定执行成功。'
                if result['status'] in ('unfinished', 'invalid') else '历史记录快照；文件之后的变化需重新读取。')
                + ('\n旧记录只绑定计划，未包含任务标识。' if result['identity'] == 'plan_only' else ''))
            self.status.setToolTip('记录 SHA256：' + result['sha256'])
            self.filter_events()
        self.reload_button.setEnabled(True)

    def filter_events(self):
        phase = self.filter.currentData()
        self.filtered = [event for event in (self.snapshot or {}).get('events', [])
            if not phase or (isinstance(event['value'], dict) and event['value'].get('phase') == phase)]
        self.page = 0; self.render_page()

    def change_page(self, delta):
        maximum = max(0, (len(self.filtered) - 1) // self.PAGE_SIZE)
        self.page = max(0, min(maximum, self.page + delta)); self.render_page()

    def render_page(self):
        events = self.filtered[self.page * self.PAGE_SIZE:(self.page + 1) * self.PAGE_SIZE]
        self.table.blockSignals(True); self.table.clearSelection(); self.table.setRowCount(len(events))
        for row, event in enumerate(events):
            value = event['value'] if isinstance(event['value'], dict) else {}
            station = value.get('station'); phase = value.get('phase')
            cells = (event['line'], value.get('utc', '未记录'), station + 1 if type(station) is int else '—',
                     PHASE_NAMES.get(phase, str(phase or '无法识别')) if isinstance(phase, str) else '无法识别')
            for col, text in enumerate(cells):
                item = QTableWidgetItem(str(text)); item.setToolTip(str(text)); self.table.setItem(row, col, item)
        self.table.blockSignals(False)
        total = len(self.filtered)
        self.count.setText(f'筛选 {total:,} 条 · 第 {self.page + 1}/{max(1, (total + self.PAGE_SIZE - 1) // self.PAGE_SIZE)} 页')
        self.previous.setEnabled(self.page > 0); self.next.setEnabled((self.page + 1) * self.PAGE_SIZE < total)
        self.details.clear(); self.copy_button.setEnabled(False)
        if events: self.table.selectRow(0)

    def select_event(self):
        row = self.table.currentRow()
        if row < 0 or not self.table.selectedItems(): return
        event = self.filtered[self.page * self.PAGE_SIZE + row]
        self.details.setPlainText(json.dumps(event['value'], ensure_ascii=False, indent=2))
        self.copy_button.setEnabled(True)

    def copy_event(self):
        if self.copy_button.isEnabled(): QApplication.clipboard().setText(self.details.toPlainText())

    def done(self, result):
        if self.pending_done is not None: return
        self.pending_done = result
        if self.worker is not None:
            self.worker.cancel_event.set(); self.setEnabled(False)
        else: super().done(result)

    def closeEvent(self, event):
        if self.worker is not None: event.ignore(); self.done(QDialog.Rejected)
        else: super().closeEvent(event)

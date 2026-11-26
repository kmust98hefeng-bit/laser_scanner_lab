"""Cancelable file inventory; never repairs or deletes capture evidence."""
import json
from pathlib import Path
from threading import Event
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtWidgets import (QApplication, QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                             QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)
from .session_audit import audit_session
from .task_control import TaskCancelled
from .task_progress import TaskProgress

LABELS = dict(checked='文件核对一致', unlisted='未见完整记录', unknown='记录状态未知', failed='文件异常')


class SessionAuditWorker(QThread):
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)
    progress = pyqtSignal(int, int, str)

    def __init__(self, directory, parent):
        super().__init__(parent)
        self.directory, self.cancel_event = directory, Event()

    def run(self):
        try: result = audit_session(self.directory, self.cancel_event, self.progress.emit)
        except TaskCancelled: self.failed.emit('检查已取消')
        except Exception as exc: self.failed.emit(str(exc) or type(exc).__name__)
        else: self.completed.emit(result)


class SessionAuditDialog(QDialog):
    def __init__(self, directory, parent=None):
        super().__init__(parent)
        self.directory, self.worker, self.result_data, self.pending_done = directory, None, None, None
        self.setWindowTitle('检查会话文件'); self.resize(1120, 780); self.setMinimumSize(900, 680)
        layout = QVBoxLayout(self)
        path = QLineEdit(str(directory)); path.setReadOnly(True); path.setCursorPosition(0); layout.addWidget(path)
        note = QLabel('只读核对清单与 raw 目录的 PNG／JSON。未见完整记录的文件可能来自中断或正在进行的保存；'
                      '不会自动补写清单、导入或删除文件。文件一致不证明图像可解码、同步或测量精度。')
        note.setWordWrap(True); layout.addWidget(note)
        toolbar = QHBoxLayout(); self.filter = QComboBox()
        for label, value in [('全部文件', ''), ('需检查', 'issues'), ('未见完整记录', 'unlisted'), ('文件核对一致', 'checked')]:
            self.filter.addItem(label, value)
        self.search = QLineEdit(); self.search.setPlaceholderText('搜索文件、帧标识、请求编号或原因')
        self.retry = QPushButton('重新检查'); self.retry.clicked.connect(self.start)
        self.copy = QPushButton('复制检查结果'); self.copy.clicked.connect(self.copy_result); self.copy.setEnabled(False)
        for widget in (self.filter, self.search, self.retry, self.copy): toolbar.addWidget(widget)
        layout.addLayout(toolbar)
        self.summary = QLabel(); self.summary.setWordWrap(True); self.summary.setTextFormat(Qt.PlainText); layout.addWidget(self.summary)
        self.table = QTableWidget(0, 4); self.table.setHorizontalHeaderLabels(['状态', '原图文件', '帧标识', '请求编号'])
        self.table.setSelectionBehavior(QTableWidget.SelectRows); self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers); self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents); layout.addWidget(self.table, 1)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True); self.details.setMaximumHeight(210); layout.addWidget(self.details)
        self.progress = TaskProgress(); layout.addWidget(self.progress)
        self.status = QLabel(); self.status.setWordWrap(True); self.status.setTextFormat(Qt.PlainText); layout.addWidget(self.status)
        close = QPushButton('关闭'); close.clicked.connect(self.reject); layout.addWidget(close, alignment=Qt.AlignRight)
        self.filter.currentIndexChanged.connect(self.render); self.search.textChanged.connect(self.render)
        self.table.itemSelectionChanged.connect(self.select_row); self.visible_rows = []; self.start()

    def start(self):
        if self.worker is not None or self.pending_done is not None: return
        self.worker = worker = SessionAuditWorker(self.directory, self)
        worker.completed.connect(self.loaded); worker.failed.connect(self.failed)
        worker.progress.connect(self.progress.update_progress); worker.finished.connect(self.finished_worker)
        self.retry.setEnabled(False); self.copy.setEnabled(False)
        self.status.setText('正在核对文件…' + (' 下方为上次检查结果。' if self.result_data else ''))
        self.progress.start(worker.cancel_event); worker.start()

    def loaded(self, result):
        if self.pending_done is not None: return
        self.result_data = result
        counts = {key: sum(row['status'] == key for row in result['rows']) for key in LABELS}
        self.summary.setText('完整清单记录 ' + str(result['complete_records']) + ' 帧 · ' +
            ' · '.join(LABELS[key] + ' ' + str(value) for key, value in counts.items()) + '\n检查时间 UTC：' + result['checked_utc'])
        notes = []
        if result['manifest_error']: notes.append('清单未能完整读取：' + result['manifest_error'])
        if result['interrupted']: notes.append('清单末行未完整，未将其算作已提交记录。')
        if result['changed']: notes.append('检查期间文件有变化，本次不是稳定快照；请在保存完成后重新检查。')
        self.status.setText('\n'.join(notes) if notes else '本次只读文件检查结束；可筛选问题、选择行查看详情。')
        self.render()

    def failed(self, error):
        if self.pending_done is None:
            self.status.setText(error + ('；保留上次检查结果，本次未完成。' if self.result_data else '；本次未完成。'))

    def render(self, *_):
        if self.result_data is None: return
        query, category = self.search.text().casefold().strip(), self.filter.currentData()
        self.visible_rows = [row for row in self.result_data['rows'] if
            (not category or (row['status'] != 'checked' if category == 'issues' else row['status'] == category))
            and query in ' '.join(str(value) for value in row.values()).casefold()]
        self.table.blockSignals(True); self.table.setRowCount(len(self.visible_rows)); self.details.clear()
        for index, row in enumerate(self.visible_rows):
            for column, value in enumerate((LABELS[row['status']], row['path'], row.get('frame_id') or '未记录', row.get('request_id') or '未记录')):
                item = QTableWidgetItem(Path(str(value)).name if column == 1 else str(value))
                item.setToolTip(str(value)); self.table.setItem(index, column, item)
        self.table.clearSelection(); self.table.blockSignals(False)
        if self.visible_rows: self.table.selectRow(0)

    def select_row(self):
        row = self.table.currentRow()
        if not self.table.selectedItems() or not 0 <= row < len(self.visible_rows): self.details.clear(); return
        record = self.visible_rows[row]
        self.details.setPlainText(LABELS[record['status']] + '：' + record['message'] + '\n\n' +
                                 json.dumps(record, ensure_ascii=False, indent=2))

    def copy_result(self):
        if self.result_data and self.worker is None:
            QApplication.clipboard().setText(json.dumps(self.result_data, ensure_ascii=False, indent=2))

    def finished_worker(self):
        worker, self.worker = self.worker, None; worker.deleteLater(); self.progress.finish()
        if self.pending_done is not None: super().done(self.pending_done)
        else: self.retry.setEnabled(True); self.copy.setEnabled(self.result_data is not None)

    def done(self, result):
        if self.pending_done is not None: return
        if self.worker is not None:
            self.pending_done = result; self.progress.request_cancel(); self.setEnabled(False)
        else: super().done(result)

    def closeEvent(self, event):
        if self.worker is not None: event.ignore(); self.done(QDialog.Rejected)
        else: super().closeEvent(event)

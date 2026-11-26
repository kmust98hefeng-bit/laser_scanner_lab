"""Review proposed reference changes before applying them to the in-memory work."""
from copy import deepcopy
from pathlib import Path
from threading import Event

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QHeaderView,
                             QLabel, QLineEdit, QPlainTextEdit, QPushButton, QTableWidget,
                             QTableWidgetItem, QVBoxLayout)
from .task_control import TaskCancelled
from .task_progress import TaskProgress
from .work_references import STATUS_NAMES, folder_replacements, inspect_references, relocate_references


class ReferenceWorker(QThread):
    completed = pyqtSignal(object, list)
    failed = pyqtSignal(str)
    progress = pyqtSignal(int, int, str)

    def __init__(self, document, proposals, apply, parent):
        super().__init__(parent)
        self.document, self.proposals, self.apply = deepcopy(document), dict(proposals), apply
        self.cancel_event = Event()

    def run(self):
        try:
            if self.apply:
                data, rows = relocate_references(self.document, self.proposals,
                    cancel_event=self.cancel_event, on_progress=self.progress.emit)
            else:
                data = None
                rows = inspect_references(self.document, self.proposals,
                    cancel_event=self.cancel_event, on_progress=self.progress.emit)
            self.completed.emit(data, rows)
        except TaskCancelled:
            self.failed.emit('核对已取消，未应用路径修改。')
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)


class WorkReferencesDialog(QDialog):
    def __init__(self, document, parent=None):
        super().__init__(parent)
        self.document, self.result_document = deepcopy(document), None
        self.proposals, self.rows = {}, []
        self.worker = None; self.pending_done = None; self.reviewed = False
        self.setWindowTitle('工作方案 · 引用文件'); self.resize(1100, 740); self.setMinimumSize(850, 600)
        layout = QVBoxLayout(self)
        note = QLabel('检查方案直接引用的文件。图像与采集元数据核对 SHA256；未绑定哈希的报告和清单只核对可读取。\n'
                      '重新定位仅修改当前工作中的引用；不移动原文件，也不修改报告内部路径。应用后请保存工作方案。')
        note.setWordWrap(True); layout.addWidget(note)
        self.summary = QLabel('正在核对…'); self.summary.setWordWrap(True); self.summary.setTextFormat(Qt.PlainText)
        layout.addWidget(self.summary)
        row = QHBoxLayout()
        self.search = QLineEdit(); self.search.setPlaceholderText('搜索原路径、候选路径或状态')
        self.search.textChanged.connect(self.filter_rows); row.addWidget(self.search)
        self.refresh_button = QPushButton('重新核对'); self.refresh_button.clicked.connect(lambda: self.launch())
        row.addWidget(self.refresh_button); layout.addLayout(row)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(('原引用', '候选路径', '引用数', '核对结果'))
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setWordWrap(False); self.table.setTextElideMode(Qt.ElideMiddle)
        self.table.verticalHeader().hide(); self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(self.show_details)
        layout.addWidget(self.table, 1)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True); self.details.setMaximumHeight(150)
        layout.addWidget(self.details)
        actions = QHBoxLayout()
        self.locate_button = QPushButton('重新定位所选文件…'); self.locate_button.clicked.connect(self.choose_file)
        self.folder_button = QPushButton('替换目录前缀…'); self.folder_button.clicked.connect(self.choose_folder)
        self.undo_button = QPushButton('撤销所选修改'); self.undo_button.clicked.connect(self.undo_selected)
        for control in (self.locate_button, self.folder_button, self.undo_button): actions.addWidget(control)
        actions.addStretch(); layout.addLayout(actions)
        self.progress = TaskProgress(); layout.addWidget(self.progress)
        footer = QHBoxLayout(); footer.addStretch()
        self.apply_button = QPushButton('应用可用引用'); self.apply_button.clicked.connect(self.apply_changes)
        self.close_button = QPushButton('取消'); self.close_button.clicked.connect(self.reject)
        footer.addWidget(self.apply_button); footer.addWidget(self.close_button); layout.addLayout(footer)
        self.launch()

    def refresh(self):
        idle = self.worker is None and self.pending_done is None
        selected = self.table.currentRow() >= 0
        for control in (self.refresh_button, self.folder_button): control.setEnabled(idle)
        self.locate_button.setEnabled(idle and selected)
        self.undo_button.setEnabled(idle and selected)
        count = sum(item['eligible'] for item in self.rows) if self.reviewed else 0
        self.apply_button.setEnabled(idle and count > 0)
        self.apply_button.setText(f'应用可用引用（{count}）')

    def launch(self, apply=False):
        if self.worker is not None or self.pending_done is not None: return
        proposals = {item['path']: item['candidate'] for item in self.rows if item['eligible']} if apply else self.proposals
        self.reviewed = False
        self.worker = ReferenceWorker(self.document, proposals, apply, self)
        self.progress.start(self.worker.cancel_event)
        self.worker.progress.connect(self.progress.update_progress)
        self.worker.completed.connect(self.loaded); self.worker.failed.connect(self.failed)
        self.worker.finished.connect(self.finished)
        self.refresh(); self.worker.start()

    def loaded(self, document, rows):
        if self.pending_done is not None: return
        self.rows = rows; self.reviewed = True
        self.result_document = document
        self.table.setRowCount(len(rows))
        for index, item in enumerate(rows):
            values = (item['path'], item['candidate'] if item['changed'] else '—', str(item['uses']), STATUS_NAMES[item['status']])
            for column, value in enumerate(values):
                cell = QTableWidgetItem(value); cell.setToolTip(value); self.table.setItem(index, column, cell)
        ready = sum(item['eligible'] for item in rows)
        missing = sum(item['status'] not in ('verified', 'present') for item in rows)
        self.summary.setText(f'直接引用 {len(rows)} 个文件 · 可替换 {ready} 个 · 未通过核对 {missing} 个\n'
                             '仅应用可用引用；未通过项保持原路径。文件存在不等于内容身份或标定正确。')
        self.filter_rows()
        self.show_details()

    def failed(self, error):
        if self.pending_done is None:
            self.summary.setText('未应用修改：' + error)

    def finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater(); self.progress.finish(); self.refresh()
        if self.pending_done is not None: super().done(self.pending_done)
        elif self.result_document is not None: super().done(QDialog.Accepted)

    def filter_rows(self):
        query = self.search.text().casefold()
        for index, item in enumerate(self.rows):
            self.table.setRowHidden(index, query not in (item['path'] + item['candidate'] + STATUS_NAMES[item['status']]).casefold())
        current = self.table.currentRow()
        if current < 0 or self.table.isRowHidden(current):
            visible = next((index for index in range(len(self.rows)) if not self.table.isRowHidden(index)), -1)
            if visible >= 0: self.table.selectRow(visible)
            else:
                self.table.clearSelection(); self.table.setCurrentCell(-1, -1)
        self.show_details()

    def show_details(self):
        index = self.table.currentRow()
        if 0 <= index < len(self.rows):
            item = self.rows[index]
            self.details.setPlainText('用途：' + '；'.join(item['labels']) + '\n原引用：' + item['path']
                + '\n候选：' + item['candidate'] + '\n' + item['detail']
                + ('\n预期 SHA256：' + ', '.join(item['hashes']) if item['hashes'] else ''))
        else: self.details.clear()
        self.refresh()

    def propose(self, changes):
        if self.worker is not None: return
        self.proposals.update(changes); self.launch()

    def choose_file(self):
        index = self.table.currentRow()
        if index < 0: return
        item = self.rows[index]
        path, _ = QFileDialog.getOpenFileName(self, '重新定位引用文件', item['candidate'], '所有文件 (*)')
        if path: self.propose({item['path']: path})

    def choose_folder(self):
        index = self.table.currentRow()
        previous = str(Path(self.rows[index]['path']).parent) if index >= 0 else ''
        # A missing old directory can still be typed; no filesystem browse is required for it.
        from PyQt5.QtWidgets import QInputDialog
        old, ok = QInputDialog.getText(self, '替换目录前缀', '旧目录（可以已经不存在）：', text=previous)
        if not ok or not old.strip(): return
        new = QFileDialog.getExistingDirectory(self, '选择新目录')
        if not new: return
        try: self.propose(folder_replacements(self.document, old, new))
        except (OSError, ValueError) as exc: self.summary.setText(str(exc))

    def undo_selected(self):
        index = self.table.currentRow()
        if index >= 0:
            self.proposals.pop(self.rows[index]['path'], None); self.launch()

    def apply_changes(self):
        if self.apply_button.isEnabled(): self.launch(apply=True)

    def done(self, result):
        if self.worker is not None:
            self.pending_done = result; self.worker.cancel_event.set(); self.setEnabled(False)
        else: super().done(result)

    def closeEvent(self, event):
        if self.worker is not None:
            event.ignore(); self.done(QDialog.Rejected)
        else: super().closeEvent(event)

"""Cancelable session browser with generation-bound asynchronous image loading."""
from pathlib import Path
from threading import Event

from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtWidgets import (QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                             QPlainTextEdit, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from .session_review import read_session, read_session_image, record_description
from .stripe_view import StripeView
from .task_control import TaskCancelled


class SessionReadWorker(QThread):
    loaded = pyqtSignal(int, str, dict)
    failed = pyqtSignal(int, str, str)

    def __init__(self, directory, kind, record, generation, parent=None):
        super().__init__(parent)
        self.directory, self.kind, self.record, self.generation = directory, kind, record, generation
        self.cancel_event = Event()

    def run(self):
        try:
            if self.kind == 'index':
                result = read_session(self.directory, cancel_event=self.cancel_event)
            else:
                result = read_session_image(self.directory, self.record, cancel_event=self.cancel_event)
        except TaskCancelled:
            return
        except Exception as exc:
            self.failed.emit(self.generation, self.kind, str(exc) or type(exc).__name__)
        else:
            self.loaded.emit(self.generation, self.kind, result)


class SessionReviewDialog(QDialog):
    def __init__(self, directory, parent=None, *, allow_selection=False):
        super().__init__(parent)
        self.directory = Path(directory).resolve()
        self.records = []
        self.worker = self.pending = self.pending_done = None
        self.generation = 0
        self.index_loading = False
        self.allow_selection = allow_selection
        self.selected_records = []
        self.transfer_mode = None
        self.setWindowTitle('选择会话原图 · 内参数据集' if allow_selection else '采集会话 · 原图浏览')
        self.resize(1180, 820); self.setMinimumSize(900, 680)
        layout = QVBoxLayout(self)
        source = QLineEdit(str(self.directory)); source.setReadOnly(True); source.setCursorPosition(0)
        source.setToolTip(str(self.directory)); source.setAccessibleName('浏览的会话目录')
        layout.addWidget(source)
        toolbar = QHBoxLayout()
        self.search = QLineEdit(); self.search.setPlaceholderText('搜索帧标识、保存时间或原图名称')
        self.search.textChanged.connect(self.filter_rows)
        toolbar.addWidget(self.search, 1)
        self.refresh_button = QPushButton('刷新会话'); self.refresh_button.clicked.connect(self.refresh)
        toolbar.addWidget(self.refresh_button)
        layout.addLayout(toolbar)
        self.summary = QLabel(); self.summary.setWordWrap(True); self.summary.setTextFormat(Qt.PlainText)
        layout.addWidget(self.summary)
        splitter = QSplitter()
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(('序号', '保存时间 UTC', '原图核对'))
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True); self.table.verticalHeader().hide()
        self.table.setMinimumWidth(340)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(self.select_image)
        if allow_selection:
            self.table.setMinimumWidth(440)
            self.table.setColumnCount(4)
            self.table.setHorizontalHeaderLabels(('序号', '保存时间 UTC', '原图核对', '选用'))
            self.table.itemChanged.connect(self.update_picks)
        splitter.addWidget(self.table)
        right = QWidget(); box = QVBoxLayout(right); box.setContentsMargins(0, 0, 0, 0)
        self.view = StripeView(); self.view.show_overlay(False); box.addWidget(self.view, 1)
        controls = QHBoxLayout()
        self.previous = QPushButton('上一帧'); self.previous.clicked.connect(lambda: self.step(-1))
        self.next = QPushButton('下一帧'); self.next.clicked.connect(lambda: self.step(1))
        fit = QPushButton('适配窗口'); fit.clicked.connect(self.view.fit)
        actual = QPushButton('100%'); actual.clicked.connect(self.view.actual_size)
        for control in (self.previous, self.next, fit, actual): controls.addWidget(control)
        box.addLayout(controls)
        self.metadata = QPlainTextEdit(); self.metadata.setReadOnly(True)
        self.metadata.setMaximumHeight(190); self.metadata.setAccessibleName('所选帧的采集记录')
        box.addWidget(self.metadata); splitter.addWidget(right); splitter.setSizes([450, 700] if allow_selection else [350, 800])
        layout.addWidget(splitter, 1)
        self.status = QLabel(); self.status.setWordWrap(True); self.status.setTextFormat(Qt.PlainText)
        layout.addWidget(self.status)
        if allow_selection:
            pick_row = QHBoxLayout()
            self.pick_visible_button = QPushButton('勾选筛选结果')
            self.pick_visible_button.clicked.connect(self.pick_visible)
            self.clear_picks_button = QPushButton('清除勾选')
            self.clear_picks_button.clicked.connect(self.clear_picks)
            self.pick_summary = QLabel('已勾选 0 帧')
            for widget in (self.pick_visible_button, self.clear_picks_button, self.pick_summary):
                pick_row.addWidget(widget)
            pick_row.addStretch(); layout.addLayout(pick_row)
            transfer_row = QHBoxLayout()
            self.append_button = QPushButton('加入内参数据集')
            self.replace_button = QPushButton('替换内参数据集')
            self.append_button.clicked.connect(lambda: self.transfer('append'))
            self.replace_button.clicked.connect(lambda: self.transfer('replace'))
            transfer_row.addWidget(self.append_button); transfer_row.addWidget(self.replace_button)
            layout.addLayout(transfer_row)
            notice = QLabel('仅使用勾选帧，隐藏的勾选也保留。后台核对原图及采集身份，任一失败或取消均不修改数据集。刷新会清除勾选。')
            notice.setWordWrap(True); layout.addWidget(notice)
        close = QPushButton('关闭'); close.clicked.connect(self.reject)
        layout.addWidget(close, alignment=Qt.AlignRight)
        self.refresh()

    def picked_indices(self):
        return [row for row in range(self.table.rowCount())
                if self.table.item(row, 3) and self.table.item(row, 3).checkState() == Qt.Checked]

    def update_picks(self):
        if not self.allow_selection:
            return
        picked = self.picked_indices()
        hidden = sum(self.table.isRowHidden(row) for row in picked)
        self.pick_summary.setText(f'已勾选 {len(picked)} 帧 · 其中隐藏 {hidden} 帧')
        ready = bool(picked) and not self.index_loading and self.pending_done is None
        self.append_button.setEnabled(ready); self.replace_button.setEnabled(ready)
        self.pick_visible_button.setEnabled(not self.index_loading and bool(self.records))
        self.clear_picks_button.setEnabled(bool(picked))

    def pick_visible(self):
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            if not self.table.isRowHidden(row): self.table.item(row, 3).setCheckState(Qt.Checked)
        self.table.blockSignals(False); self.update_picks()

    def clear_picks(self):
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()): self.table.item(row, 3).setCheckState(Qt.Unchecked)
        self.table.blockSignals(False); self.update_picks()

    def transfer(self, mode):
        if not self.allow_selection or self.index_loading or self.pending_done is not None:
            return
        from copy import deepcopy
        self.selected_records = deepcopy([self.records[row] for row in self.picked_indices()])
        if not self.selected_records:
            return
        self.transfer_mode = mode
        self.accept()

    def invalidate(self):
        self.generation += 1
        self.pending = None
        self.view.clear()
        if self.worker:
            self.worker.cancel_event.set()

    def refresh(self):
        self.invalidate()
        self.index_loading = True
        self.records = []
        self.table.setRowCount(0); self.metadata.clear()
        self.summary.setText('正在读取会话清单快照…')
        self.status.setText('原图将在选中后逐帧核对；刷新不会连接设备。')
        self.pending = ('index', None, self.generation)
        self.update_picks()
        self.update_navigation(); self.start_pending()

    def selected_index(self):
        row = self.table.currentRow()
        return row if self.table.selectedItems() and row >= 0 and not self.table.isRowHidden(row) else None

    def filter_rows(self):
        if self.index_loading:
            return
        query = self.search.text().strip().casefold()
        first = None
        for index, record in enumerate(self.records):
            visible = query in ' '.join(str(record.get(k, '')) for k in ('frame_id', 'saved_utc', 'image_path')).casefold()
            self.table.setRowHidden(index, not visible)
            if visible and first is None: first = index
        if first is None:
            self.table.clearSelection(); self.invalidate(); self.metadata.clear()
            self.status.setText('没有符合筛选条件的完整记录。')
        elif self.selected_index() is None:
            self.table.selectRow(first)
        self.update_navigation()
        self.update_picks()

    def update_navigation(self):
        index = self.selected_index()
        visible = [row for row in range(self.table.rowCount()) if not self.table.isRowHidden(row)]
        self.previous.setEnabled(index is not None and bool(visible) and index != visible[0])
        self.next.setEnabled(index is not None and bool(visible) and index != visible[-1])

    def step(self, offset):
        visible = [row for row in range(self.table.rowCount()) if not self.table.isRowHidden(row)]
        index = self.selected_index()
        if index in visible and 0 <= visible.index(index) + offset < len(visible):
            self.table.selectRow(visible[visible.index(index) + offset])

    def select_image(self):
        index = self.selected_index()
        if index is None:
            self.invalidate(); self.metadata.clear(); self.update_navigation()
            self.status.setText('请选择一帧完整记录。')
            return
        self.invalidate()
        record = self.records[index]
        self.metadata.setPlainText(record_description(record))
        self.status.setText('正在核对原图哈希并读取图像…')
        self.pending = ('image', record, self.generation)
        self.update_navigation(); self.start_pending()

    def start_pending(self):
        if self.worker or self.pending is None or self.pending_done is not None:
            return
        kind, record, generation = self.pending; self.pending = None
        self.worker = worker = SessionReadWorker(self.directory, kind, record, generation, self)
        worker.loaded.connect(self.loaded); worker.failed.connect(self.failed)
        worker.finished.connect(self.finished_read)
        worker.start()

    def loaded(self, generation, kind, payload):
        if generation != self.generation or self.pending_done is not None:
            return
        if kind == 'index':
            self.index_loading = False
            self.records = payload['records']
            self.table.blockSignals(True)
            self.table.setRowCount(len(self.records))
            for index, record in enumerate(self.records):
                for column, value in enumerate((str(index + 1), str(record.get('saved_utc', '未知'))[:19].replace('T', ' '), '未核对')):
                    item = QTableWidgetItem(value); item.setToolTip(record['image_path'] + '\n' + record['frame_id'])
                    self.table.setItem(index, column, item)
                if self.allow_selection:
                    pick = QTableWidgetItem('')
                    pick.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    pick.setCheckState(Qt.Unchecked); self.table.setItem(index, 3, pick)
            self.table.blockSignals(False)
            self.summary.setText(f'完整记录 {len(self.records)} 帧 · 原图与采集记录只读'
                                 + (' · 末行未完整，可能仍在写入；本次不载入末行。' if payload['interrupted'] else ''))
            self.filter_rows()
        else:
            gray = payload['gray']; statistics = payload['statistics']
            self.view.set_frame(gray, {'roi': [0, 0, gray.shape[1], gray.shape[0]]}, [])
            self.table.item(self.selected_index(), 2).setText('已核对')
            self.status.setText(f'原图哈希一致 · 全图灰度均值 {statistics["mean"]:.1f} · '
                                f'饱和像素 {statistics["saturated_pct"]:.2f}% · 滚轮缩放，拖动平移。')

    def failed(self, generation, kind, error):
        if generation != self.generation or self.pending_done is not None:
            return
        if kind == 'image' and self.selected_index() is not None:
            self.table.item(self.selected_index(), 2).setText('无法读取')
        else:
            self.index_loading = False
            self.summary.setText('会话清单未载入，原文件未修改。')
        self.status.setText(('原图未载入：' if kind == 'image' else '读取失败：') + error)

    def finished_read(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        if self.pending_done is not None:
            super().done(self.pending_done)
        else:
            self.start_pending()

    def done(self, result):
        self.invalidate()
        if self.worker:
            self.pending_done = result
            self.setEnabled(False)
        else:
            super().done(result)

    def closeEvent(self, event):
        if self.worker:
            event.ignore(); self.done(QDialog.Rejected)
        else:
            super().closeEvent(event)

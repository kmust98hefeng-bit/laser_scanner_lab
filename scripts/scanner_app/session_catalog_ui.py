"""Background session refresh with one active scan and coalesced refresh requests."""
from pathlib import Path
from threading import Event

from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtWidgets import QTableWidgetItem

from .session_catalog import list_sessions
from .task_control import TaskCancelled


class SessionCatalogWorker(QThread):
    loaded = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(self, root, parent=None, *, cache=None):
        super().__init__(parent)
        self.root = Path(root).resolve()
        self.cancel_event = Event()
        self.cache = cache if cache is not None else {}

    def run(self):
        try:
            result = list_sessions(self.root, cancel_event=self.cancel_event, cache=self.cache)
        except TaskCancelled:
            return
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)
        else:
            self.loaded.emit(result)


class SessionCatalogController:
    def __init__(self, window):
        self.window = window
        self.worker = None
        self.pending = False
        self.cache = {}

    def refresh(self):
        w = self.window
        if w.closing:
            return
        if self.worker is not None:
            self.pending = True
            return
        worker = SessionCatalogWorker(w.sessions.root, w, cache=self.cache)
        self.worker = worker
        w.session_catalog_status.setText('正在后台刷新采集记录…')
        worker.loaded.connect(self.loaded)
        worker.failed.connect(self.failed)
        worker.finished.connect(self.finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def loaded(self, items):
        w = self.window
        if w.closing or self.worker.root != Path(w.sessions.root).resolve():
            return
        previous = w.selected_session()
        directory = previous['directory'] if previous else None
        w.session_items = items
        self.render(directory)

    def render(self, directory=None):
        w = self.window
        previous = w.selected_session()
        directory = directory or (previous['directory'] if previous else None)
        query = w.session_search.text().strip().casefold()
        source = w.session_source.currentData()
        items = [item for item in w.session_items
                 if (not source or item['source'] == source)
                 and (not query or query in ' '.join(str(item.get(k, '')) for k in
                                                   ('session_id', 'title', 'directory', 'created_utc')).casefold())]
        w.session_table.setSortingEnabled(False)
        w.session_table.clearContents()
        w.session_table.setRowCount(len(items))
        selected = None
        for row, item in enumerate(items):
            state = ('需检查' if item.get('catalog_error') else '末行未完整' if item['manifest_interrupted'] else '正常')
            values = [item['session_id'], item['created_utc'][:19].replace('T', ' ') or '未知', item['frames'],
                      {'demo': '演示', 'hardware': '硬件'}.get(item['source'], '未知'), state]
            for column, value in enumerate(values):
                cell = QTableWidgetItem()
                cell.setData(Qt.DisplayRole, value)
                cell.setData(Qt.UserRole, item['directory'])
                cell.setToolTip(item['directory'] + '\n' + (item.get('catalog_error') or
                    ('清单末行尚未完整，可能仍在写入；仅统计完整记录。' if item['manifest_interrupted']
                     else '帧数来自完整清单记录；此处未校验原图内容。')))
                w.session_table.setItem(row, column, cell)
            if item['directory'] == directory:
                selected = row
        if selected is not None:
            w.session_table.selectRow(selected)
        else:
            w.session_table.clearSelection()
            w.session_table.setCurrentCell(-1, -1)
        w.session_table.setSortingEnabled(True)
        errors = sum(bool(item.get('catalog_error') or item['manifest_interrupted']) for item in w.session_items)
        w.session_catalog_status.setText(f'显示 {len(items)} / {len(w.session_items)} 个会话 · {errors} 个需检查 · 帧数不代表原图校验通过')
        w.show_session_detail()

    def failed(self, message):
        if not self.window.closing:
            self.window.session_catalog_status.setText('刷新失败，保留已有列表：' + message)

    def finished(self):
        self.worker = None
        if self.pending:
            self.pending = False
            self.refresh()

    def close(self):
        self.pending = False
        if self.worker:
            self.worker.cancel_event.set()

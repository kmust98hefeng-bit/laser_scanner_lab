"""Searchable paged scan task library; opening delegates to full station verification."""
import json
from datetime import datetime
from pathlib import Path
from threading import Event
from PyQt5.QtCore import QThread, Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (QAbstractItemView,QApplication,QComboBox,QDialog,QFileDialog,QHBoxLayout,
    QHeaderView,QLabel,QLineEdit,QPlainTextEdit,QPushButton,QSpinBox,QTableWidget,QTableWidgetItem,QVBoxLayout)
from .scan_catalog import list_scan_jobs
from .task_control import TaskCancelled
from .task_progress import TaskProgress


def local_time(value):
    try:return datetime.fromisoformat(value).astimezone().strftime('%Y-%m-%d %H:%M:%S')
    except (ValueError,TypeError,OverflowError,OSError):return '未记录'


class CatalogWorker(QThread):
    progress=pyqtSignal(int,int,str)

    def __init__(self,root,parent):
        super().__init__(parent);self.root=root;self.cancel_event=Event();self.value=None;self.error=None

    def run(self):
        try:self.value=list_scan_jobs(self.root,cancel_event=self.cancel_event,progress=self.progress.emit)
        except TaskCancelled:pass
        except Exception as exc:self.error=str(exc) or type(exc).__name__


class ScanCatalogDialog(QDialog):
    PAGE_SIZE=200

    def __init__(self,root,source,parent=None):
        super().__init__(parent);self.root=Path(root);self.source=source
        self.worker=self.snapshot=self.pending_done=self.selected_task=None
        self.rows=[];self.filtered=[]
        self.setWindowTitle('扫描任务库');self.resize(1100,760);self.setMinimumSize(840,620)
        if parent:self.setStyleSheet(parent.window().styleSheet());self.setPalette(parent.window().palette())
        layout=QVBoxLayout(self)
        note=QLabel('目录只读取任务头，不核对原图、执行记录或当前设备状态。选择并打开后会完整核对已保存站点，不会启动扫描。')
        note.setWordWrap(True);note.setTextFormat(Qt.PlainText);layout.addWidget(note)
        roots=QHBoxLayout();self.root_field=QLineEdit(str(self.root));self.root_field.setReadOnly(True)
        self.root_field.setAccessibleName('扫描任务父目录')
        self.choose_button=QPushButton('选择父目录…');self.choose_button.clicked.connect(self.choose_root)
        self.refresh_button=QPushButton('刷新目录');self.refresh_button.clicked.connect(self.refresh)
        roots.addWidget(self.root_field,1);roots.addWidget(self.choose_button);roots.addWidget(self.refresh_button);layout.addLayout(roots)
        filters=QHBoxLayout();self.search=QLineEdit();self.search.setPlaceholderText('查找任务名称、标识、相机或目录');self.search.setClearButtonEnabled(True)
        self.filter=QComboBox()
        for name,value in (('当前窗口来源',source),('全部来源','all'),('演示任务','demo'),('硬件任务','hardware'),('需检查的任务','invalid')):
            self.filter.addItem(name,value)
        self.search.textChanged.connect(self.filter_rows);self.filter.currentIndexChanged.connect(self.filter_rows)
        filters.addWidget(self.search,1);filters.addWidget(self.filter);layout.addLayout(filters)
        pages=QHBoxLayout();self.count_label=QLabel('尚未读取目录');pages.addWidget(self.count_label,1)
        self.previous_button=QPushButton('上一页');self.next_button=QPushButton('下一页')
        self.page=QSpinBox();self.page.setPrefix('第 ');self.page.setSuffix(' 页');self.page.setKeyboardTracking(False);self.page.setRange(1,1)
        self.previous_button.clicked.connect(lambda:self.page.setValue(self.page.value()-1))
        self.next_button.clicked.connect(lambda:self.page.setValue(self.page.value()+1));self.page.valueChanged.connect(self.render_rows)
        for control in (self.previous_button,self.page,self.next_button):pages.addWidget(control)
        layout.addLayout(pages)
        self.table=QTableWidget(0,6);self.table.setHorizontalHeaderLabels(('创建时间（本地）','任务','来源','相机','计划站数','目录检查'))
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows);self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers);self.table.setAlternatingRowColors(True);self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for column,width in enumerate((180,220,80,150,90,110)):self.table.setColumnWidth(column,width)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self.selection_changed);self.table.itemDoubleClicked.connect(self.open_selected)
        layout.addWidget(self.table,1)
        self.details=QPlainTextEdit();self.details.setReadOnly(True);self.details.setMaximumHeight(130)
        layout.addWidget(self.details)
        self.status=QLabel('');self.status.setWordWrap(True);self.status.setTextFormat(Qt.PlainText);layout.addWidget(self.status)
        self.progress=TaskProgress();layout.addWidget(self.progress)
        actions=QHBoxLayout();self.copy_button=QPushButton('复制目录记录');self.copy_button.clicked.connect(self.copy_selected)
        self.folder_button=QPushButton('打开任务目录');self.folder_button.clicked.connect(self.open_folder)
        self.open_button=QPushButton('核对并打开所选任务');self.open_button.clicked.connect(self.open_selected)
        close=QPushButton('关闭');close.clicked.connect(self.reject)
        for button in (self.copy_button,self.folder_button):actions.addWidget(button)
        actions.addStretch();actions.addWidget(self.open_button);actions.addWidget(close);layout.addLayout(actions)
        self.refresh()

    def selected(self):
        row=self.table.currentRow()
        return self.rows[self.table.item(row,0).data(Qt.UserRole)] if row>=0 and self.table.selectedItems() else None

    def refresh_actions(self):
        idle=self.worker is None and self.pending_done is None;row=self.selected()
        for button in (self.choose_button,self.refresh_button):button.setEnabled(idle)
        self.open_button.setEnabled(bool(idle and row and row['valid'] and row['source']==self.source))
        for button in (self.copy_button,self.folder_button):button.setEnabled(bool(row and self.pending_done is None))
        self.previous_button.setEnabled(self.pending_done is None and self.page.value()>1)
        self.next_button.setEnabled(self.pending_done is None and self.page.value()<self.page.maximum())
        for control in (self.table,self.search,self.filter,self.page):control.setEnabled(self.pending_done is None)

    def refresh(self):
        if self.worker is not None or self.pending_done is not None:return
        worker=CatalogWorker(self.root,self);self.worker=worker
        worker.progress.connect(self.progress.update_progress);worker.finished.connect(self.finished)
        self.progress.start(worker.cancel_event);self.status.setText('正在读取目录摘要；期间保留上次列表。')
        self.refresh_actions();worker.start()

    def finished(self):
        worker,self.worker=self.worker,None;self.progress.finish()
        if self.pending_done is not None:
            worker.deleteLater();super().done(self.pending_done);return
        if worker.cancel_event.is_set():self.status.setText('目录读取已取消，保留上次列表；可刷新重试。')
        elif worker.error:self.status.setText('目录未刷新，保留上次列表：'+worker.error[:500]);self.status.setToolTip(worker.error)
        elif worker.value is not None:
            previous=self.selected();identity=previous['path'] if previous else None
            self.table.blockSignals(True);self.table.clearSelection();self.table.blockSignals(False)
            self.snapshot=worker.value;self.rows=self.snapshot['rows'];self.filter_rows(preferred_path=identity)
            self.status.setText(f"读取时间 {local_time(self.snapshot['read_utc'])} · 任务 {len(self.rows)} 个 · 跳过链接目录 {self.snapshot['skipped_links']} 个；原图尚未核对。")
            self.status.setToolTip(self.snapshot['root'])
        worker.deleteLater();self.refresh_actions()

    def choose_root(self):
        if self.worker is not None or self.pending_done is not None:return
        selected=QFileDialog.getExistingDirectory(self,'选择扫描任务父目录',str(self.root))
        if selected:self.root=Path(selected);self.root_field.setText(str(self.root));self.refresh()

    def filter_rows(self,*args,preferred_path=None):
        row=self.selected();preferred_path=preferred_path or (row['path'] if row else None)
        query=self.search.text().strip().casefold();source=self.filter.currentData()
        self.filtered=[i for i,r in enumerate(self.rows) if query in ' '.join(str(r[k]) for k in ('title','job_id','camera','directory','error')).casefold()
            and (source=='all' or source=='invalid' and not r['valid'] or source not in ('all','invalid') and (r['source']==source or not r['valid']))]
        chosen=next((i for i in self.filtered if self.rows[i]['path']==preferred_path),None)
        self.page.blockSignals(True);self.page.setRange(1,max(1,(len(self.filtered)+self.PAGE_SIZE-1)//self.PAGE_SIZE))
        self.page.setValue(self.filtered.index(chosen)//self.PAGE_SIZE+1 if chosen is not None else 1);self.page.blockSignals(False)
        self.render_rows(selected=chosen)

    def render_rows(self,*args,selected=None):
        start=(self.page.value()-1)*self.PAGE_SIZE;indices=self.filtered[start:start+self.PAGE_SIZE]
        self.table.blockSignals(True);self.table.clearSelection();self.table.setRowCount(len(indices))
        for row,index in enumerate(indices):
            item=self.rows[index];source={'demo':'演示','hardware':'硬件'}.get(item['source'],'未知')
            values=(local_time(item['created_utc']),item['title']+' · '+item['job_id'][:8],source,item['camera'],
                    str(item['stations']) if item['stations'] is not None else '—','任务头有效' if item['valid'] else '需检查')
            for column,value in enumerate(values):
                cell=QTableWidgetItem(value);cell.setData(Qt.UserRole,index);cell.setToolTip(item['created_utc'] if column==0 else item['error'] or item['directory']);self.table.setItem(row,column,cell)
        if indices:self.table.selectRow(indices.index(selected) if selected in indices else 0)
        self.table.blockSignals(False);self.count_label.setText(f'共 {len(self.rows):,} 个任务 · 符合 {len(self.filtered):,} 个 · 每页 200 个')
        self.selection_changed()

    def selection_changed(self):
        row=self.selected()
        if row:
            note='将重新核对原图和任务身份，不启动扫描。' if row['valid'] and row['source']==self.source else (
                '此任务来源与当前窗口不同，请在相应演示／硬件窗口打开。' if row['valid'] else '任务头未通过，不能据此打开或继续扫描。')
            source={'demo':'演示','hardware':'硬件'}.get(row['source'],'未知')
            lines=[note, f"任务：{row['title']}  ·  来源：{source}  ·  相机：{row['camera'] or '未记录'}",
                   f"目录：{row['directory']}"]
            if row['error']:lines.append('检查问题：'+row['error'])
            if row['job_id']:lines.append('任务标识：'+row['job_id'])
            self.details.setPlainText('\n'.join(lines))
        else:self.details.setPlainText('没有符合条件的任务；可更改筛选或选择其他父目录。')
        self.refresh_actions()

    def copy_selected(self):
        row=self.selected()
        if row:QApplication.clipboard().setText(json.dumps(dict(scope='task_headers_only',source_files_verified=False,
            read_utc=self.snapshot['read_utc'] if self.snapshot else None,task=row),ensure_ascii=False,indent=2))

    def open_folder(self):
        row=self.selected()
        if row:QDesktopServices.openUrl(QUrl.fromLocalFile(row['directory']))

    def open_selected(self,*args):
        if not self.open_button.isEnabled():return
        self.selected_task=dict(self.selected());self.accept()

    def done(self,result):
        if self.worker is not None:
            if self.pending_done is None:self.pending_done=result
            self.progress.request_cancel();self.status.setText('正在结束目录读取…');self.refresh_actions();return
        super().done(result)

    def reject(self):self.done(QDialog.Rejected)

    def closeEvent(self,event):
        if self.worker is not None:event.ignore();self.reject()
        else:super().closeEvent(event)

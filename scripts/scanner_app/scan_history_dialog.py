"""Historical attempts and their recorded failures, independent of current telemetry."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QDialog, QHeaderView, QLabel, QPlainTextEdit,
                             QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)
from .scan_history import STATUS_NAMES, history_summary


class ScanHistoryDialog(QDialog):
    def __init__(self, history, parent=None, *, job=None):
        super().__init__(parent)
        self.history = history
        self.job = job
        self.setWindowTitle('扫描任务 · 执行记录'); self.resize(1060, 720); self.setMinimumSize(850, 600)
        layout = QVBoxLayout(self)
        note = QLabel(history_summary(history)); note.setWordWrap(True); note.setTextFormat(Qt.PlainText)
        layout.addWidget(note)
        self.table = QTableWidget(len(history), 5)
        self.table.setHorizontalHeaderLabels(('开始时间 UTC', '从第几站继续', '结束时报告已保存', '最后涉及站点', '执行结果'))
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.verticalHeader().hide(); self.table.setAlternatingRowColors(True)
        for row, item in enumerate(history):
            values = (item['started_utc'][:19].replace('T', ' ') or '未知',
                      str(item['resume_from'] + 1) if item['resume_from'] is not None else '未知',
                      str(item['committed']) if item['committed'] is not None else '未知',
                      str(item['last_station'] + 1) if item['last_station'] is not None else '未知',
                      STATUS_NAMES[item['status']])
            for column, text in enumerate(values):
                cell = QTableWidgetItem(text); cell.setToolTip(text); self.table.setItem(row, column, cell)
        layout.addWidget(self.table, 1)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True); self.details.setMaximumHeight(230)
        layout.addWidget(self.details)
        self.events_button = QPushButton('查看选中执行的事件时间线…')
        self.events_button.setEnabled(job is not None and bool(history))
        self.events_button.clicked.connect(self.show_events)
        layout.addWidget(self.events_button)
        close = QPushButton('关闭'); close.clicked.connect(self.accept); layout.addWidget(close, alignment=Qt.AlignRight)
        self.table.itemSelectionChanged.connect(self.select_row)
        if history: self.table.selectRow(0)

    def select_row(self):
        index = self.table.currentRow()
        if index < 0: return
        item = self.history[index]
        phases = dict(started='开始执行', storage_checked='存储容量检查', positioning='定位', trigger_requested='请求采图',
                      committed='原图已保存', rejected_frame_preserved='未采用图像已保留', finished='执行结束')
        lines = [item['path'], '最后完整事件：' + phases.get(item['last_phase'], '未记录')]
        if item['identity'] == 'plan_only':
            lines.append('旧记录未包含任务标识，仅核对计划，不能据此确认跨任务归属。')
        if item['error']: lines.append('原因：' + item['error'])
        lines.extend('清理异常：' + message for message in item['cleanup_errors'])
        stop = item['stop']
        if stop:
            def state(key):
                value = stop.get(key)
                return '是' if value is True else '否' if value is False else '未记录'
            lines.append(f'结束时停止快照：撤能 {state("disabled")} · 静止 {state("stationary")} · 报警 {stop.get("alarm", "未记录")}')
        else:
            lines.append('未记录停止快照，不能推断已停稳或撤能。')
        lines.append('这些信息仅描述过去的执行；已完成站点由原图清单与哈希重新核对。')
        self.details.setPlainText('\n'.join(lines))

    def show_events(self):
        index = self.table.currentRow()
        if self.job is None or index < 0: return
        from .scan_events_dialog import ScanEventsDialog
        dialog = ScanEventsDialog(self.job, self.history[index]['path'], self)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

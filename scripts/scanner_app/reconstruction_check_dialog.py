"""Operator-readable input check results; does not alter input or cloud data."""
from datetime import datetime
import copy
import json
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog, QHBoxLayout, QHeaderView,
                             QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QTableWidget,
                             QTableWidgetItem, QVBoxLayout)
from .themes import colors_for
from .scan_coverage import coverage_text


class ReconstructionCheckDialog(QDialog):
    page_size = 200

    def __init__(self, report, parent=None, *, current=True):
        super().__init__(parent)
        stripes = report.get('stripe_summary')
        self.setWindowTitle('重建输入与条纹检查' if stripes is not None else '重建输入检查')
        self.resize(1000, 700)
        self.setMinimumSize(780, 560)
        self.report = copy.deepcopy(report)
        self.current = current
        self.filtered, self.visible = [], []
        self.selected_index = None
        self.preview_frame_id = None
        self.setObjectName('reconstructionInputCheck'); self.setAttribute(Qt.WA_StyledBackground, True)
        if parent:
            self.setPalette(parent.window().palette()); self.setStyleSheet(parent.window().styleSheet())
        colors = colors_for(parent or self)
        self.setStyleSheet(self.styleSheet() + '\nQDialog#reconstructionInputCheck {background:' + colors['base'] + '; color:' + colors['text'] + ';}')
        layout = QVBoxLayout(self)
        failures = sum(row['status'] == 'failed' for row in report['checks'])
        timestamp = datetime.fromisoformat(report['created_utc']).strftime('%Y-%m-%d %H:%M:%S UTC')
        source_name = {'demo': '演示数据', 'hardware': '实机记录'}.get(report.get('source'), '来源待确认')
        scope_note = '记录反映检查时的输入状态。生成点云时会重新校验。'
        if stripes is not None:
            scope_note = (f'条纹检测 {stripes["checked_frames"]} 帧 · 未检出 {stripes["zero_stripe_frames"]} 帧\n'
                          '检出率按各帧 ROI 内的剖面统计。三维精度需独立验收。')
        note = QLabel(f'{source_name} · {timestamp} · 已核对 {report["checked_frames"]} 帧 · {failures} 项问题\n'
                      + ('输入选择已改变，这是上一轮记录。\n' if not current else '')
                      + (coverage_text(report['scan_coverage']) + '\n' if report.get('scan_coverage') else '')
                      + scope_note)
        note.setWordWrap(True); note.setTextFormat(Qt.PlainText)
        layout.addWidget(note)
        source = QLineEdit(report['result_path']); source.setReadOnly(True)
        source.setCursorPosition(0); source.setToolTip(report['result_path'])
        source.setAccessibleName('检查记录文件'); layout.addWidget(source)
        self.filter = QComboBox(); self.filter.addItems(('全部检查', '问题项', '未检查项'))
        if stripes is not None:
            self.filter.addItem('条纹检查项 · 低检出率优先')
        filters = QHBoxLayout()
        self.search = QLineEdit(); self.search.setPlaceholderText('搜索文件、帧标识、激光编号或原因')
        filters.addWidget(self.search, 1); filters.addWidget(self.filter); layout.addLayout(filters)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(('类别', '检查项', '状态', '说明'))
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setWordWrap(False)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for column, width in enumerate((90, 170, 90)): self.table.setColumnWidth(column, width)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        layout.addWidget(self.table, 1)
        pagination = QHBoxLayout()
        self.previous = QPushButton('上一页'); self.next = QPushButton('下一页')
        self.page = QSpinBox(); self.page.setPrefix('第 '); self.page.setSuffix(' 页')
        self.count = QLabel()
        for widget in (self.previous, self.page, self.next, self.count): pagination.addWidget(widget)
        pagination.addStretch(); layout.addLayout(pagination)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True)
        self.details.setMaximumHeight(160); self.details.setAccessibleName('检查项详细原因')
        layout.addWidget(self.details)
        actions = QHBoxLayout()
        if stripes is not None:
            self.preview = QPushButton('查看此帧条纹…')
            self.preview.setToolTip('打开所选原图，查看重建条纹并调整检测参数。' if current
                                    else '输入已更换，请重新检查后打开条纹预览。')
            self.preview.clicked.connect(self.open_stripe)
            actions.addWidget(self.preview)
        else:
            self.preview = None
        self.copy = QPushButton('复制筛选结果'); self.copy.clicked.connect(self.copy_filtered)
        actions.addWidget(self.copy); actions.addStretch()
        close = QPushButton('关闭'); close.clicked.connect(self.accept); actions.addWidget(close)
        layout.addLayout(actions)
        self.table.itemSelectionChanged.connect(self.select_row)
        self.filter.currentIndexChanged.connect(self.filter_rows)
        self.search.textChanged.connect(self.filter_rows)
        self.page.valueChanged.connect(self.render_page)
        self.previous.clicked.connect(lambda: self.page.setValue(self.page.value() - 1))
        self.next.clicked.connect(lambda: self.page.setValue(self.page.value() + 1))
        self.filter.blockSignals(True)
        self.filter.setCurrentIndex(1 if failures else 3 if stripes is not None else 0)
        self.filter.blockSignals(False)
        self.filter_rows()

    def select_row(self):
        if self.preview is not None:
            self.preview.setEnabled(False)
        selected = self.table.selectionModel().selectedRows()
        if not selected:
            self.details.clear()
            self.selected_index = None
            return
        index = self.visible[selected[0].row()]
        self.selected_index = index
        row = self.report['checks'][index]
        if self.preview is not None and self.current and row.get('stripe_counts') and row.get('frame_id'):
            self.preview.setEnabled(True)
        lines = [row['name'] + '：' + row['detail']]
        for key, label in (('path', '文件'), ('frame_id', '帧标识'), ('laser_id', '激光'),
                           ('sha256', 'SHA256'), ('diagnostic', '详细原因')):
            if row.get(key):
                lines.append(label + '：' + str(row[key]))
        self.details.setPlainText('\n'.join(lines))

    def open_stripe(self):
        if self.preview is not None and self.preview.isEnabled() and self.selected_index is not None:
            self.preview_frame_id = self.report['checks'][self.selected_index]['frame_id']
            self.accept()

    def filter_rows(self):
        mode = self.filter.currentIndex()
        query = self.search.text().strip().casefold()
        self.filtered = []
        for index, row in enumerate(self.report['checks']):
            show = (mode == 0 or (mode == 1 and row['status'] == 'failed') or
                    (mode == 2 and row['status'] == 'skipped') or (mode == 3 and row['category'] == '条纹'))
            if show and (not query or query in ' '.join(str(row.get(k, '')) for k in
                    ('category', 'name', 'detail', 'path', 'frame_id', 'laser_id', 'diagnostic')).casefold()):
                self.filtered.append(index)
        if mode == 3:
            self.filtered.sort(key=self.stripe_detection_rate)
        selected_page = self.filtered.index(self.selected_index) // self.page_size + 1 if self.selected_index in self.filtered else 1
        self.page.blockSignals(True)
        self.page.setRange(1, max(1, (len(self.filtered) + self.page_size - 1) // self.page_size))
        self.page.setValue(selected_page); self.page.blockSignals(False)
        self.render_page()

    def stripe_detection_rate(self, index):
        counts = self.report['checks'][index].get('stripe_counts')
        return counts['stripe_points'] / counts['profiles'] if counts else float('inf')

    def render_page(self):
        start = (self.page.value() - 1) * self.page_size
        self.visible = self.filtered[start:start + self.page_size]
        retained = self.selected_index
        self.table.blockSignals(True); self.table.clearSelection(); self.table.setRowCount(len(self.visible))
        names = dict(passed='通过', failed='需处理', skipped='未检查')
        for local, index in enumerate(self.visible):
            row = self.report['checks'][index]
            self.table.setVerticalHeaderItem(local, QTableWidgetItem(str(index + 1)))
            for column, value in enumerate((row['category'], row['name'], names[row['status']], row['detail'])):
                item = QTableWidgetItem(value); item.setToolTip(value)
                self.table.setItem(local, column, item)
        self.table.blockSignals(False)
        self.previous.setEnabled(self.page.value() > 1); self.next.setEnabled(self.page.value() < self.page.maximum())
        self.count.setText(f"符合筛选 {len(self.filtered)} / {len(self.report['checks'])} 项 · 本页 {len(self.visible)} 项")
        self.copy.setEnabled(bool(self.filtered))
        if self.visible:
            self.table.selectRow(self.visible.index(retained) if retained in self.visible else 0)
        else:
            self.select_row()

    def copy_filtered(self):
        value = dict(kind='filtered_reconstruction_input_checks', source_report=self.report['result_path'],
                     checked_utc=self.report['created_utc'], input_selection_current=self.current,
                     scope=self.report.get('scope', 'input_integrity_and_compatibility_only'),
                     inputs=self.report.get('inputs', {}), status_filter=self.filter.currentText(),
                     search=self.search.text(), total_checks=len(self.report['checks']),
                     checks=[dict(report_row=index + 1, **self.report['checks'][index]) for index in self.filtered])
        QApplication.clipboard().setText(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))

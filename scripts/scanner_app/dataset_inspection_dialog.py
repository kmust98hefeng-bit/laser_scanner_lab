"""Paged, read-only inspection results with explicit fitting/holdout separation."""
import copy
import json
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QTableWidget,
    QTableWidgetItem, QVBoxLayout)
from .themes import colors_for
from .target_views import planar_constraint_text

STATUS = dict(detected='完整靶标', not_detected='未检出', error='读取／核对失败')
ROLES = dict(fit='求解', holdout='留出')


def setting_text(row, key):
    settings = row.get('capture_settings', {})
    if key in settings.get('invalid_fields', []):
        return '记录无效'
    value = settings.get(key)
    if value is None:
        return '未记录'
    return f'{value / 1000:g} ms' if key == 'exposure_us' else f'{value:g} dB'


class DatasetInspectionDialog(QDialog):
    open_record = pyqtSignal(dict)
    page_size = 200

    def __init__(self, result, *, stale=False, parent=None):
        super().__init__(parent)
        self.result = copy.deepcopy(result)
        self.items = self.result['items']
        self.setWindowTitle('标定数据集检查'); self.resize(1280, 760); self.setMinimumSize(800, 570)
        self.setObjectName('datasetInspection'); self.setAttribute(Qt.WA_StyledBackground, True)
        if parent:
            self.setPalette(parent.window().palette()); self.setStyleSheet(parent.window().styleSheet())
        colors = colors_for(parent or self)
        self.setStyleSheet(self.styleSheet() + '\nQDialog#datasetInspection {background:' + colors['base'] + '; color:' + colors['text'] + ';}')
        layout = QVBoxLayout(self)
        target = self.result['target']
        name = '棋盘格内角点' if target['type'] == 'checkerboard' else '对称圆阵圆心'
        note = QLabel(f"检查时间：{result['checked_utc']} · {name} {target['columns']} × {target['rows']}\n"
                      + ('当前数据集或靶标设置已改变，以下为上次检查记录。\n' if stale else '') + result['note'])
        note.setWordWrap(True); note.setTextFormat(Qt.PlainText); layout.addWidget(note)
        self.summary = QLabel(self.summary_text()); self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.PlainText); layout.addWidget(self.summary)
        if all('feature_regions' in group for group in self.result['groups'].values()):
            maps = QHBoxLayout()
            self.coverage_tables = {}
            for role, label in ROLES.items():
                group = self.result['groups'][role]
                column = QVBoxLayout()
                column.addWidget(QLabel(f'{label} · 特征覆盖'))
                coverage = self.coverage_table(group, label, colors)
                column.addWidget(coverage)
                self.coverage_tables[role] = coverage
                maps.addLayout(column)
            layout.addLayout(maps)
            guide = QLabel('按原图分区。每个视图在有特征的格内各计一次；0 表示该组该区域未检出特征。')
            guide.setWordWrap(True); layout.addWidget(guide)
        filters = QHBoxLayout()
        self.search = QLineEdit(); self.search.setPlaceholderText('搜索文件路径或原因')
        self.role = QComboBox(); self.role.addItem('全部用途', None)
        for key, value in ROLES.items(): self.role.addItem(value, key)
        self.status = QComboBox(); self.status.addItem('全部结果', None)
        for key, value in STATUS.items(): self.status.addItem(value, key)
        self.status.setItemText(self.status.findData('detected'), '完整靶标（无近重复标记）')
        self.status.addItem('近重复', 'near_duplicate')
        filters.addWidget(self.search, 1); filters.addWidget(self.role); filters.addWidget(self.status)
        layout.addLayout(filters)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(['原图', '用途', '检查结果', '曝光读回', '增益读回', '靶标覆盖', '平均灰度', '饱和像素', '说明'])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setWordWrap(False); self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        for col, width in enumerate((190, 70, 130, 100, 90, 90, 90, 90)): self.table.setColumnWidth(col, width)
        layout.addWidget(self.table, 1)
        page_row = QHBoxLayout()
        self.previous = QPushButton('上一页'); self.next = QPushButton('下一页'); self.page = QSpinBox()
        self.page.setPrefix('第 '); self.page.setSuffix(' 页'); self.count = QLabel()
        page_row.addWidget(self.previous); page_row.addWidget(self.page); page_row.addWidget(self.next)
        page_row.addWidget(self.count, 1); layout.addLayout(page_row)
        self.details = QPlainTextEdit(); self.details.setReadOnly(True); self.details.setMaximumHeight(135)
        self.details.setPlaceholderText('选择原图查看完整路径与检测指标。'); layout.addWidget(self.details)
        actions = QHBoxLayout()
        self.preview = QPushButton('查看选中原图'); self.preview.clicked.connect(self.preview_selected)
        self.copy = QPushButton('复制完整检查记录'); self.copy.clicked.connect(self.copy_result)
        close = QPushButton('关闭'); close.clicked.connect(self.accept)
        actions.addWidget(self.preview); actions.addWidget(self.copy); actions.addStretch(); actions.addWidget(close)
        layout.addLayout(actions)
        self.filtered = []; self.visible = []
        self.search.textChanged.connect(self.filter_rows)
        self.role.currentIndexChanged.connect(self.filter_rows); self.status.currentIndexChanged.connect(self.filter_rows)
        self.page.valueChanged.connect(self.render_page)
        self.previous.clicked.connect(lambda: self.page.setValue(self.page.value() - 1))
        self.next.clicked.connect(lambda: self.page.setValue(self.page.value() + 1))
        self.table.itemSelectionChanged.connect(self.show_selected)
        self.filter_rows()

    def summary_text(self):
        lines = [self.result['compatibility']['text']]
        for role, label in ROLES.items():
            group = self.result['groups'][role]
            lines.append(f"{label}：{group['detected_unique']}/{group['unique_images']} 张不同原图检出完整靶标；"
                         f"未检出 {group['not_detected']}，核对失败 {group['errors']}。")
        if 'view_comparison' in self.result:
            fit, holdout = (self.result['groups'][role] for role in ROLES)
            comparison = self.result['view_comparison']
            lines.append(f"靶标视图：求解 {fit['usable_views']} / 至少 {comparison['minimum_fit_views']} 个，"
                         f"留出 {holdout['usable_views']} 个。对应特征最大偏差 ≤ {comparison['maximum_corner_delta_px']:g} px 时计为近重复。")
        geometry = planar_constraint_text(self.result.get('planar_constraints'))
        if geometry:
            lines.append(geometry)
        return '\n'.join(lines)

    @staticmethod
    def coverage_table(group, label, colors):
        table = QTableWidget(3, 3)
        table.setHorizontalHeaderLabels(['左', '中', '右'])
        table.setVerticalHeaderLabels(['上', '中', '下'])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.NoSelection)
        table.setFocusPolicy(Qt.NoFocus)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.horizontalHeader().setFixedHeight(34)
        table.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        table.verticalHeader().setDefaultSectionSize(27)
        table.setFixedHeight(120)
        table.setAccessibleName(f'{label}视图特征覆盖九宫格')
        for y, row in enumerate(group['feature_regions']):
            for x, count in enumerate(row):
                item = QTableWidgetItem(str(count))
                item.setTextAlignment(Qt.AlignCenter)
                item.setBackground(QColor(colors['inset']))
                item.setForeground(QColor(colors['accent' if count else 'muted']))
                item.setToolTip(f'{count} 个计入视图在此区域检出特征')
                table.setItem(y, x, item)
        span = group.get('footprint_range_pct')
        if span is not None:
            table.setToolTip(f'本组单帧靶标覆盖范围 {span[0]:.1f}% 至 {span[1]:.1f}%')
        return table

    @staticmethod
    def status_key(row):
        return 'near_duplicate' if 'near_duplicate_of' in row else row['status']

    def filter_rows(self):
        query, role, status = self.search.text().casefold(), self.role.currentData(), self.status.currentData()
        self.filtered = [i for i, row in enumerate(self.items)
                         if (role is None or row['role'] == role) and (status is None or self.status_key(row) == status)
                         and query in (row['record']['image_path'] + ' ' + row['reason']).casefold()]
        self.page.blockSignals(True); self.page.setRange(1, max(1, (len(self.filtered) + self.page_size - 1) // self.page_size))
        self.page.setValue(1); self.page.blockSignals(False); self.render_page()

    def render_page(self):
        start = (self.page.value() - 1) * self.page_size
        self.visible = self.filtered[start:start + self.page_size]
        self.table.blockSignals(True); self.table.clearSelection(); self.table.setRowCount(len(self.visible))
        for local, index in enumerate(self.visible):
            row = self.items[index]; stats = row.get('statistics', {})
            self.table.setVerticalHeaderItem(local, QTableWidgetItem(str(row['index'] + 1)))
            status = '近重复' if 'near_duplicate_of' in row else STATUS[row['status']]
            values = [Path(row['record']['image_path']).name, ROLES[row['role']], status,
                      setting_text(row, 'exposure_us'), setting_text(row, 'gain_db'),
                      f"{row['coverage_pct']:.1f}%" if row['found'] else '—',
                      f"{stats['mean']:.1f}" if stats else '—',
                      f"{stats['saturated_pct']:.2f}%" if stats else '—', row['reason']]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value); item.setToolTip(row['record']['image_path'] if column == 0 else value)
                self.table.setItem(local, column, item)
        self.table.blockSignals(False); self.details.clear(); self.preview.setEnabled(False)
        self.previous.setEnabled(self.page.value() > 1); self.next.setEnabled(self.page.value() < self.page.maximum())
        self.count.setText(f'符合筛选 {len(self.filtered)} / {len(self.items)} 项 · 本页 {len(self.visible)} 项')

    def selected(self):
        indices = self.table.selectionModel().selectedRows()
        return self.items[self.visible[indices[0].row()]] if indices else None

    def show_selected(self):
        row = self.selected(); self.preview.setEnabled(row is not None)
        if row is None: self.details.clear(); return
        lines = ['原图：' + row['record']['image_path'], row['reason']]
        lines.append('拍摄时读回：曝光 ' + setting_text(row, 'exposure_us') + ' · 增益 ' + setting_text(row, 'gain_db'))
        if row.get('capture_settings', {}).get('source') == 'verified_capture_metadata':
            lines.append('来源：已核对 SHA256 的采集元数据 ' + row['record']['capture_metadata']['path'])
        else:
            lines.append('此检查没有可用的采集参数读回记录，不使用当前相机设置补填。')
        stats = row.get('statistics')
        if stats:
            lines.append(f"整图平均灰度 {stats['mean']:.1f}/255 · 灰度标准差 {stats['std']:.1f} · "
                         f"暗像素（0–4）{stats['dark_pct']:.2f}% · 饱和像素 {stats['saturated_pct']:.2f}%")
            lines.append(f"清晰度指标 {stats['sharpness']:.2f}（拉普拉斯方差，仅用于比较，未设合格阈值）")
        if row.get('center_normalized'):
            x, y = row['center_normalized']
            lines.append(f'靶标中心：图像宽度的 {x * 100:.1f}%、高度的 {y * 100:.1f}%（左上为原点）')
        self.details.setPlainText('\n'.join(lines))

    def preview_selected(self):
        row = self.selected()
        if row is not None:
            self.accept(); self.open_record.emit(copy.deepcopy(row['record']))

    def copy_result(self):
        QApplication.clipboard().setText(json.dumps(self.result, ensure_ascii=False, indent=2, allow_nan=False))

"""Sortable intrinsic calibration report and integrity-checked original-image review."""
from pathlib import Path
from threading import Event

from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout,
                             QHeaderView, QLabel, QLineEdit, QPushButton, QScrollArea, QSizePolicy, QSplitter,
                             QStyledItemDelegate, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from .intrinsics_review import REASONS, ROLES, export_review_csv, read_review_image
from .intrinsics_target_review import TargetReviewView, target_spec, inspect_target
from .target_views import planar_constraint_text
from .task_control import TaskCancelled
from .widgets import WrappingCard


class RmsDelegate(QStyledItemDelegate):
    def displayText(self, value, locale):
        if not isinstance(value, (int, float)):
            return str(value)
        return '—' if value < 0 else f'{value:.6g}'


class ImageWorker(QThread):
    loaded = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)

    def __init__(self, review, index, replacement, generation, parent, *, diagnose=False):
        super().__init__(parent)
        self.review, self.index, self.replacement, self.generation = review, index, replacement, generation
        self.cancel_event = Event()
        self.diagnose = diagnose

    def run(self):
        try:
            value = read_review_image(self.review, self.index, self.replacement, cancel_event=self.cancel_event)
            if self.diagnose:
                value['target_check'] = inspect_target(self.review, self.index, value['gray'], self.cancel_event)
            self.loaded.emit(self.generation, value)
        except TaskCancelled:
            pass
        except Exception as exc:
            self.failed.emit(self.generation, str(exc))


class IntrinsicsReviewDialog(QDialog):
    def __init__(self, review, parent=None):
        super().__init__(parent)
        self.review = review
        self.worker = self.pending = self.pending_done = None
        self.generation = 0
        self.replacements = {}
        self.target_check = None
        try:
            self.spec = target_spec(review['report']); self.spec_error = ''
        except ValueError as exc:
            self.spec = None; self.spec_error = str(exc)
        self.setWindowTitle('相机内参 · 逐图检查')
        self.resize(1180, 800); self.setMinimumSize(900, 650)
        if parent:
            self.setPalette(parent.window().palette()); self.setStyleSheet(parent.window().styleSheet())
        layout = QVBoxLayout(self)
        report, rows = review['report'], review['rows']
        fit = sum(r['role'] == 'fit' and not r['reason'] for r in rows)
        held = sum(r['role'] == 'holdout' and not r['reason'] for r in rows)
        rejected = sum(bool(r['reason']) for r in rows)
        rejection_text = f'未采用 {rejected} 张' if 'rejected_images' in report else '未采用清单未提供'
        note = QLabel(f"求解 {fit} 张 · 留出验证 {held} 张 · {rejection_text}\n"
                      f"相机：{report.get('serial') or '未记录'} · {report['image_size'][0]} × {report['image_size'][1]}\n"
                      '以下为报告原有统计；留出误差包含逐图位姿拟合，不代表独立三维精度。'
                      + ('\n此旧报告未包含留出统计，不能由求解误差推断验证结果。' if not review['has_holdout_statistics'] else ''))
        note.setWordWrap(True); note.setTextFormat(Qt.PlainText); layout.addWidget(note)
        geometry = planar_constraint_text(report.get('planar_constraints'))
        if geometry:
            geometry_note = QLabel(geometry)
            geometry_note.setWordWrap(True); geometry_note.setTextFormat(Qt.PlainText)
            layout.addWidget(geometry_note)
        source = QLineEdit(review['report_path']); source.setReadOnly(True)
        source.setAccessibleName('内参报告来源'); source.setToolTip('SHA256: ' + review['report_sha256'])
        layout.addWidget(source)
        tools = QHBoxLayout()
        self.filter = QComboBox(); self.filter.addItems(('全部图像', '求解', '留出验证', '未采用'))
        self.search = QLineEdit(); self.search.setPlaceholderText('按文件名或路径查找')
        self.export_button = QPushButton('导出全部逐图统计…'); self.export_button.clicked.connect(self.export)
        tools.addWidget(self.filter); tools.addWidget(self.search, 1); tools.addWidget(self.export_button)
        layout.addLayout(tools)
        splitter = QSplitter(); splitter.setHandleWidth(10)
        self.table = QTableWidget(len(rows), 4)
        self.table.setItemDelegateForColumn(2, RmsDelegate(self.table))
        self.table.setHorizontalHeaderLabels(('图像', '用途', 'RMS / px', '状态'))
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True); self.table.verticalHeader().hide()
        self.table.setMinimumWidth(450)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for column, width in enumerate((145, 85, 110, 90)):
            self.table.setColumnWidth(column, width)
        for index, row in enumerate(rows):
            values = (Path(row['path']).name, ROLES[row['role']],
                      row['rms_px'] if row['rms_px'] is not None else -1.,
                      REASONS.get(row['reason'], row['reason']) if row['reason'] else '已评估')
            for column, value in enumerate(values):
                item = QTableWidgetItem(); item.setData(Qt.DisplayRole, value)
                item.setData(Qt.UserRole, index)
                item.setToolTip(row['path'] + '\n' + (REASONS.get(row['reason'], row['reason']) or str(row['rms_px']) + ' px'))
                self.table.setItem(index, column, item)
        self.table.setSortingEnabled(True); self.table.sortItems(2, Qt.DescendingOrder)
        self.table.itemSelectionChanged.connect(self.select_image)
        self.filter.currentIndexChanged.connect(self.filter_rows); self.search.textChanged.connect(self.filter_rows)
        splitter.addWidget(self.table)
        right = QWidget(); right_box = QVBoxLayout(right); right_box.setContentsMargins(0, 0, 0, 0); right_box.setSpacing(6)
        content = WrappingCard(); content.setObjectName(''); box = content.box
        box.setContentsMargins(0, 0, 0, 0); box.setSpacing(6)
        self.description = QLabel('选择图像查看原图'); self.description.setWordWrap(True)
        self.description.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.description.setTextFormat(Qt.PlainText); box.addWidget(self.description)
        self.view = TargetReviewView(); self.view.show_overlay(False); box.addWidget(self.view, 1)
        self.target_status = QLabel('检查使用报告靶标规格，不重新求解内参或改变报告统计。')
        self.target_status.setWordWrap(True); self.target_status.setTextFormat(Qt.PlainText)
        self.target_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.target_status.setTextInteractionFlags(Qt.TextSelectableByMouse); box.addWidget(self.target_status)
        self.review_scroll = QScrollArea(); self.review_scroll.setWidgetResizable(True)
        self.review_scroll.setWidget(content); self.review_scroll.setMinimumWidth(320)
        right_box.addWidget(self.review_scroll, 1)
        target_actions = QHBoxLayout()
        self.inspect_button = QPushButton('检查靶标特征'); self.inspect_button.clicked.connect(lambda: self.select_image(diagnose=True))
        self.inspect_button.setToolTip(self.spec_error or '重新核对原图并检测；OpenCV 检测返回后响应取消，不改变报告统计。')
        self.reload_button = QPushButton('重新读取'); self.reload_button.clicked.connect(self.select_image)
        self.cancel_button = QPushButton('取消'); self.cancel_button.clicked.connect(self.cancel_read)
        target_actions.addWidget(self.inspect_button); target_actions.addWidget(self.reload_button); target_actions.addWidget(self.cancel_button)
        right_box.addLayout(target_actions)
        self.overlay = QCheckBox('显示特征（绿）与首点（橙）'); self.overlay.setChecked(True)
        self.overlay.setToolTip('绿色为当前检测特征，橙色标出检测顺序第一个点，蓝线连接阵列顺序；不代表实体上的唯一编号。')
        self.overlay.toggled.connect(self.view.show_overlay); right_box.addWidget(self.overlay)
        controls = QHBoxLayout()
        self.locate_button = QPushButton('重新定位所选原图…'); self.locate_button.clicked.connect(self.locate)
        fit_button = QPushButton('适配窗口'); fit_button.clicked.connect(self.view.fit)
        actual = QPushButton('100%'); actual.clicked.connect(self.view.actual_size)
        controls.addWidget(self.locate_button); controls.addStretch(); controls.addWidget(fit_button); controls.addWidget(actual)
        right_box.addLayout(controls)
        splitter.addWidget(right); splitter.setSizes([430, 730])
        layout.addWidget(splitter, 1)
        self.status = QLabel(''); self.status.setWordWrap(True); self.status.setTextFormat(Qt.PlainText)
        layout.addWidget(self.status)
        close = QPushButton('关闭'); close.clicked.connect(self.reject); layout.addWidget(close, alignment=Qt.AlignRight)
        self.table.selectRow(0)
        self.refresh_actions()

    def refresh_actions(self):
        idle = self.worker is None and self.pending is None and self.pending_done is None
        selected = self.selected_index() is not None
        self.inspect_button.setEnabled(idle and selected and self.spec is not None)
        self.reload_button.setEnabled(idle and selected)
        self.cancel_button.setEnabled(self.worker is not None and self.pending_done is None)
        self.overlay.setEnabled(self.target_check is not None and self.target_check['found'])

    def cancel_read(self):
        self.invalidate(); self.status.setText('已请求取消，等待当前读取或检测返回。'); self.refresh_actions()

    def selected_index(self):
        row = self.table.currentRow()
        return self.table.item(row, 0).data(Qt.UserRole) if row >= 0 and self.table.selectedItems() and not self.table.isRowHidden(row) else None

    def invalidate(self):
        self.generation += 1; self.pending = None; self.view.clear()
        self.target_check = None
        self.target_status.setText(self.spec_error or '检查使用报告靶标规格；不改写历史 RMS、用途或未采用原因。')
        if self.worker:
            self.worker.cancel_event.set()

    def filter_rows(self):
        first = None
        for index in range(self.table.rowCount()):
            row = self.review['rows'][self.table.item(index, 0).data(Qt.UserRole)]
            visible = (self.search.text().strip().lower() in row['path'].lower()
                       and (self.filter.currentIndex() != 1 or row['role'] == 'fit')
                       and (self.filter.currentIndex() != 2 or row['role'] == 'holdout')
                       and (self.filter.currentIndex() != 3 or bool(row['reason'])))
            self.table.setRowHidden(index, not visible)
            if visible and first is None:
                first = index
        if first is None:
            self.table.clearSelection(); self.invalidate(); self.description.setText('没有符合筛选条件的图像')
            self.status.setText('')
        elif self.selected_index() is None:
            self.table.selectRow(first)
        self.refresh_actions()

    def select_image(self, checked=False, *, diagnose=False):
        if self.pending_done is not None or (diagnose and self.spec is None): return
        index = self.selected_index()
        if index is None:
            return
        self.invalidate()
        row = self.review['rows'][index]
        rms = '未评估' if row['rms_px'] is None else f"{row['rms_px']:.6f} px"
        self.description.setText(f"{Path(row['path']).name} · {ROLES[row['role']]} · 报告 RMS {rms}\n"
                                 + (REASONS.get(row['reason'], row['reason']) if row['reason'] else '统计保留原报告用途，不自动移除高误差图像。'))
        self.description.setToolTip(row['path'])
        self.status.setText('正在核对原图并重新检测靶标；检测返回后响应取消…' if diagnose else '正在核对原图哈希…')
        self.pending = (index, self.replacements.get(index), self.generation, diagnose)
        self.start_pending()
        self.refresh_actions()

    def start_pending(self):
        if self.worker or self.pending is None or self.pending_done is not None:
            return
        index, replacement, generation, diagnose = self.pending; self.pending = None
        self.worker = worker = ImageWorker(self.review, index, replacement, generation, self, diagnose=diagnose)
        worker.loaded.connect(self.loaded); worker.failed.connect(self.failed); worker.finished.connect(self.finished_image)
        worker.start()

    def loaded(self, generation, payload):
        if generation != self.generation or self.pending_done is not None:
            return
        gray = payload['gray']
        self.view.set_frame(gray, {'roi': [0, 0, gray.shape[1], gray.shape[0]]}, [])
        self.view.show_overlay(False)
        self.target_check = payload.get('target_check')
        if self.target_check is not None:
            result = self.target_check
            self.view.set_target(result); self.view.show_overlay(self.overlay.isChecked())
            self.target_status.setText(f'本次检查：{result["name"]} {result["columns"]} × {result["rows"]} · '
                + (f'检出 {len(result["points"])} 个特征，凸包覆盖 {result["coverage_pct"]:.2f}%' if result['found']
                   else '未检出完整靶标。请检查规格、遮挡、清晰度和对比度。')
                + '\n检测 UTC：' + result['checked_utc'] + '\n当前检测器重新检测；报告原有 RMS 和用途不变。')
        self.refresh_actions()
        self.status.setText('原图 SHA256 与报告一致。滚轮缩放、拖动平移；原图及报告未修改。')
        self.status.setToolTip(payload['path'])

    def failed(self, generation, error):
        if generation == self.generation and self.pending_done is None:
            self.status.setText('原图未载入：' + error)

    def finished_image(self):
        worker, self.worker = self.worker, None; worker.deleteLater()
        if self.pending_done is not None:
            super().done(self.pending_done)
        else:
            self.start_pending()
            if worker.cancel_event.is_set() and self.worker is None and self.pending is None:
                self.status.setText('读取或检查已取消；未修改原图、报告或数据集。')
            self.refresh_actions()

    def locate(self):
        index = self.selected_index()
        if index is None:
            return
        filename, _ = QFileDialog.getOpenFileName(self, '定位原图（必须与报告哈希一致）', '', '图像 (*.png *.bmp *.jpg *.jpeg *.tif *.tiff)')
        if filename:
            self.replacements[index] = filename; self.select_image()

    def export(self):
        name, _ = QFileDialog.getSaveFileName(self, '导出全部逐图统计', 'intrinsics_images.csv', 'CSV (*.csv)')
        if name:
            try:
                export_review_csv(self.review, name, protected_paths=self.replacements.values())
            except (OSError, ValueError) as exc:
                self.status.setText('导出失败：' + str(exc))
            else:
                self.status.setText('逐图统计已导出：' + name)

    def done(self, result):
        if self.pending_done is not None: return
        if self.worker:
            self.pending_done = result; self.pending = None; self.generation += 1
            self.worker.cancel_event.set(); self.status.setText('正在结束原图读取…')
            self.setEnabled(False)
        else:
            super().done(result)

    def reject(self):
        self.done(QDialog.Rejected)

    def closeEvent(self, event):
        if self.worker:
            event.ignore(); self.reject()
        else:
            super().closeEvent(event)

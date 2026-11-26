"""Offline reconstruction of independently registered, manually captured frames."""
from pathlib import Path
from copy import deepcopy
from threading import Event
from collections import Counter

import numpy as np
from PyQt5.QtCore import QThread, Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (QApplication, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                             QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from .core import ROOT
from .task_control import TaskCancelled
from .task_progress import TaskProgress
from .widgets import Card, PathPicker
from .rotary_geometry_dialog import RotaryGeometryDialog
from .cloud_view import CloudPreview
from .cloud_io import read_cloud, load_result, read_result_report, read_result_cloud


def sample_ply(path, count, limit=6000):
    return read_cloud(path, count, limit)['points']


class ReconstructionWorker(QThread):
    progress = pyqtSignal(int, int, str)
    cancelled = pyqtSignal()
    completed = pyqtSignal(dict, object)
    failed = pyqtSignal(str)
    saved_unopened = pyqtSignal(str, str)

    def __init__(self, paths, parent=None, *, report_path=None, expected_result=None):
        super().__init__(parent)
        self.paths = paths
        self.report_path = report_path
        self.expected_result = deepcopy(expected_result)
        self.generated_result = None
        self.cancel_event = Event()

    def run(self):
        generated_path = None
        try:
            if self.report_path:
                if self.expected_result:
                    report = read_result_report(self.report_path, expected_result=self.expected_result,
                                                cancel_event=self.cancel_event)
                    report, preview = read_result_cloud(report, cancel_event=self.cancel_event,
                                                       on_progress=self.progress.emit)
                else:
                    report, preview = load_result(self.report_path, cancel_event=self.cancel_event,
                                                   on_progress=self.progress.emit)
                report['viewer_reopened'] = True
                self.completed.emit(report, preview)
                return
            from .reconstruction import run_reconstruction
            report = run_reconstruction(**self.paths, cancel_event=self.cancel_event, on_progress=self.progress.emit)
            generated_path = report['result_path']
            self.generated_result = deepcopy(report)
            report = read_result_report(report['result_path'], expected_result=report,
                                        cancel_event=self.cancel_event)
        except TaskCancelled:
            if generated_path:
                self.saved_unopened.emit(generated_path, '预览读取已取消')
            else:
                self.cancelled.emit()
            return
        except Exception as exc:
            if generated_path:
                self.saved_unopened.emit(generated_path, '已写出报告的核对失败：' + (str(exc) or type(exc).__name__))
            else: self.failed.emit(str(exc) or type(exc).__name__)
            return
        try:
            report, preview = read_result_cloud(report, cancel_event=self.cancel_event,
                                                on_progress=self.progress.emit)
        except TaskCancelled:
            self.saved_unopened.emit(report['result_path'], '预览读取已取消')
            return
        except Exception as exc:
            self.saved_unopened.emit(report['result_path'], '预览读取失败：' + (str(exc) or type(exc).__name__))
            return
        self.completed.emit(report, preview)


class ReconstructionCheckWorker(QThread):
    progress = pyqtSignal(int, int, str)
    cancelled = pyqtSignal()
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, paths, parent=None):
        super().__init__(parent)
        self.paths = paths
        self.cancel_event = Event()

    def run(self):
        from .reconstruction_check import check_reconstruction_inputs
        try:
            result = check_reconstruction_inputs(**self.paths, cancel_event=self.cancel_event,
                                                 on_progress=self.progress.emit)
        except TaskCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)
        else:
            self.completed.emit(result)


class ResultExportWorker(QThread):
    progress = pyqtSignal(int, int, str)
    cancelled = pyqtSignal()
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, arguments, parent=None, *, coordinates=False):
        super().__init__(parent)
        self.arguments = arguments
        self.coordinates = coordinates
        self.cancel_event = Event()

    def run(self):
        from .result_export import export_coordinates, export_result
        try:
            export = export_coordinates if self.coordinates else export_result
            result = export(**self.arguments, cancel_event=self.cancel_event, on_progress=self.progress.emit)
        except TaskCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)
        else:
            self.completed.emit(result)


class ResultImportWorker(QThread):
    progress = pyqtSignal(int, int, str)
    cancelled = pyqtSignal()
    completed = pyqtSignal(dict, object, object)
    failed = pyqtSignal(str)

    def __init__(self, package, output_root, parent=None):
        super().__init__(parent)
        self.package, self.output_root, self.cancel_event = package, output_root, Event()

    def run(self):
        from .result_import import import_result
        try:
            result = import_result(self.package, self.output_root, cancel_event=self.cancel_event,
                                   on_progress=self.progress.emit)
        except TaskCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc) or type(exc).__name__)
        else:
            self.completed.emit(*result)


class ReconstructionPage(QWidget):
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, current_axis=None):
        super().__init__()
        self.current_axis = current_axis
        self.worker = None
        self.result = None
        self.closing = False
        self.expanded_dialog = None
        self.measurement = None
        self.input_check = None
        self.check_current = False
        self.scan_manifest_sha256 = None
        self.laser_expected_sha256 = None
        self.context_generation = 0
        self.context_comparison = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        inputs = Card('输入文件', '每次手动调整工件后，先核对停稳和报警，再采集单激光原图并记录实测位姿。')
        form = QFormLayout()
        self.inputs = {}
        self.pickers = {}
        self.required_inputs = ('manifest_path', 'intrinsics_path', 'geometry_path')
        for key, label, placeholder, folder, filters in (
            ('manifest_path', '采集清单', '原图会话目录中的 manifest.jsonl', ROOT / 'captures',
             '采集清单 (*.jsonl);;所有文件 (*)'),
            ('intrinsics_path', '相机内参', '与采集相机和分辨率匹配的 intrinsics.json', ROOT / 'results',
             '相机内参 (*.json);;所有文件 (*)'),
            ('laser_calibration_path', '光平面报告（可选）', '选择单路标定报告或多路光平面文件', ROOT / 'results',
             '光平面报告 (*.json);;所有文件 (*)'),
            ('geometry_path', '几何文件', '单激光平面标定与逐帧实测刚体位姿 JSON', ROOT / 'configs',
             '几何文件 (*.json);;所有文件 (*)'),
        ):
            picker = PathPicker(label, placeholder, folder, filters, optional=key == 'laser_calibration_path')
            self.pickers[key] = picker
            self.inputs[key] = picker.field
            picker.field.textChanged.connect(self.refresh_buttons)
            picker.field.textChanged.connect(self.invalidate_check)
            form.addRow(label, picker)
        self.manifest_path = self.inputs['manifest_path']
        self.intrinsics_path = self.inputs['intrinsics_path']
        self.laser_calibration_path = self.inputs['laser_calibration_path']
        self.geometry_path = self.inputs['geometry_path']
        self.manifest_path.textChanged.connect(self.clear_scan_manifest_binding)
        self.geometry_path.textChanged.connect(self.update_geometry_hint)
        self.laser_calibration_path.textChanged.connect(self.update_geometry_hint)
        self.laser_calibration_path.textChanged.connect(lambda: self.set_laser_binding(None))
        inputs.box.addLayout(form)

        self.run_button = QPushButton('生成点云')
        self.run_button.setObjectName('primary')
        self.run_button.setCursor(Qt.PointingHandCursor)
        self.run_button.clicked.connect(self.run)
        self.status = QLabel('选择采集清单、内参和几何文件。光平面可由几何文件或独立报告提供。')
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        actions = QHBoxLayout()
        self.laser_bundle_button = QPushButton('组合多路光平面…')
        self.laser_bundle_button.clicked.connect(self.choose_laser_bundle)
        actions.addWidget(self.laser_bundle_button)
        self.geometry_button = QPushButton('设置转台扫描几何')
        self.geometry_button.setToolTip('选择采集清单和光平面报告后，填写旋转轴与逐帧实测台面角度。')
        self.geometry_button.clicked.connect(self.configure_rotary_geometry)
        actions.addWidget(self.geometry_button)
        self.check_button = QPushButton('检查输入')
        self.check_button.clicked.connect(self.check_inputs)
        actions.addWidget(self.check_button)
        actions.addWidget(self.run_button)
        actions.addStretch()
        inputs.box.addLayout(actions)
        stripe_actions = QHBoxLayout()
        self.stripe_setup_button = QPushButton('预览与调整重建条纹…')
        self.stripe_setup_button.clicked.connect(self.configure_stripe)
        stripe_actions.addWidget(self.stripe_setup_button)
        self.check_stripes_button = QPushButton('检查整批条纹')
        self.check_stripes_button.setToolTip('用当前重建参数检查所有原图，列出每帧的检出和剔除数量。')
        self.check_stripes_button.clicked.connect(lambda: self.check_inputs(inspect_stripes=True))
        stripe_actions.addWidget(self.check_stripes_button)
        stripe_actions.addStretch()
        inputs.box.addLayout(stripe_actions)
        inputs.box.addWidget(self.status)
        self.laser_binding_status = QLabel('')
        self.laser_binding_status.setWordWrap(True)
        self.laser_binding_status.setTextFormat(Qt.PlainText)
        self.laser_binding_status.hide()
        inputs.box.addWidget(self.laser_binding_status)
        check_row = QHBoxLayout()
        self.check_summary = QLabel('可先检查输入与全部原图，定位缺失或不匹配的文件。')
        self.check_summary.setWordWrap(True); self.check_summary.setTextFormat(Qt.PlainText)
        check_row.addWidget(self.check_summary, 1)
        self.check_report_button = QPushButton('查看检查清单')
        self.check_report_button.clicked.connect(self.open_input_check)
        check_row.addWidget(self.check_report_button)
        inputs.box.addLayout(check_row)
        self.progress = TaskProgress()
        inputs.box.addWidget(self.progress)
        layout.addWidget(inputs)

        self.output = Card('重建结果')
        self.output_summary = QLabel('生成后可打开 PLY 点云所在目录和逐帧报告。')
        self.output_summary.setWordWrap(True)
        self.output_summary.setTextFormat(Qt.PlainText)
        self.output_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.output.box.addWidget(self.output_summary)
        self.output_path = QLineEdit()
        self.output_path.setReadOnly(True)
        self.output_path.setAccessibleName('重建结果文件')
        self.output_path.hide()
        self.output.box.addWidget(self.output_path)
        self.context_panel = QWidget()
        context_box = QVBoxLayout(self.context_panel); context_box.setContentsMargins(0, 0, 0, 0)
        self.result_context = QLabel()
        self.result_context.setWordWrap(True); self.result_context.setTextFormat(Qt.PlainText)
        self.result_context.setTextInteractionFlags(Qt.TextSelectableByMouse)
        context_box.addWidget(self.result_context)
        context_actions = QHBoxLayout()
        self.compare_inputs_button = QPushButton('核对结果对应输入')
        self.compare_inputs_button.clicked.connect(self.compare_displayed_inputs)
        self.restore_inputs_button = QPushButton('载入报告记录的输入')
        self.restore_inputs_button.setToolTip('核对报告所记文件，全部一致后替换上方输入选择。')
        self.restore_inputs_button.clicked.connect(self.restore_result_inputs)
        self.context_details_button = QPushButton('展开核对详情'); self.context_details_button.setCheckable(True)
        for button in (self.compare_inputs_button, self.restore_inputs_button, self.context_details_button):
            context_actions.addWidget(button)
        context_actions.addStretch(); context_box.addLayout(context_actions)
        self.context_details = QPlainTextEdit(); self.context_details.setReadOnly(True)
        self.context_details.setMaximumHeight(170); self.context_details.hide()
        self.context_details.setAccessibleName('结果与所选输入的内容核对详情')
        self.context_details_button.toggled.connect(self.context_details.setVisible)
        self.context_details_button.toggled.connect(lambda expanded:
            self.context_details_button.setText('收起核对详情' if expanded else '展开核对详情'))
        context_box.addWidget(self.context_details)
        self.output.box.addWidget(self.context_panel)
        self.open_output_button = QPushButton('打开输出目录')
        self.open_report_button = QPushButton('打开逐帧报告')
        self.review_frames_button = QPushButton('检查原图与条纹')
        self.review_frames_button.clicked.connect(self.review_frames)
        self.open_output_button.clicked.connect(self.open_output)
        self.open_report_button.clicked.connect(self.open_report)
        output_actions = QHBoxLayout()
        self.load_result_button = QPushButton('载入已有结果')
        self.load_result_button.clicked.connect(self.choose_result)
        output_actions.addWidget(self.load_result_button)
        self.saved_result_path = None
        self.retry_saved_button = QPushButton('载入本次已保存结果')
        self.retry_saved_button.clicked.connect(self.retry_saved_result)
        self.retry_saved_button.hide()
        self.output.box.addWidget(self.retry_saved_button)
        output_actions.addWidget(self.review_frames_button)
        for button in (self.open_output_button, self.open_report_button):
            button.setCursor(Qt.PointingHandCursor)
            output_actions.addWidget(button)
        output_actions.addStretch()
        self.output.box.addLayout(output_actions)
        export_row = QHBoxLayout()
        self.export_result_button = QPushButton('导出结果包…')
        self.export_result_button.setToolTip('导出完整点云、报告及当前两点测量；不包含原始采集和标定输入。')
        self.export_result_button.clicked.connect(self.choose_export)
        export_row.addWidget(self.export_result_button)
        self.export_coordinates_button = QPushButton('导出坐标…')
        self.export_coordinates_button.setToolTip('导出全部顶点的 XYZ 或 CSV，坐标单位为毫米。')
        self.export_coordinates_button.clicked.connect(self.choose_coordinate_export)
        export_row.addWidget(self.export_coordinates_button)
        self.import_result_button = QPushButton('载入结果包…')
        self.import_result_button.setToolTip('核对 Luma ZIP 后保存到独立结果目录，并载入点云与包内测量。无需手工解压。')
        self.import_result_button.clicked.connect(self.choose_import)
        export_row.addWidget(self.import_result_button)
        export_note = QLabel('ZIP · 完整点云与报告 · 当前两点测量（若已选择）')
        export_note.setWordWrap(True)
        export_row.addWidget(export_note, 1)
        self.output.box.addLayout(export_row)
        self.export_path = QLineEdit(); self.export_path.setReadOnly(True)
        self.export_path.setAccessibleName('最近导出的文件'); self.export_path.hide()
        self.output.box.addWidget(self.export_path)
        self.preview_panel = QWidget()
        preview_layout = QVBoxLayout(self.preview_panel)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_row = QHBoxLayout()
        self.preview_caption = QLabel()
        preview_row.addWidget(self.preview_caption, 1)
        self.preview_view = QComboBox()
        self.preview_view.addItems(('斜视图', 'XY 平面', 'XZ 平面', 'YZ 平面', '自由视角'))
        self.preview_view.setAccessibleName('预览投影')
        preview_row.addWidget(self.preview_view)
        preview_layout.addLayout(preview_row)
        self.preview = CloudPreview()
        self.preview_view.currentIndexChanged.connect(self.preview.set_view)
        self.preview.view_changed.connect(lambda: self.preview_view.setCurrentIndex(4))
        self.fit_button = QPushButton('适配窗口')
        self.fit_button.clicked.connect(self.preview.fit_view)
        preview_row.addWidget(self.fit_button)
        self.expand_button = QPushButton('放大查看')
        self.expand_button.clicked.connect(self.expand_preview)
        preview_row.addWidget(self.expand_button)
        preview_layout.addWidget(self.preview, 1)
        help_label = QLabel('左键拖动旋转 · 右键平移 · 滚轮缩放 · 双击适配')
        preview_layout.addWidget(help_label)
        measurement_row = QHBoxLayout()
        self.measure_button = QPushButton('两点距离')
        self.measure_button.setCheckable(True)
        self.measure_button.toggled.connect(self.preview.set_measure_enabled)
        measurement_row.addWidget(self.measure_button)
        self.clear_measure_button = QPushButton('清除选择')
        self.clear_measure_button.clicked.connect(self.preview.clear_measurement)
        measurement_row.addWidget(self.clear_measure_button)
        self.copy_measure_button = QPushButton('复制测量')
        self.copy_measure_button.setEnabled(False)
        self.copy_measure_button.clicked.connect(self.copy_measurement)
        measurement_row.addWidget(self.copy_measure_button)
        self.measure_origin_button = QPushButton('查看测量点原图…')
        self.measure_origin_button.setToolTip('打开 A 点对应的原图，有 B 点时可切换查看。')
        self.measure_origin_button.clicked.connect(self.review_measurement_origin)
        measurement_row.addWidget(self.measure_origin_button)
        self.snapshot_button = QPushButton('保存当前视图…')
        self.snapshot_button.setToolTip('保存当前显示的 PNG，包含视角、比例尺、测量和来源；完整哈希与报告路径嵌入图片。不重读磁盘点云。')
        self.snapshot_button.clicked.connect(self.choose_snapshot)
        measurement_row.addWidget(self.snapshot_button)
        measurement_row.addStretch()
        preview_layout.addLayout(measurement_row)
        self.measure_label = QLabel('开启两点距离后单击两个预览顶点。距离按点云三维坐标计算。')
        self.measure_label.setTextFormat(Qt.PlainText)
        self.measure_label.setWordWrap(True)
        self.measure_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        preview_layout.addWidget(self.measure_label)
        self.snapshot_path = QLineEdit(); self.snapshot_path.setReadOnly(True)
        self.snapshot_path.setAccessibleName('最近保存的点云视图'); self.snapshot_path.hide()
        preview_layout.addWidget(self.snapshot_path)
        self.preview.measurement_changed.connect(self.show_measurement)
        self.preview_panel.hide()
        self.output.box.addWidget(self.preview_panel)
        layout.addWidget(self.output)
        layout.addStretch()
        self.refresh_buttons()

    def refresh_buttons(self):
        editable = not self.is_running() and not self.closing
        self.context_panel.setVisible(bool(self.result))
        self.compare_inputs_button.setEnabled(editable and bool(self.result))
        self.restore_inputs_button.setEnabled(editable and bool(self.result and self.result.get('viewer_report_sha256')))
        self.context_details_button.setEnabled(bool(self.context_comparison))
        if self.result is None:
            self.context_comparison = None
            self.context_details_button.setChecked(False)
            self.context_details.clear()
        self.load_result_button.setEnabled(editable)
        self.import_result_button.setEnabled(editable)
        self.retry_saved_button.setEnabled(editable and bool(self.saved_result_path))
        self.export_result_button.setEnabled(editable and bool(self.result and self.result.get('vertex_count')
            and self.result.get('viewer_report_sha256')
            and self.result.get('viewer_ply_sha256', self.result.get('ply_sha256'))))
        self.export_coordinates_button.setEnabled(self.export_result_button.isEnabled())
        self.expand_button.setEnabled(editable and self.expanded_dialog is None)
        self.snapshot_button.setEnabled(editable and bool(self.result and self.preview.points is not None and len(self.preview.points)))
        self.review_frames_button.setEnabled(editable and bool(self.result and self.result.get('frames')))
        self.measure_origin_button.setEnabled(editable and bool(self.measurement_vertices()))
        self.geometry_button.setEnabled(editable and bool(self.manifest_path.text())
                                        and bool(self.laser_calibration_path.text()))
        self.laser_bundle_button.setEnabled(editable)
        self.run_button.setEnabled(editable and all(self.inputs[key].text() for key in self.required_inputs))
        self.check_button.setEnabled(editable and all(self.inputs[key].text() for key in self.required_inputs))
        self.stripe_setup_button.setEnabled(self.check_button.isEnabled())
        self.check_stripes_button.setEnabled(self.check_button.isEnabled())
        self.check_report_button.setEnabled(editable and bool(self.input_check))
        for picker in self.pickers.values():
            picker.setEnabled(editable)
        self.open_output_button.setEnabled(bool(self.result and self.result.get('result_path')))
        self.open_report_button.setEnabled(bool(self.result and self.result.get('result_path')))

    def is_running(self):
        return self.worker is not None

    def invalidate_check(self):
        self.check_current = False
        self.invalidate_result_context()
        if self.input_check:
            self.check_summary.setText('输入选择已改变，上一次检查仅供查阅；请重新检查。')

    def invalidate_result_context(self, *, new_result=False):
        self.context_generation += 1; self.context_comparison = None
        self.context_details_button.setChecked(False); self.context_details_button.setEnabled(False)
        self.context_details.clear()
        if self.result:
            origin = str(self.result.get('created_utc') or '报告未记录创建时间')
            self.result_context.setText('当前结果创建时间：' + origin + '\n' +
                ('尚未核对它与上方所选输入的内容关系。' if new_result else
                 '输入选择已改变；下方点云未重新计算，请核对是否对应当前输入。'))
            self.result_context.setToolTip(self.result.get('result_path', ''))

    def compare_displayed_inputs(self):
        if self.compare_inputs_button.isEnabled():
            self.start_context_check(restore=False)

    def restore_result_inputs(self):
        if self.restore_inputs_button.isEnabled():
            self.start_context_check(restore=True)

    def start_context_check(self, *, restore):
        from .reconstruction_context import ResultContextWorker
        self.invalidate_result_context(new_result=True)
        generation = self.context_generation
        paths = {key: field.text() for key, field in self.inputs.items()}
        worker = self.worker = ResultContextWorker(self.result, paths, self, restore=restore)
        worker.progress.connect(self.progress.update_progress)
        worker.completed.connect(lambda outcome: self.context_checked(generation, outcome, worker, restore))
        worker.failed.connect(lambda error: self.context_failed(generation, '未完成核对：' + error))
        worker.cancelled.connect(lambda: self.context_failed(generation, '核对已取消；当前点云和输入保持不变。'))
        worker.finished.connect(self.worker_finished); worker.finished.connect(worker.deleteLater)
        self.progress.start(worker.cancel_event)
        self.result_context.setText('正在核对报告记录的输入文件…' if restore else '正在核对当前显示报告与所选输入文件的内容…')
        self.refresh_buttons(); worker.start()

    def context_checked(self, generation, outcome, worker, restore):
        if generation != self.context_generation or self.closing:
            return
        if worker.cancel_event.is_set():
            self.context_failed(generation, '核对已取消。')
            return
        if restore and outcome['status'] == 'matched':
            for key, field in self.inputs.items():
                self.set_path(field, worker.paths.get(key, ''))
            laser = next(row for row in outcome['checks'] if row['key'] == 'laser_calibration')
            self.set_laser_binding(laser.get('expected_sha256'))
            self.status.setText('报告记录的输入已载入。可检查输入或重新生成点云。')
        self.show_result_context(self.context_generation, outcome, restore=restore)

    def context_failed(self, generation, message):
        if generation == self.context_generation:
            self.result_context.setText(message)

    def show_result_context(self, generation, outcome, *, restore=False):
        if generation != self.context_generation: return
        self.context_comparison = outcome
        names = {'matched': '一致', 'different': '不一致', 'unknown': '无法核对'}
        details = ['核对时间 UTC：' + outcome['checked_utc'], '显示报告：' + outcome['report_path'],
                   '报告 SHA256：' + outcome['report_sha256']]
        summary = []
        for row in outcome['checks']:
            summary.append('未使用独立光平面报告' if row['key'] == 'laser_calibration'
                and row['status'] == 'matched' and not row.get('expected_sha256') else
                row['label'] + ' ' + names[row['status']])
            details.extend(['', row['label'] + ' · ' + row['message'], '所选文件：' + (row['path'] or '未选择')])
            if row.get('expected_sha256'): details.append('报告记录 SHA256：' + row['expected_sha256'])
            if row.get('actual_sha256'): details.append('当前读取 SHA256：' + row['actual_sha256'])
        heading = '上次核对：'
        if restore:
            heading = '报告输入已载入：' if outcome['status'] == 'matched' else '报告输入未载入：'
        self.result_context.setText(heading + names[outcome['status']] + ' · ' + outcome['checked_utc']
            + '\n' + '；'.join(summary) + '\n仅核对读取时的输入文件内容；未重新检查原图、点云或测量精度。')
        self.context_details.setPlainText('\n'.join(details))
        self.context_details_button.setEnabled(True)
        if restore and outcome['status'] != 'matched':
            self.context_details_button.setChecked(True)

    def configure_stripe(self, *, frame_id=None, expected_inputs=None):
        if not self.stripe_setup_button.isEnabled():
            return
        from .stripe_setup import StripeSetupDialog

        paths = {name: Path(field.text()) for name, field in self.inputs.items() if field.text()}
        if self.laser_expected_sha256:
            paths['expected_laser_sha256'] = self.laser_expected_sha256
        dialog = StripeSetupDialog(paths, ROOT / 'results' / 'reconstruction_geometry', self,
                                   frame_id=frame_id, expected_inputs=expected_inputs)
        try:
            if dialog.exec_():
                self.set_path(self.geometry_path, dialog.result_path)
                self.status.setText('已另存条纹参数并选用新的几何文件。')
        finally:
            dialog.deleteLater()

    def check_inputs(self, *, inspect_stripes=False):
        if not self.check_button.isEnabled():
            return
        paths = {name: Path(field.text()) for name, field in self.inputs.items() if field.text()}
        self.check_current = False
        self.check_summary.setText('正在检查输入、原图和整批条纹…' if inspect_stripes else '正在检查输入与原图…')
        if inspect_stripes:
            paths['inspect_stripes'] = True
        if self.laser_expected_sha256:
            paths['expected_laser_sha256'] = self.laser_expected_sha256
        worker = ReconstructionCheckWorker(paths, self)
        self.worker = worker
        self.progress.start(worker.cancel_event)
        worker.progress.connect(self.progress.update_progress)
        worker.completed.connect(self.show_input_check)
        worker.cancelled.connect(lambda: self.check_summary.setText('检查已取消；未提交本次检查记录，已有点云不变。'))
        worker.failed.connect(lambda error: self.check_summary.setText('检查未完成：' + error))
        worker.finished.connect(self.worker_finished)
        worker.finished.connect(worker.deleteLater)
        self.refresh_buttons()
        worker.start()

    def show_input_check(self, result):
        from .scan_coverage import coverage_text
        self.input_check = result
        self.check_current = True
        count = sum(row['status'] == 'failed' for row in result['checks'])
        stripes = result.get('stripe_summary')
        if stripes is not None:
            text = (f'已核对 {result["checked_frames"]} 帧原图，完成 {stripes["checked_frames"]} 帧条纹检测，'
                    f'其中 {stripes["zero_stripe_frames"]} 帧未检出条纹。')
            if count:
                text += f'共 {count} 项需处理，详见检查清单。'
        elif count:
            text = f'发现 {count} 项问题，点击“查看检查清单”逐项处理。'
        else:
            text = f'输入检查通过，已核对 {result["checked_frames"]} 帧原图。'
        self.check_summary.setText(text)
        coverage = coverage_text(result.get('scan_coverage'))
        if coverage:
            self.check_summary.setText(self.check_summary.text() + '\n' + coverage)
        if result.get('laser_frame_counts'):
            counts = ' · '.join(f'{key} {count} 帧' for key, count in result['laser_frame_counts'].items())
            self.check_summary.setText(self.check_summary.text() + '\n激光分配 · ' + counts)
        self.refresh_buttons()

    def open_input_check(self):
        if not self.input_check or self.is_running() or self.closing:
            return
        from .reconstruction_check_dialog import ReconstructionCheckDialog
        report = self.input_check
        dialog = ReconstructionCheckDialog(report, self, current=self.check_current)
        try:
            dialog.exec_()
            frame_id = dialog.preview_frame_id
        finally:
            dialog.deleteLater()
        if frame_id is not None and self.check_current and report is self.input_check:
            self.configure_stripe(frame_id=frame_id, expected_inputs=report['inputs'])

    def set_closing(self):
        self.closing = True
        self.progress.request_cancel()
        self.refresh_buttons()

    def set_manifest(self, path):
        if self.is_running() or self.closing:
            return False
        self.set_path(self.manifest_path, path)
        return True

    def clear_scan_manifest_binding(self):
        self.scan_manifest_sha256 = None

    def set_scan_manifest(self, path, verified_sha256):
        if self.is_running() or self.closing:
            return False
        previous_digest = self.scan_manifest_sha256
        changed = (Path(self.manifest_path.text()).resolve() != Path(path).resolve()
                   or previous_digest != verified_sha256)
        removed_geometry = changed and bool(self.geometry_path.text())
        if removed_geometry:
            self.set_path(self.geometry_path, '')
        self.set_path(self.manifest_path, path)
        self.scan_manifest_sha256 = verified_sha256
        self.invalidate_check()
        self.status.setText('已载入核对过的扫描清单。设置转台扫描几何时会填入记录角度，请核对旋转轴、零位与正方向。'
                            + (' 原几何已从输入中移除，请为当前清单保存几何。' if removed_geometry else ''))
        return True

    def set_laser_calibration(self, path, intrinsics_path=None, expected_sha256=None):
        if self.is_running() or self.closing:
            return False
        self.set_path(self.laser_calibration_path, path)
        if intrinsics_path:
            self.set_path(self.intrinsics_path, intrinsics_path)
        self.set_laser_binding(expected_sha256)
        return True

    def set_laser_binding(self, digest):
        self.laser_expected_sha256 = digest or None
        self.laser_binding_status.setText('光平面已绑定交接时的报告；检查及重建会再次核对内容。'
            if digest else '光平面由文件选择；尚未绑定标定页显示的结果。')
        self.laser_binding_status.setVisible(bool(self.laser_calibration_path.text()))
        self.invalidate_check()

    def choose_laser_bundle(self):
        if not self.laser_bundle_button.isEnabled():
            return
        paths, _ = QFileDialog.getOpenFileNames(self, '选择不同激光的标定报告', str(ROOT / 'results'),
                                                '光平面报告 (*.json)')
        if not paths:
            return
        from .laser_bundle import save_laser_bundle
        try:
            bundle = save_laser_bundle(paths, ROOT / 'results' / 'laser_bundles')
        except (OSError, ValueError) as exc:
            self.show_error(str(exc))
            return
        self.set_laser_calibration(bundle)
        self.status.setText(f'已组合 {len(paths)} 路光平面。请使用逐帧标注激光编号的采集清单。')

    def update_geometry_hint(self):
        hint = ('逐帧实测刚体位姿 JSON' if self.laser_calibration_path.text()
                else '单激光平面标定与逐帧实测刚体位姿 JSON')
        self.geometry_path.setPlaceholderText(hint)
        if not self.geometry_path.text():
            self.geometry_path.setToolTip(hint)

    @staticmethod
    def set_path(field, path):
        field.setText(str(path))
        field.setCursorPosition(0)
        field.setToolTip(str(path))

    def configure_rotary_geometry(self):
        try:
            dialog = RotaryGeometryDialog(self.manifest_path.text(), self,
                                          intrinsics_path=self.intrinsics_path.text(),
                                          current_axis=self.current_axis() if self.current_axis else None,
                                          verified_scan_sha256=self.scan_manifest_sha256)
        except (OSError, ValueError, KeyError) as exc:
            self.show_error(str(exc))
            return
        try:
            if dialog.exec_():
                self.set_path(self.geometry_path, dialog.result_path)
                self.status.setText('转台扫描几何已保存，可生成点云。')
        finally:
            dialog.deleteLater()

    def run(self):
        if not self.run_button.isEnabled():
            return
        paths = {name: Path(field.text()) for name, field in self.inputs.items() if field.text()}
        for name, path in paths.items():
            if not path.is_file():
                self.show_error(f'{self.inputs[name].accessibleName()}文件无法读取，请重新选择。')
                return
        self.clear_saved_result()
        if self.result is None:
            self.preview_panel.hide()
            self.output_path.hide()
            self.output_summary.setText('正在处理输入图像。')
        self.status.setText('正在提取激光条纹、求交并合并点云…'
                            + (' 当前仍显示上一次结果。' if self.result else ''))
        self.status.setToolTip('')
        if self.laser_expected_sha256:
            paths['expected_laser_sha256'] = self.laser_expected_sha256
        worker = ReconstructionWorker(paths, self)
        self.worker = worker
        self.progress.start(worker.cancel_event)
        worker.progress.connect(self.progress.update_progress)
        worker.cancelled.connect(self.show_cancelled)
        worker.completed.connect(self.show_result)
        worker.failed.connect(self.show_error)
        worker.saved_unopened.connect(self.show_saved_unopened)
        worker.finished.connect(self.worker_finished)
        worker.finished.connect(worker.deleteLater)
        self.refresh_buttons()
        worker.start()

    def choose_result(self):
        filename, _ = QFileDialog.getOpenFileName(self, '载入重建报告', str(ROOT / 'results' / 'reconstruction'),
                                                '重建报告 (*.json)')
        if filename:
            self.load_report_path(filename)

    def review_frames(self, *, measurement_vertices=()):
        if not self.result or self.is_running() or self.closing:
            return
        from .reconstruction_review_dialog import ReconstructionReviewDialog
        try:
            parent = self.expanded_dialog or self
            dialog = ReconstructionReviewDialog(self.result, parent, measurement_vertices=measurement_vertices)
        except (ValueError, KeyError, TypeError) as exc:
            self.status.setText('逐帧检查无法打开：' + str(exc))
            return
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

    def choose_export(self):
        if not self.export_result_button.isEnabled():
            return
        filename, _ = QFileDialog.getSaveFileName(self, '导出点云结果包',
            str(Path(self.result['result_path']).parent / 'reconstruction_result.zip'), '结果包 (*.zip)')
        if filename:
            destination = Path(filename)
            if not destination.suffix:
                destination = destination.with_suffix('.zip')
                # Qt checked the typed path, not the extension-added path.
                if destination.exists():
                    self.status.setText('追加 .zip 后文件已存在，请重新选择完整文件名。')
                    return
            self.export_to(destination, overwrite=destination.exists())

    def choose_import(self):
        if not self.import_result_button.isEnabled(): return
        filename, _ = QFileDialog.getOpenFileName(self, '载入 Luma 点云结果包', str(ROOT / 'results'), '结果包 (*.zip)')
        if filename: self.import_package(filename)

    def choose_coordinate_export(self):
        if not self.export_coordinates_button.isEnabled():
            return
        prefix = 'demo_cloud_mm' if self.result.get('source') == 'demo' else 'cloud_mm'
        filename, selected = QFileDialog.getSaveFileName(self, '导出完整点云坐标（mm）',
            str(Path(self.result['result_path']).parent / prefix), 'XYZ 点云 (*.xyz);;CSV 坐标表 (*.csv)')
        if not filename:
            return
        destination = Path(filename)
        if not destination.suffix:
            destination = destination.with_suffix('.csv' if '*.csv' in selected else '.xyz')
            if destination.exists():
                self.status.setText('添加扩展名后文件已存在，请重新选择完整文件名。')
                return
        self.export_to(destination, overwrite=destination.exists(), coordinates=True)

    def import_package(self, filename, *, output_root=None):
        if not self.import_result_button.isEnabled(): return False
        worker = ResultImportWorker(filename, output_root or ROOT / 'results/reconstruction/imported', self)
        self.worker = worker
        self.progress.start(worker.cancel_event)
        worker.progress.connect(self.progress.update_progress)
        worker.cancelled.connect(lambda: self.status.setText('结果包载入已取消，保留当前点云；未提交导入结果。'))
        worker.failed.connect(lambda error: self.status.setText('结果包未载入：' + error + '；当前结果保持不变。'))
        worker.completed.connect(self.show_imported)
        worker.finished.connect(self.worker_finished); worker.finished.connect(worker.deleteLater)
        self.status.setText('正在核对结果包，成功后保存到独立结果目录并载入；包内不包含原始采集与标定输入。')
        self.refresh_buttons(); worker.start(); return True

    def show_imported(self, report, preview, measurement):
        self.show_result(report, preview)
        if measurement:
            lookup = {int(value): index for index, value in enumerate(self.preview.indices)}
            self.preview.selection = [lookup[value] for value in measurement['indices']]
            self.measure_button.setChecked(True)
            self.preview.measurement_changed.emit({key: measurement[key]
                for key in ('indices', 'points_mm', 'delta_mm', 'distance_mm')})
            self.preview.update()
        self.status.setText('结果包已核对并保存到独立结果目录。' + ('已恢复包内两点测量。' if measurement else '包内没有两点测量。')
                            + '\n不含原始采集与标定输入，不能直接据此重新标定或重建。'
                            + ('\n' + report['viewer_notice'] if report.get('viewer_notice') else ''))

    def export_to(self, destination, *, overwrite=False, coordinates=False):
        button = self.export_coordinates_button if coordinates else self.export_result_button
        if not button.isEnabled():
            return False
        from copy import deepcopy
        measurement = self.measurement if self.measurement and 'distance_mm' in self.measurement else None
        arguments = dict(report_path=self.result['result_path'], destination=destination,
            expected_report_sha256=self.result['viewer_report_sha256'],
            expected_ply_sha256=self.result.get('viewer_ply_sha256', self.result.get('ply_sha256')),
            overwrite=overwrite)
        if not coordinates:
            arguments['measurement'] = deepcopy(measurement)
        worker = ResultExportWorker(arguments, self, coordinates=coordinates)
        self.worker = worker
        self.progress.start(worker.cancel_event)
        worker.progress.connect(self.progress.update_progress)
        worker.cancelled.connect(lambda: self.status.setText('导出已取消，原结果与已有导出文件保持不变。'))
        worker.failed.connect(lambda error: self.status.setText('导出失败：' + error + '；原结果保持不变。'))
        worker.completed.connect(self.export_completed)
        worker.finished.connect(self.worker_finished)
        worker.finished.connect(worker.deleteLater)
        self.status.setText('正在核对并导出完整点云坐标…' if coordinates else '正在核对并打包完整点云；测量使用点击导出时的选择。')
        self.refresh_buttons()
        worker.start()
        return True

    def export_completed(self, result):
        self.set_path(self.export_path, result['path']); self.export_path.show()
        if 'vertex_count' in result:
            self.status.setText(f'已导出 {result["vertex_count"]:,} 个顶点 · {result["format"].upper()} · 单位 mm。')
            self.export_path.setToolTip(result['path'] + '\nSHA256 ' + result['sha256'])
            return
        self.status.setText('结果包已导出 · ' + ('包含当前两点测量' if result['measurement_included'] else '未包含两点测量')
                            + ' · 不含原始采集和标定输入。')

    def expand_preview(self):
        if self.expanded_dialog is not None or self.is_running() or self.closing: return
        dialog = QDialog(self)
        self.expanded_dialog = dialog
        dialog.setPalette(self.window().palette())
        dialog.setStyleSheet(self.window().styleSheet())
        prefix = '演示点云' if self.result and self.result.get('source') == 'demo' else '点云查看'
        dialog.setWindowTitle(prefix + ' · 三维坐标单位 mm')
        dialog.resize(1100, 760)
        dialog.setMinimumSize(800, 560)
        layout = QVBoxLayout(dialog)
        position = self.output.box.indexOf(self.preview_panel)
        layout.addWidget(self.preview_panel)
        self.expand_button.setEnabled(False)
        try:
            dialog.exec_()
        finally:
            layout.removeWidget(self.preview_panel)
            self.output.box.insertWidget(position, self.preview_panel)
            self.preview_panel.show()
            self.expanded_dialog = None
            self.refresh_buttons()
            dialog.deleteLater()

    def choose_snapshot(self):
        if not self.snapshot_button.isEnabled(): return
        parent = QApplication.activeModalWidget() or self
        filename, _ = QFileDialog.getSaveFileName(parent, '保存当前点云视图',
            str(Path(self.result['result_path']).parent/'cloud_view.png'), 'PNG 图片 (*.png)')
        if not filename: return
        destination = Path(filename)
        if not destination.suffix:
            destination = destination.with_suffix('.png')
            if destination.exists():
                self.status.setText('追加 .png 后文件已存在，请重新选择完整文件名。'); return
        self.save_snapshot_to(destination, overwrite=destination.exists())

    def save_snapshot_to(self, destination, *, overwrite=False):
        if not self.snapshot_button.isEnabled(): return False
        from .cloud_snapshot import capture_snapshot, SnapshotWorker
        try:
            image, _ = capture_snapshot(self.preview, self.result, self.preview_view.currentText())
        except Exception as exc:
            self.status.setText('视图未保存：' + str(exc)); return False
        worker = SnapshotWorker(image, destination, overwrite, self)
        self.worker = worker
        self.progress.start(worker.cancel_event); worker.progress.connect(self.progress.update_progress)
        worker.completed.connect(self.snapshot_completed)
        worker.cancelled.connect(lambda: self.status.setText('视图保存已取消，当前点云与已有图片保持不变。'))
        worker.failed.connect(lambda error: self.status.setText('视图未保存：' + error + '；当前点云保持不变。'))
        worker.finished.connect(self.worker_finished); worker.finished.connect(worker.deleteLater)
        self.status.setText('正在保存点击时的视图快照；随后旋转或选点不影响本次图片。')
        self.refresh_buttons(); worker.start(); return True

    def snapshot_completed(self, result):
        self.set_path(self.snapshot_path, result['path']); self.snapshot_path.show()
        self.status.setText(f"点云视图已保存 · {result['width']} × {result['height']} PNG · 含点击保存时的测量与来源信息。")

    def retry_saved_result(self):
        if self.saved_result_path:
            self.load_report_path(self.saved_result_path, expected_result=self.saved_result_expected)

    def load_report_path(self, filename, *, expected_result=None):
        if self.is_running() or self.closing:
            return False
        worker = ReconstructionWorker({}, self, report_path=filename, expected_result=expected_result)
        self.worker = worker
        self.progress.start(worker.cancel_event)
        worker.progress.connect(self.progress.update_progress)
        worker.cancelled.connect(lambda: self.status.setText('载入已取消，保留当前结果。'))
        worker.completed.connect(self.show_result)
        worker.failed.connect(lambda error: self.status.setText('结果未载入：' + error))
        worker.finished.connect(self.worker_finished)
        worker.finished.connect(worker.deleteLater)
        self.status.setText('正在载入已有点云并核对完整性…')
        self.refresh_buttons()
        worker.start()
        return True

    def show_result(self, result, preview=None):
        from .scan_coverage import coverage_text
        self.clear_saved_result()
        self.snapshot_path.clear(); self.snapshot_path.hide()
        self.result = result
        self.invalidate_result_context(new_result=True)
        self.export_path.clear(); self.export_path.hide()
        accepted, rejected = result['accepted_frames'], result['rejected_frames']
        count = result['vertex_count']
        if not count:
            self.status.setText('没有生成可用点云，请查看逐帧报告。')
        elif rejected:
            self.status.setText('已导出有效帧点云，拒绝帧请查看逐帧报告。')
        else:
            self.status.setText('已有结果已载入。' if result.get('viewer_reopened') else '重建完成。')
        if result.get('viewer_integrity') == 'legacy_without_hash':
            self.status.setText(self.status.text() + ' 旧报告未记录点云哈希，无法核对文件是否改动。')
        if result.get('viewer_notice'):
            self.status.setText(result['viewer_notice'])
        summary = f'点云 {count:,} 点 · 有效帧 {accepted} · 拒绝帧 {rejected}'
        if result.get('source') == 'demo':
            summary = '演示数据 · ' + summary
        if result.get('laser_channels'):
            counts = Counter(frame.get('laser_id') for frame in result['frames'] if frame['vertex_count'])
            summary += '\n各路有效帧 · ' + ' · '.join(f'{key} {counts[key]}' for key in result['laser_channels'])
        coverage = coverage_text(result.get('scan_coverage'), reconstructed=True)
        if coverage:
            summary += '\n' + coverage
            scan = result['scan_coverage']
            if count and scan['pending_targets_deg']:
                self.status.setText('已生成部分扫描的点云。' if not result.get('viewer_reopened') else '已载入部分扫描的点云。')
        self.output_summary.setText(summary)
        path = result.get('ply_path') or result['result_path']
        self.set_path(self.output_path, path)
        self.output_path.show()
        cloud = preview['points'] if isinstance(preview, dict) else preview
        self.preview.set_cloud(cloud, preview['indices'] if isinstance(preview, dict) else None)
        self.preview_view.setCurrentIndex(0)
        self.preview.set_view(0)
        self.preview_panel.setVisible(cloud is not None and bool(len(cloud)))
        if cloud is not None and len(cloud):
            self.preview_caption.setText(f'预览 {len(cloud):,} / {count:,} 点 · 毫米')
            if isinstance(preview, dict) and preview['bounds_mm']:
                extent = np.diff(np.asarray(preview['bounds_mm']), axis=0)[0]
                self.output_summary.setText(summary + '\n全量点云坐标范围 X / Y / Z：'
                                            + ' / '.join(f'{value:.3f}' for value in extent) + ' mm')
            self.preview.update()
        self.refresh_buttons()
        self.completed.emit(result)

    def show_measurement(self, measurement):
        self.measurement = measurement
        complete = bool(measurement and 'distance_mm' in measurement)
        self.copy_measure_button.setEnabled(complete)
        self.measure_origin_button.setEnabled(not self.is_running() and not self.closing and bool(self.measurement_vertices()))
        if not measurement:
            self.measure_label.setText('开启两点距离后单击两个预览顶点。距离按点云三维坐标计算。')
        elif not complete:
            self.measure_label.setText('已选择 A 点，请选择 B 点。')
        else:
            a, b = measurement['points_mm']
            xyz = lambda point: ', '.join(f'{value:.4f}' for value in point)
            self.measure_label.setText(f'三维距离 {measurement["distance_mm"]:.4f} mm'
                                       f' · ΔXYZ ({xyz(measurement["delta_mm"])}) mm\n'
                                       f'A ({xyz(a)}) · B ({xyz(b)}) mm')

    def measurement_vertices(self):
        if not self.measurement or not self.result or self.result.get('vertex_order') != 'frame_contiguous':
            return ()
        vertices = self.measurement.get('indices', ())
        count = self.result['vertex_count']
        if (not isinstance(vertices, (list, tuple)) or len(vertices) not in (1, 2)
                or any(type(value) is not int or not 0 <= value < count for value in vertices)):
            return ()
        return tuple(vertices)

    def review_measurement_origin(self):
        vertices = self.measurement_vertices()
        if vertices:
            self.review_frames(measurement_vertices=vertices)

    def copy_measurement(self):
        if self.measurement and 'distance_mm' in self.measurement:
            import json
            payload = dict(schema_version=1, units='mm', kind='sampled_cloud_vertex_distance',
                           reconstruction_report=self.result['result_path'],
                           ply_sha256=self.result.get('viewer_ply_sha256', self.result.get('ply_sha256')),
                           **self.measurement)
            QApplication.clipboard().setText(json.dumps(payload, ensure_ascii=False, indent=2))

    def clear_saved_result(self):
        self.saved_result_path = None
        self.saved_result_expected = None
        self.retry_saved_button.hide()
        self.retry_saved_button.setToolTip('')

    def show_saved_unopened(self, path, reason):
        self.saved_result_path = path
        self.saved_result_expected = deepcopy(getattr(self.worker, 'generated_result', None))
        self.retry_saved_button.setToolTip(path)
        self.retry_saved_button.show()
        self.status.setText(reason + '；结果已保存，可点击“载入本次已保存结果”重试。'
                            + (' 当前仍显示上一次结果。' if self.result else ''))
        self.status.setToolTip(path)
        if self.result is None:
            self.output_summary.setText('结果已保存，尚未载入点云查看。')

    def show_error(self, error):
        self.status.setText(f'重建失败 · {error}' + ('；保留上一次结果。' if self.result else ''))
        self.status.setToolTip(error)
        if self.is_running() and self.result is None:
            self.output_summary.setText('本次未取得重建结果。')
        self.failed.emit(error)

    def show_cancelled(self):
        self.status.setText('重建已取消。' + ('保留上一次结果。' if self.result else '可调整输入后重新开始。'))
        if self.result is None:
            self.output_summary.setText('本次任务已取消。')

    def worker_finished(self):
        self.worker = None
        self.progress.finish()
        self.refresh_buttons()

    def open_output(self):
        self.open_path(Path(self.result['result_path']).parent)

    def open_report(self):
        self.open_path(self.result['result_path'])

    def open_path(self, path):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.status.setText(f'无法打开 {path}')

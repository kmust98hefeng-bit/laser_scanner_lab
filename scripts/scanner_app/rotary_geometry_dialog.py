"""Operator entry of calibrated axis geometry and measured frame angles."""
from pathlib import Path

from PyQt5.QtCore import Qt, QSignalBlocker
from PyQt5.QtWidgets import (QAbstractItemView, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                             QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .reconstruction import _array, _capture_source, _json_file, _load_manifest
from .rotary_geometry import ANGLE_INPUT_LABELS, save_rotary_geometry
from .rotary_preview import RotaryPreviewWorker
from .widgets import PreviewCanvas, PreviewControls


class RotaryGeometryDialog(QDialog):
    def __init__(self, manifest_path, parent=None, *, intrinsics_path=None, current_axis=None, verified_scan_sha256=None):
        super().__init__(parent)
        self.manifest = Path(manifest_path).resolve()
        self.records, self.digest = _load_manifest(self.manifest)
        if verified_scan_sha256 is not None and self.digest != verified_scan_sha256:
            raise ValueError('采集清单在扫描核对后发生变化，请返回扫描任务重新点击“转到重建”。')
        self.keys = list(self.records)
        self.angle_inputs = dict.fromkeys(self.keys, 'manual')
        self.generated_measurement_note = None
        self.result_path = None
        self.intrinsics_path = intrinsics_path
        self.axis_binding = None
        self.preview_worker = self.preview_pending = self.pending_done = None
        self.preview_generation = 0
        self.setWindowTitle('转台扫描几何设置')
        self.resize(1120, 820); self.setMinimumSize(980, 740)
        layout = QVBoxLayout(self)
        note = QLabel('填写相机坐标系中的旋转轴和每帧台面实测角度。正角度按轴正方向的右手规则定义。'
                      '所有点会变换到参考角度下的工件位置。')
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self.point = QLineEdit()
        self.point.setPlaceholderText('X, Y, Z，单位 mm')
        self.direction = QLineEdit()
        self.direction.setPlaceholderText('轴正方向 X, Y, Z，非零向量')
        self.reference = QLineEdit()
        self.reference.setPlaceholderText('参考台面角度，单位 °')
        self.measurement = QLineEdit()
        self.measurement.setPlaceholderText('轴标定报告、角度测量方法或记录位置')
        for label, field in (('轴上的点', self.point), ('轴正方向', self.direction),
                             ('参考角度', self.reference), ('测量来源', self.measurement)):
            field.setAccessibleName(label)
            form.addRow(label, field)
        layout.addLayout(form)
        self.axis_report_button = QPushButton('载入旋转轴标定报告')
        self.axis_report_button.setEnabled(bool(intrinsics_path))
        self.axis_report_button.clicked.connect(self.load_axis_report)
        axis_actions = QHBoxLayout()
        axis_actions.addWidget(self.axis_report_button)
        if current_axis and current_axis.get('viewer_report_sha256') and current_axis.get('result_path'):
            self.current_axis_button = QPushButton('使用工作室中的轴报告')
            self.current_axis_button.setEnabled(bool(intrinsics_path))
            self.current_axis_button.clicked.connect(lambda: self.apply_axis_report(
                current_axis['result_path'], expected_sha256=current_axis['viewer_report_sha256']))
            axis_actions.addWidget(self.current_axis_button)
        axis_actions.addStretch()
        layout.addLayout(axis_actions)
        self.axis_source = QLabel('旋转轴来源：手动填写')
        self.axis_source.setTextFormat(Qt.PlainText)
        self.axis_source.setWordWrap(True)
        layout.addWidget(self.axis_source)
        self.point.textChanged.connect(self.clear_axis_binding)
        self.direction.textChanged.connect(self.clear_axis_binding)
        angles_toolbar = QHBoxLayout()
        export = QPushButton('导出角度表模板')
        export.clicked.connect(self.export_angles_template)
        load = QPushButton('导入实测角度表')
        load.clicked.connect(self.import_angles)
        angles_toolbar.addWidget(export)
        angles_toolbar.addWidget(load)
        self.scan_angles_button = QPushButton('使用扫描记录角度')
        self.scan_angles_button.setEnabled(bool(self.records) and all(
            r.get('association') == 'verified_station_capture' for r in self.records.values()))
        self.scan_angles_button.clicked.connect(self.use_scan_angles)
        angles_toolbar.addWidget(self.scan_angles_button)
        angles_toolbar.addStretch()
        layout.addLayout(angles_toolbar)
        content = QSplitter()
        self.table = QTableWidget(len(self.records), 3)
        self.table.setHorizontalHeaderLabels(['原图', '采集时间 UTC', '实测角度（°）'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setMinimumWidth(380)
        for row, (key, record) in enumerate(self.records.items()):
            timestamp = record.get('saved_utc', '').replace('T', ' ').replace('+00:00', '')
            for column, value in enumerate((Path(record['image_path']).name, timestamp)):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                item.setToolTip(value + '\n帧标识 ' + key)
                self.table.setItem(row, column, item)
            self.table.setItem(row, 2, QTableWidgetItem(''))
        content.addWidget(self.table)
        right = QWidget(); preview_box = QVBoxLayout(right); preview_box.setContentsMargins(0, 0, 0, 0)
        self.preview_identity = QLineEdit('选择图像核对角度'); self.preview_identity.setReadOnly(True)
        self.preview_identity.setAccessibleName('预览对应的帧和实测角度')
        preview_box.addWidget(self.preview_identity)
        self.preview = PreviewCanvas(empty_text='当前没有已核对的原图\n选择帧或点击“重新核对原图”')
        self.preview.setMinimumSize(320, 180)
        preview_box.addWidget(self.preview, 1)
        preview_box.addWidget(PreviewControls(self.preview))
        navigation = QHBoxLayout()
        self.previous_frame = QPushButton('上一帧'); self.previous_frame.clicked.connect(lambda: self.step_frame(-1))
        self.next_frame = QPushButton('下一帧'); self.next_frame.clicked.connect(lambda: self.step_frame(1))
        self.retry_preview = QPushButton('重新核对原图'); self.retry_preview.clicked.connect(self.show_frame)
        self.cancel_preview = QPushButton('取消读取'); self.cancel_preview.clicked.connect(self.cancel_preview_read)
        for button in (self.previous_frame, self.next_frame, self.retry_preview, self.cancel_preview):
            navigation.addWidget(button)
        preview_box.addLayout(navigation)
        self.preview_status = QLabel('选择一帧后后台核对清单、原图哈希和尺寸。')
        self.preview_status.setWordWrap(True); self.preview_status.setTextFormat(Qt.PlainText)
        preview_box.addWidget(self.preview_status)
        content.addWidget(right); content.setSizes([440, 640])
        layout.addWidget(content, 1)
        self.status = QLabel('角度按台面独立测量值填写。')
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        actions.addStretch()
        cancel = QPushButton('取消')
        cancel.clicked.connect(self.reject)
        self.save_button = QPushButton('保存并用于重建')
        self.save_button.setObjectName('primary')
        self.save_button.clicked.connect(self.save)
        actions.addWidget(cancel)
        actions.addWidget(self.save_button)
        layout.addLayout(actions)
        self.table.itemSelectionChanged.connect(self.show_frame)
        self.table.itemChanged.connect(self.angle_edited)
        self.table.itemChanged.connect(self.update_preview_identity)
        self.refresh_preview_controls()
        if verified_scan_sha256 is not None:
            self.use_scan_angles()

    def load_axis_report(self):
        filename, _ = QFileDialog.getOpenFileName(self, '载入旋转轴报告', '', 'JSON (*.json)')
        if filename:
            self.apply_axis_report(filename)

    def apply_axis_report(self, filename, *, expected_sha256=None):
        try:
            from .calibration_report import load_calibration_report
            review = load_calibration_report(filename, 'axis')
            report, digest = review['report'], review['sha256']
            if expected_sha256 is not None and expected_sha256 != digest:
                raise ValueError('轴报告与工作室中显示的版本不同，请重新载入报告。')
            intrinsics, intrinsic_digest = _json_file(Path(self.intrinsics_path), '相机内参')
            source, serial = _capture_source(self.records, intrinsics)
            if (report.get('schema_version') != 1 or report.get('status') != 'completed'
                    or report.get('units') != 'mm' or report.get('coordinate_frame') != 'OpenCV camera frame'
                    or report.get('source') != source or report.get('camera_serial') != serial
                    or report.get('image_size') != intrinsics.get('image_size')
                    or report['inputs']['intrinsics']['sha256'] != intrinsic_digest):
                raise ValueError('轴报告与当前相机、内参或坐标系不匹配')
            if any(record.get('serial') != serial or [record.get('width'), record.get('height')] != report['image_size']
                   for record in self.records.values()):
                raise ValueError('扫描帧的相机序列号或分辨率与轴报告不符')
            point = _array(report['point_camera_mm'], '轴上点', (3,))
            axis = _array(report['axis_camera'], '轴方向', (3,))
            reference = float(report['reference_deg'])
            if not float('-inf') < reference < float('inf') or not any(axis):
                raise ValueError('轴报告参数无效')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.status.setText(str(exc))
            return
        self.point.setText(', '.join(str(value) for value in point))
        self.direction.setText(', '.join(str(value) for value in axis))
        self.reference.setText(str(reference))
        self.axis_binding = dict(path=report['result_path'], sha256=digest, intrinsics_sha256=intrinsic_digest)
        self.axis_source.setText('旋转轴来源：' + Path(filename).name)
        self.axis_source.setToolTip(report['result_path'] + '\nSHA256 ' + digest)
        self.status.setText('旋转轴已载入，请核对扫描角度使用同一正方向和零位，并填写每帧实测角度。')

    def clear_axis_binding(self):
        if self.axis_binding is not None:
            self.axis_binding = None
            self.axis_source.setText('旋转轴来源：手动填写')
            self.axis_source.setToolTip('')

    def use_scan_angles(self):
        from .scan_coverage import scan_coverage
        try:
            coverage = scan_coverage(self.manifest, self.records)
            if coverage is None:
                raise ValueError('清单未包含逐站扫描记录')
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            self.status.setText('扫描角度未导入：' + str(exc))
            return
        stations = coverage['stations']
        with QSignalBlocker(self.table):
            for row, station in enumerate(stations):
                self.table.item(row, 2).setText(str(station['measured_deg']))
        self.angle_inputs = dict.fromkeys(self.keys, 'scan_record')
        self.update_preview_identity()
        source = '演示合成角度' if coverage['angle_source'] == 'synthetic' else '独立测量台面角度'
        self.generated_measurement_note = f'{source} · 扫描任务 {coverage["job_id"]}'
        self.measurement.setText(self.generated_measurement_note)
        self.status.setText(f'已导入 {len(stations)} 帧{source}。请核对轴标定采用同一正方向和零位。')

    def clear_generated_measurement_note(self):
        if self.measurement.text() == self.generated_measurement_note:
            self.measurement.clear()
        self.generated_measurement_note = None

    def angle_edited(self, item):
        if item.column() == 2:
            self.angle_inputs[self.keys[item.row()]] = 'manual'
            self.clear_generated_measurement_note()
            self.status.setText('已手动修改角度，请核对测量来源。')

    def export_angles_template(self):
        filename, _ = QFileDialog.getSaveFileName(self, '导出角度表模板', 'measured_angles.csv', 'CSV (*.csv)')
        if not filename:
            return
        try:
            from .angle_table import write_angles
            rows = {key: dict(angle_text=self.table.item(row, 2).text()) for row, key in enumerate(self.keys)}
            write_angles(filename, self.records, rows, overwrite=True)
        except (OSError, ValueError) as exc:
            self.status.setText('角度表未导出，已有文件保持不变：' + str(exc))
        else:
            self.status.setText('角度表已导出，填写 measured_output_deg 列后可导入。')

    def import_angles(self):
        filename, _ = QFileDialog.getOpenFileName(self, '导入实测角度表', '', 'CSV (*.csv)')
        if not filename:
            return
        try:
            from .angle_table import read_angles
            values = read_angles(filename, self.records)
        except (OSError, ValueError) as exc:
            self.status.setText('导入失败，当前角度保持不变。' + str(exc))
            return
        with QSignalBlocker(self.table):
            for row, key in enumerate(self.keys):
                self.table.item(row, 2).setText(values[key]['angle_text'])
        self.angle_inputs = dict.fromkeys(self.keys, 'csv')
        self.clear_generated_measurement_note()
        self.update_preview_identity()
        self.status.setText(f'已导入 {len(values)} 帧实测角度，请核对测量来源。')

    def selected_frame(self):
        selected = self.table.selectionModel().selectedRows()
        return selected[0].row() if selected else None

    def update_preview_identity(self, *_):
        row = self.selected_frame()
        text = ('选择图像核对角度' if row is None else
                f'{self.keys[row]} · 角度 {self.table.item(row, 2).text() or "未填写"}°'
                f' · {ANGLE_INPUT_LABELS[self.angle_inputs[self.keys[row]]]}')
        self.preview_identity.setText(text); self.preview_identity.setToolTip(text)
        self.preview_identity.setCursorPosition(0)

    def refresh_preview_controls(self):
        row = self.selected_frame(); active = self.pending_done is None
        self.previous_frame.setEnabled(active and row is not None and row > 0)
        self.next_frame.setEnabled(active and row is not None and row + 1 < len(self.keys))
        self.retry_preview.setEnabled(active and row is not None and self.preview_worker is None)
        self.cancel_preview.setEnabled(active and (self.preview_pending is not None or
            (self.preview_worker is not None and not self.preview_worker.cancel_event.is_set())))

    def step_frame(self, offset):
        row = self.selected_frame()
        if row is not None and 0 <= row + offset < len(self.keys):
            self.table.selectRow(row + offset)

    def invalidate_preview(self):
        self.preview_generation += 1; self.preview_pending = None
        self.preview.clear_frame()
        if self.preview_worker is not None: self.preview_worker.cancel_event.set()

    def show_frame(self):
        if self.pending_done is not None: return
        self.invalidate_preview(); self.update_preview_identity()
        row = self.selected_frame()
        if row is None:
            self.preview_status.setText('请选择一帧，当前没有原图预览。')
        else:
            self.preview_pending = (self.preview_generation, self.records[self.keys[row]])
            self.preview_status.setText('正在后台核对清单及原图…')
            self.start_preview()
        self.refresh_preview_controls()

    def start_preview(self):
        if self.preview_worker is not None or self.preview_pending is None or self.pending_done is not None: return
        generation, record = self.preview_pending; self.preview_pending = None
        self.preview_worker = worker = RotaryPreviewWorker(self.manifest, self.digest, record, generation, self)
        worker.loaded.connect(self.preview_loaded); worker.failed.connect(self.preview_failed)
        worker.finished.connect(self.preview_finished); worker.start()

    def preview_loaded(self, generation, payload):
        if generation != self.preview_generation or self.pending_done is not None: return
        self.preview.set_frame(payload['gray'])
        self.preview_status.setText('清单、原图 SHA256 及尺寸已核对。滚轮缩放，右键拖动；核对通过不证明角度测量精度。')

    def preview_failed(self, generation, error):
        if generation != self.preview_generation or self.pending_done is not None: return
        self.preview.clear_frame(); self.preview_status.setText('原图未载入：' + error)

    def preview_finished(self):
        worker, self.preview_worker = self.preview_worker, None
        worker.deleteLater()
        if self.pending_done is not None: super().done(self.pending_done)
        else:
            self.start_preview(); self.refresh_preview_controls()

    def cancel_preview_read(self):
        self.invalidate_preview()
        self.preview_status.setText('读取已取消，可重新核对原图。')
        self.refresh_preview_controls()

    def done(self, result):
        if self.pending_done is not None: return
        self.invalidate_preview()
        if self.preview_worker is not None:
            self.pending_done = result; self.setEnabled(False)
        else: super().done(result)

    def closeEvent(self, event):
        if self.preview_worker is not None:
            event.ignore(); self.done(QDialog.Rejected)
        else: super().closeEvent(event)

    def save(self):
        try:
            point = [float(value.strip()) for value in self.point.text().replace('，', ',').split(',')]
            direction = [float(value.strip()) for value in self.direction.text().replace('，', ',').split(',')]
            angles = {key: float(self.table.item(row, 2).text()) for row, key in enumerate(self.keys)}
            if self.axis_binding is not None:
                from .calibration_report import load_calibration_report
                axis = load_calibration_report(self.axis_binding['path'], 'axis')
                _, intrinsics_digest = _json_file(Path(self.intrinsics_path), '相机内参')
                if (axis['sha256'] != self.axis_binding['sha256']
                        or intrinsics_digest != self.axis_binding['intrinsics_sha256']):
                    raise ValueError('轴报告或相机内参在载入后已变化，请重新载入并核对。')
            self.result_path = save_rotary_geometry(
                self.manifest, point_mm=point, direction=direction, angles_deg=angles,
                reference_deg=float(self.reference.text()), measurement_note=self.measurement.text(),
                expected_manifest_sha256=self.digest, axis_binding=self.axis_binding, angle_inputs=self.angle_inputs)
        except (ValueError, OSError) as exc:
            self.status.setText('请检查轴坐标、方向和每帧角度。' + str(exc))
            return
        self.accept()

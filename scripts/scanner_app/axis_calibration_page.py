"""Rotary-axis calibration from a rigidly mounted checkerboard."""
import math
import json
from pathlib import Path
from threading import Event

from PyQt5.QtCore import QThread, Qt, pyqtSignal, QSignalBlocker
from PyQt5.QtWidgets import (QApplication, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                             QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget, QHeaderView)

from .core import ROOT
from .reconstruction import _load_manifest
from .task_control import TaskCancelled, checkpoint
from .task_progress import TaskProgress
from .widgets import PathPicker
from .intrinsics_binding import IntrinsicsBindingLabel
from .axis_calibration import axis_angle_coverage, require_axis_angle_coverage


def angle_coverage_text(coverage):
    span = coverage['training_span_deg']
    detail = f"求解 {coverage['training_views']} 帧 · 不同角度 {coverage['distinct_training_angles']} 个"
    if span is not None:
        detail += f' · 最短圆周覆盖 {span:.6g}°'
    detail += f" · 留出 {coverage['holdout_views']} 帧"
    overlap = coverage['holdout_at_training_angle']
    if overlap:
        detail += f'，其中 {overlap} 帧与求解角度重合'
    return detail + '。'


class AxisWorker(QThread):
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)
    saved_unverified = pyqtSignal(dict, str)
    cancelled = pyqtSignal()
    progress = pyqtSignal(int, int, str)
    inspected = pyqtSignal(dict)

    def __init__(self, values, parent):
        super().__init__(parent)
        self.values = values
        self.cancel_event = Event()

    def run(self):
        from .axis_calibration import run_axis_calibration
        report = None
        try:
            report = run_axis_calibration(**self.values, cancel_event=self.cancel_event, on_progress=self.progress.emit)
            if self.values.get('inspect_only'):
                self.inspected.emit(report)
                return
            from .calibration_report import bind_saved_report
            checkpoint(self.cancel_event)
            report = bind_saved_report(report, 'axis')
            checkpoint(self.cancel_event)
        except TaskCancelled:
            if report is not None: self.saved_unverified.emit(report, '写出后的核对已取消')
            else: self.cancelled.emit()
        except Exception as exc:
            if report is not None: self.saved_unverified.emit(report, str(exc) or type(exc).__name__)
            else: self.failed.emit(str(exc))
        else:
            self.completed.emit(report)


class AxisCalibrationPage(QWidget):
    def __init__(self):
        super().__init__()
        self.worker = None
        self.records = {}
        self.loaded_manifest = None
        self.result = None
        self.angle_undo = None
        self.pose_check = None
        self.closing = False
        layout = QVBoxLayout(self)
        hint = QLabel('将棋盘刚性固定在转台上，在多个独立测得的台面角度采集关光原图。'
                      '求解至少使用三个姿态，并留出至少一个姿态检查。')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form = QFormLayout()
        self.manifest = PathPicker('采集清单', '棋盘多角度原图会话', ROOT / 'captures', 'JSONL (*.jsonl)')
        self.intrinsics = PathPicker('相机内参', '同一相机的内参', ROOT / 'results', 'JSON (*.json)')
        form.addRow('采集清单', self.manifest)
        form.addRow('相机内参', self.intrinsics)
        self.columns, self.rows = QSpinBox(), QSpinBox()
        for field in (self.columns, self.rows):
            field.setRange(0, 30)
            field.setSpecialValueText('未设置')
        self.square = QDoubleSpinBox()
        self.square.setRange(0, 1000)
        self.square.setDecimals(4)
        self.square.setSuffix(' mm')
        self.note = QLineEdit()
        self.note.setPlaceholderText('台面角度的独立测量方法或记录位置')
        for label, field in (('内角点列', self.columns), ('内角点行', self.rows),
                             ('方格边长', self.square), ('测量来源', self.note)):
            form.addRow(label, field)
        layout.addLayout(form)
        self.intrinsics_binding = IntrinsicsBindingLabel(self.intrinsics)
        layout.addWidget(self.intrinsics_binding)
        actions = QHBoxLayout()
        self.load_button = QPushButton('载入图像列表')
        self.load_button.clicked.connect(self.load_frames)
        self.run_button = QPushButton('求解旋转轴')
        self.run_button.clicked.connect(self.run)
        self.check_poses_button = QPushButton('检查棋盘位姿')
        self.check_poses_button.clicked.connect(lambda: self.run(inspect_only=True))
        self.pose_details_button = QPushButton('查看位姿检查')
        self.pose_details_button.clicked.connect(self.show_pose_details)
        actions.addWidget(self.load_button)
        actions.addWidget(self.check_poses_button)
        actions.addWidget(self.pose_details_button)
        actions.addWidget(self.run_button)
        layout.addLayout(actions)
        angles = QHBoxLayout()
        self.export_angles_button = QPushButton('导出角度表模板')
        self.export_angles_button.clicked.connect(self.export_angles)
        self.import_angles_button = QPushButton('导入实测角度表')
        self.import_angles_button.clicked.connect(self.import_angles)
        self.undo_angles_button = QPushButton('撤销角度表导入')
        self.undo_angles_button.clicked.connect(self.undo_angles)
        self.check_angles_button = QPushButton('检查角度覆盖')
        self.check_angles_button.clicked.connect(self.check_angles)
        for button in (self.export_angles_button, self.import_angles_button, self.undo_angles_button, self.check_angles_button):
            angles.addWidget(button)
        layout.addLayout(angles)
        self.table = QTableWidget(0, 3)
        self.table.verticalHeader().setDefaultSectionSize(46)
        self.table.setHorizontalHeaderLabels(['原图', '实测台面角度（°）', '用途'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumHeight(180)
        layout.addWidget(self.table)
        self.angle_summary = QLabel()
        self.angle_summary.setWordWrap(True)
        self.angle_summary.setTextFormat(Qt.PlainText)
        self.angle_summary.hide()
        layout.addWidget(self.angle_summary)
        self.table.itemChanged.connect(self.invalidate_angle_check)
        self.progress = TaskProgress()
        layout.addWidget(self.progress)
        self.status = QLabel('载入清单后填写每帧实测角度和用途。')
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        layout.addWidget(self.status)
        self.result_summary = QLabel('尚无旋转轴结果。')
        self.result_summary.setWordWrap(True); self.result_summary.setTextFormat(Qt.PlainText)
        self.result_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.result_summary)
        self.report_button = QPushButton('打开旋转轴报告')
        self.report_button.clicked.connect(self.open_report)
        reports = QHBoxLayout(); reports.addWidget(self.report_button)
        self.load_report_button = QPushButton('载入已有报告')
        self.load_report_button.clicked.connect(self.choose_report); reports.addWidget(self.load_report_button)
        layout.insertLayout(1, reports)
        from .saved_result import SavedResultNotice
        self.saved_notice = SavedResultNotice(); layout.addWidget(self.saved_notice)
        self.saved_notice.retry_requested.connect(self.retry_saved_report)
        self.saved_notice.recovered.connect(lambda result: self.show_result(result, loaded=True))
        self.manifest.field.textChanged.connect(self.refresh)
        self.manifest.field.textChanged.connect(self.invalidate_angle_check)
        for field in (self.columns, self.rows, self.square):
            field.valueChanged.connect(self.invalidate_pose_check)
        self.intrinsics.field.textChanged.connect(self.invalidate_pose_check)
        self.refresh()

    def is_running(self):
        return self.worker is not None

    def set_intrinsics(self, review):
        if self.is_running() or self.closing:
            return False
        self.intrinsics_binding.bind(review)
        self.invalidate_pose_check()
        return True

    def set_closing(self):
        self.closing = True
        self.progress.request_cancel()
        self.refresh()

    def refresh(self):
        editable = not self.is_running() and not self.closing
        self.saved_notice.set_available(editable)
        for field in (self.manifest, self.intrinsics, self.columns, self.rows, self.square, self.note,
                      self.table, self.load_button):
            field.setEnabled(editable)
        self.run_button.setEnabled(editable and bool(self.records))
        self.report_button.setEnabled(editable and bool(self.result))
        self.load_report_button.setEnabled(editable)
        matching = bool(self.records) and self.loaded_manifest == self.manifest.field.text()
        self.check_poses_button.setEnabled(editable and matching and bool(self.intrinsics.field.text()))
        self.pose_details_button.setEnabled(editable and self.pose_check is not None)
        for button in (self.export_angles_button, self.import_angles_button, self.check_angles_button):
            button.setEnabled(editable and matching)
        self.undo_angles_button.setEnabled(editable and matching and self.angle_undo is not None)

    def load_frames(self):
        try:
            records, _ = _load_manifest(Path(self.manifest.field.text()))
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
            return
        self.records = records
        self.loaded_manifest = self.manifest.field.text()
        self.populate_table()

    def populate_table(self, rows_data=None):
        self.angle_undo = None
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(self.records))
            for row, record in enumerate(self.records.values()):
                name = QTableWidgetItem(Path(record['image_path']).name)
                name.setFlags(name.flags() & ~Qt.ItemIsEditable)
                name.setToolTip(record['frame_id'])
                self.table.setItem(row, 0, name)
                self.table.setItem(row, 1, QTableWidgetItem(rows_data[row]['angle_text'] if rows_data else ''))
                role = self.table.cellWidget(row, 2)
                if role is None:
                    role = QComboBox()
                    role.addItem('求解', 'train')
                    role.addItem('留出检查', 'holdout')
                    role.currentIndexChanged.connect(self.invalidate_angle_check)
                    self.table.setCellWidget(row, 2, role)
                with QSignalBlocker(role):
                    role.setCurrentIndex(role.findData(rows_data[row]['role']) if rows_data else 0)
        self.invalidate_angle_check()
        self.refresh()

    def angle_rows(self):
        return {key: dict(angle_text=self.table.item(row, 1).text(),
                          role=self.table.cellWidget(row, 2).currentData())
                for row, key in enumerate(self.records)}

    def invalidate_angle_check(self):
        self.angle_summary.hide()
        self.invalidate_pose_check()

    def invalidate_pose_check(self):
        self.pose_check = None
        self.pose_details_button.setEnabled(False)

    def show_pose_check(self, result):
        if self.closing or self.worker is None or self.worker.cancel_event.is_set():
            return
        self.pose_check = result
        failed = sum(row['status'] == 'failed' for row in result['checks'])
        summary = angle_coverage_text(result['angle_coverage'])
        try:
            require_axis_angle_coverage(result['angle_coverage'])
        except ValueError as exc:
            summary += str(exc) + '。'
        self.status.setText(f'位姿检查完成 · 通过 {len(result["checks"]) - failed} 帧 · 需处理 {failed} 帧。\n' + summary)

    def show_pose_details(self):
        if not self.pose_details_button.isEnabled():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('旋转轴位姿检查')
        dialog.resize(820, 560)
        layout = QVBoxLayout(dialog)
        report = self.pose_check
        lines = [f'检查时间 {report["checked_utc"]}', angle_coverage_text(report['angle_coverage'])]
        for index, row in enumerate(report['checks'], 1):
            role = '求解' if row['role'] == 'train' else '留出'
            detail = row['error'] if row['status'] == 'failed' else f'重投影 RMS {row["reprojection_rms_px"]:.4f} px'
            lines.append(f'{index}. {role} · {row["angle_deg"]:g}° · {row["frame_id"]} · {detail}')
        details = QPlainTextEdit('\n'.join(lines)); details.setReadOnly(True)
        layout.addWidget(details)
        actions = QHBoxLayout()
        copy = QPushButton('复制检查记录')
        copy.clicked.connect(lambda: QApplication.clipboard().setText(json.dumps(report, ensure_ascii=False, indent=2)))
        close = QPushButton('关闭'); close.clicked.connect(dialog.accept)
        actions.addWidget(copy); actions.addStretch(); actions.addWidget(close)
        layout.addLayout(actions)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

    def solve_frames(self):
        frames = {}
        for row, (key, entry) in enumerate(self.angle_rows().items(), 1):
            try:
                angle = float(entry['angle_text'])
                if not math.isfinite(angle):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f'第 {row} 行请填写有限的台面角度（°）。') from exc
            frames[key] = dict(image_sha256=self.records[key]['image_sha256'], angle_deg=angle, role=entry['role'])
        return frames

    def check_angles(self):
        if not self.check_angles_button.isEnabled():
            return
        summary = ''
        try:
            coverage = axis_angle_coverage(self.solve_frames().values())
            summary = angle_coverage_text(coverage)
            require_axis_angle_coverage(coverage)
        except ValueError as exc:
            self.angle_summary.setText(summary + str(exc))
        else:
            self.angle_summary.setText(summary + '此检查仅使用角度表，图像与位姿在求解时核对。')
        self.angle_summary.show()

    def export_angles(self):
        if not self.export_angles_button.isEnabled(): return
        filename, _ = QFileDialog.getSaveFileName(self, '导出旋转轴角度表', 'axis_angles.csv', 'CSV (*.csv)')
        if not filename: return
        from .angle_table import write_angles
        try:
            write_angles(filename, self.records, self.angle_rows(), include_roles=True, overwrite=True)
        except (OSError, ValueError) as exc:
            self.status.setText('角度表未导出，已有文件保持不变：' + str(exc)); return
        self.status.setText('角度表已导出。填写 measured_output_deg（台面角度 °），role 使用 train／holdout；保留帧标识和哈希。')

    def import_angles(self):
        if not self.import_angles_button.isEnabled(): return
        filename, _ = QFileDialog.getOpenFileName(self, '导入旋转轴实测角度表', '', 'CSV (*.csv)')
        if filename: self.import_angles_path(filename)

    def import_angles_path(self, path):
        if not self.import_angles_button.isEnabled(): return False
        from .angle_table import read_angles
        try:
            values = read_angles(path, self.records)
        except (OSError, ValueError) as exc:
            self.status.setText('角度表未导入，当前角度和用途保持不变：' + str(exc)); return False
        previous = self.angle_rows()
        rows = [dict(angle_text=values[key]['angle_text'], role=values[key].get('role', previous[key]['role']))
                for key in self.records]
        self.populate_table(rows)
        self.angle_undo = (previous, self.angle_rows())
        self.status.setText(f'已导入 {len(values)} 帧角度，按帧标识及原图哈希对应。请填写独立测量来源，并核对角度正方向和零位。')
        self.refresh()
        return True

    def undo_angles(self):
        if not self.undo_angles_button.isEnabled(): return
        previous, imported = self.angle_undo
        if self.angle_rows() != imported:
            self.angle_undo = None
            self.status.setText('导入后已有手动修改，未覆盖当前角度和用途。')
            self.refresh(); return
        self.populate_table([previous[key] for key in self.records])
        self.status.setText('已撤销最近一次角度表导入，恢复原角度和用途。')

    def run(self, *, inspect_only=False):
        button = self.check_poses_button if inspect_only else self.run_button
        if not button.isEnabled():
            return
        try:
            if self.manifest.field.text() != self.loaded_manifest:
                raise ValueError('采集清单已切换，请重新载入图像列表')
            frames = self.solve_frames()
        except ValueError as exc:
            self.status.setText('请检查每帧角度。' + str(exc))
            return
        values = dict(manifest_path=self.loaded_manifest, intrinsics_path=self.intrinsics.field.text(),
                      columns=self.columns.value(), rows=self.rows.value(), square_mm=self.square.value(),
                      measurement_note=self.note.text(), frames=frames)
        if self.intrinsics_binding.expected_sha256 is not None:
            values['expected_intrinsics_sha256'] = self.intrinsics_binding.expected_sha256
        if inspect_only:
            values['inspect_only'] = True
        worker = self.worker = AxisWorker(values, self)
        worker.progress.connect(self.progress.update_progress)
        worker.saved_unverified.connect(self.show_saved_unverified)
        worker.completed.connect(self.show_result)
        worker.inspected.connect(self.show_pose_check)
        worker.failed.connect(lambda error: self.status.setText(('位姿检查失败：' if inspect_only else '旋转轴标定失败：') + error
                             + ('；下方保留上一次成功结果。' if self.result else '')))
        worker.cancelled.connect(lambda: self.status.setText(('位姿检查已取消。' if inspect_only else '旋转轴标定已取消。')
                                 + ('下方保留上一次成功结果。' if self.result else '')))
        worker.finished.connect(self.finished)
        worker.finished.connect(worker.deleteLater)
        self.progress.start(worker.cancel_event)
        self.status.setText(('正在逐帧检查棋盘位姿…' if inspect_only else '正在求解旋转轴…')
                            + (' 下方显示上一次成功结果。' if self.result else ''))
        self.refresh()
        worker.start()

    def show_saved_unverified(self, result, reason):
        self.saved_notice.offer(result, reason)
        self.status.setText('报告已写出但尚未核对，当前已确认结果保持不变。')

    def retry_saved_report(self):
        if self.is_running() or self.closing or not self.saved_notice.pending: return
        worker = self.saved_notice.make_worker('axis', self.progress)
        self.worker = worker; worker.finished.connect(self.finished)
        self.status.setText('正在核对已写出的报告，不重新求解。')
        self.refresh(); worker.start()

    def show_result(self, result, *, loaded=False):
        self.saved_notice.clear_matching(result)
        self.result = result
        lines = ['演示数据' if result.get('source') == 'demo' else '实机采集记录']
        for role, name in (('train', '求解'), ('holdout', '留出')):
            frames = [row for row in result['frames'] if row['role'] == role]
            lines.append(f'{name} {len(frames)} 帧 · 最大位置残差 {max(row["translation_error_mm"] for row in frames):.4f} mm'
                         f' · 最大角度残差 {max(row["rotation_error_deg"] for row in frames):.4f}°')
        lines.append(f'位置求解条件数 {result["position_condition_number"]:.2f}，越大越敏感。')
        if 'angle_coverage' in result:
            lines.append(angle_coverage_text(result['angle_coverage']))
        lines.append('报告可在重建的转台扫描几何设置中载入。')
        self.result_summary.setText('\n'.join(lines))
        self.result_summary.setToolTip(result['result_path'])
        self.status.setText('已载入已有旋转轴报告，未重新求解。' if loaded else '旋转轴标定结果已保存。')
        self.refresh()

    def finished(self):
        self.worker = None
        self.progress.finish()
        self.refresh()

    def choose_report(self):
        filename, _ = QFileDialog.getOpenFileName(self, '载入旋转轴报告', str(ROOT / 'results'), 'JSON (*.json)')
        if filename and self.load_report_path(filename):
            self.open_report()

    def load_report_path(self, path):
        if self.is_running() or self.closing:
            return False
        from .calibration_report import load_calibration_report
        try:
            review = load_calibration_report(path, 'axis')
        except (OSError, ValueError) as exc:
            self.status.setText('报告未载入，已有结果保持不变：' + str(exc)); return False
        self.show_result(review['report'], loaded=True)
        return True

    def open_report(self, checked=False, *, path=None):
        if self.is_running() or self.closing or not (path or self.result):
            return
        from .calibration_report import load_calibration_report
        from .calibration_report_dialog import CalibrationReportDialog
        try:
            from .calibration_report import verify_displayed_report
            review = (load_calibration_report(path, 'axis') if path else
                      verify_displayed_report(self.result, 'axis'))
        except (OSError, ValueError) as exc:
            self.status.setText('报告无法打开：' + str(exc)); return
        dialog = CalibrationReportDialog(review, self)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

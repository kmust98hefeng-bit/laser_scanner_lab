"""Offline single-laser calibration from stationary on/off checkerboard pairs."""
from copy import deepcopy
import json
from pathlib import Path
from .laser_capture import check_laser_frame, laser_label
from threading import Event

from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QFileDialog,
                             QDoubleSpinBox, QFormLayout, QHBoxLayout, QHeaderView,
                             QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .core import ROOT
from .task_control import TaskCancelled, checkpoint
from .task_progress import TaskProgress
from .reconstruction import _load_manifest
from .pairing_preview import PairingPreview
from .widgets import Card, PathPicker
from .intrinsics_binding import IntrinsicsBindingLabel
from .laser_pairing import load_pairing_draft, save_pairing_revision, validate_pairing_draft


class PairingDialog(QDialog):
    def __init__(self, manifest, records, parent, payload=None, *, manifest_digest=None):
        super().__init__(parent)
        self.setWindowTitle('编辑光平面图像配对' if payload is not None else '新建光平面图像配对')
        self.resize(1120, 900); self.setMinimumSize(960, 700)
        self.manifest = Path(manifest).resolve()
        if manifest_digest is None:
            loaded, manifest_digest = _load_manifest(self.manifest)
            if loaded != records: raise ValueError('配对记录与采集清单不一致，请重新打开')
        self.manifest_digest = manifest_digest
        self.pending_done = None
        self.records = records
        self.pairs = []
        self.payload = None
        self.editing = None
        self.original = validate_pairing_draft(payload, records) if payload is not None else None
        self.frame_labels = {key: f'{index} · {str(record.get("saved_utc") or "")[11:19]} · {key[:8]} · {laser_label(record)}'
                             for index, (key, record) in enumerate(records.items(), 1)}

        outer = QVBoxLayout(self)
        content = QWidget(); layout = QVBoxLayout(content)
        self.scroll = QScrollArea(); self.scroll.setWidgetResizable(True); self.scroll.setWidget(content)
        outer.addWidget(self.scroll, 1)
        instruction = QLabel('每个位姿使用同一停稳靶标的关光与开光原图。可保存未完成的草稿；求解需要至少 3 对求解、1 对留出。修改另存为新版本。')
        instruction.setWordWrap(True)
        layout.addWidget(instruction)
        target = QFormLayout()
        self.columns, self.rows = QSpinBox(), QSpinBox()
        self.square = QDoubleSpinBox()
        self.square.setDecimals(3)
        self.square.setSuffix(' mm')
        for box in (self.columns, self.rows):
            box.setRange(2, 30)
            box.setSpecialValueText('未设置')
        self.square.setRange(0, 1000)
        self.square.setSpecialValueText('未设置')
        self.laser = QLineEdit('line_1')
        self.scan_axis = QComboBox()
        self.scan_axis.addItem('逐行（光条大致竖向）', 'rows')
        self.scan_axis.addItem('逐列（光条大致横向）', 'columns')
        self.contrast = QDoubleSpinBox()
        self.contrast.setDecimals(3)
        self.contrast.setRange(.001, 254.999)
        self.contrast.setValue(25)
        self.roi = QLineEdit()
        self.roi.setPlaceholderText('x, y, 宽, 高 · 留空使用整张原图')
        board = QHBoxLayout()
        for label, field in (('内角点列', self.columns), ('内角点行', self.rows), ('实测方格边长', self.square)):
            board.addWidget(QLabel(label))
            board.addWidget(field, 1)
            field.valueChanged.connect(self.refresh_actions)
        target.addRow(board)
        stripe = QHBoxLayout()
        stripe.addWidget(self.scan_axis, 1)
        stripe.addWidget(QLabel('最低对比度（DN）'))
        stripe.addWidget(self.contrast)
        target.addRow('激光编号', self.laser)
        target.addRow('条纹检测', stripe)
        target.addRow('原图检测范围', self.roi)
        self.laser.textChanged.connect(self.refresh_actions)
        layout.addLayout(target)

        frame_row = QHBoxLayout()
        self.frame_choices = []
        self.previews = []
        for label in ('关光图像', '开光图像'):
            panel = QVBoxLayout()
            panel.addWidget(QLabel(label))
            choice = QComboBox()
            choice.setAccessibleName(label)
            choice.setPlaceholderText('选择帧')
            panel.addWidget(choice)
            preview = PairingPreview(self.manifest, self.manifest_digest, self)
            preview.idle.connect(self.try_finish)
            panel.addWidget(preview, 1)
            choice.currentIndexChanged.connect(lambda _, c=choice, view=preview: self.preview_frame(c, view))
            self.frame_choices.append(choice)
            self.previews.append(preview)
            frame_row.addLayout(panel, 1)
        layout.addLayout(frame_row)

        pairing = QHBoxLayout()
        self.stationary = QCheckBox('确认本对靶标、相机和激光位置保持不变，仅切换激光开关')
        self.stationary.toggled.connect(self.refresh_actions)
        pairing.addWidget(self.stationary, 1)
        self.role = QComboBox()
        self.role.addItem('求解', 'train')
        self.role.addItem('留出验证', 'holdout')
        self.role.setAccessibleName('配对用途')
        pairing.addWidget(self.role)
        self.add_button = QPushButton('加入配对')
        self.add_button.clicked.connect(self.add_pair)
        pairing.addWidget(self.add_button)
        layout.addLayout(pairing)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(('关光图像', '开光图像', '用途'))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.itemSelectionChanged.connect(self.refresh_actions)
        self.table.itemDoubleClicked.connect(lambda _: self.edit_pair())
        self.table.setMinimumHeight(110)
        layout.addWidget(self.table, 1)
        actions = QHBoxLayout()
        self.counts = QLabel()
        self.counts.setWordWrap(True)
        layout.addWidget(self.counts)
        self.edit_button = QPushButton('编辑选中配对')
        self.edit_button.clicked.connect(self.edit_pair)
        actions.addWidget(self.edit_button)
        self.cancel_edit_button = QPushButton('取消本对修改')
        self.cancel_edit_button.clicked.connect(self.cancel_edit)
        actions.addWidget(self.cancel_edit_button)
        self.remove_button = QPushButton('移除选中配对')
        self.remove_button.clicked.connect(self.remove_pair)
        actions.addWidget(self.remove_button)
        cancel = QPushButton('取消')
        cancel.clicked.connect(self.reject)
        actions.addWidget(cancel)
        self.save_button = QPushButton('保存新版本')
        self.save_button.setObjectName('primary')
        self.save_button.clicked.connect(self.confirm_save)
        actions.addWidget(self.save_button)
        outer.addLayout(actions)
        if self.original:
            self.pairs = deepcopy(self.original['pairs'])
            target, stripe = self.original['target'], self.original['stripe']
            self.columns.setValue(target['columns']); self.rows.setValue(target['rows'])
            self.square.setValue(target['square_mm'])
            self.laser.setText(self.original['laser_id'])
            self.scan_axis.setCurrentIndex(self.scan_axis.findData(stripe.get('scan_axis', 'rows')))
            self.contrast.setValue(stripe['min_contrast'])
            self.roi.setText(', '.join(map(str, stripe['roi'])) if 'roi' in stripe else '')
        self.initial_values = (self.square.value(), self.contrast.value())
        self.refresh_pairs()

    def counts_by_role(self):
        train = sum(pair['role'] == 'train' for pair in self.pairs)
        return train, len(self.pairs) - train

    def refresh_actions(self):
        off, on = (choice.currentData() for choice in self.frame_choices)
        distinct = (off and on and self.records[off]['image_sha256'] != self.records[on]['image_sha256'])
        self.add_button.setEnabled(bool(distinct and self.stationary.isChecked()))
        self.edit_button.setEnabled(bool(self.table.selectedItems()) and self.editing is None)
        self.cancel_edit_button.setVisible(self.editing is not None)
        self.remove_button.setEnabled(bool(self.table.selectedItems()) and self.editing is None)
        train, holdout = self.counts_by_role()
        ready = train >= 3 and holdout >= 1
        self.counts.setText(f'求解 {train} 对 · 留出 {holdout} 对 · ' + ('配对数量满足求解要求' if ready else '草稿：求解至少需要 3 对求解、1 对留出'))
        self.save_button.setEnabled(self.editing is None and self.columns.value() >= 3
                                    and self.rows.value() >= 3 and self.square.value() > 0
                                    and bool(self.laser.text().strip()))

    def preview_frame(self, choice, view):
        view.select(self.records.get(choice.currentData()))
        self.refresh_actions()

    def done(self, result):
        if self.pending_done is not None: return
        self.pending_done = result
        for preview in self.previews: preview.shutdown()
        self.setEnabled(False); self.try_finish()

    def try_finish(self):
        if self.pending_done is not None and all(preview.worker is None for preview in self.previews):
            super().done(self.pending_done)

    def closeEvent(self, event):
        if any(preview.worker is not None for preview in self.previews):
            event.ignore(); self.done(QDialog.Rejected)
        else: super().closeEvent(event)

    def refresh_pairs(self):
        used = {pair[key] for index, pair in enumerate(self.pairs) if index != self.editing
                for key in ('off_image_sha256', 'on_image_sha256')}
        for choice in self.frame_choices:
            choice.clear()
            for key, label in self.frame_labels.items():
                if self.records[key]['image_sha256'] not in used:
                    choice.addItem(label, key)
                    choice.setItemData(choice.count() - 1, key + '\n' + self.records[key]['image_path'], Qt.ToolTipRole)
            choice.setCurrentIndex(-1)
        self.stationary.setChecked(False)
        self.table.setRowCount(len(self.pairs))
        for index, pair in enumerate(self.pairs):
            role = '求解' if pair['role'] == 'train' else '留出验证'
            for column, value in enumerate((self.frame_labels[pair['off_frame_id']],
                                            self.frame_labels[pair['on_frame_id']], role)):
                self.table.setItem(index, column, QTableWidgetItem(value))
        self.table.clearSelection()
        self.add_button.setText('应用本对修改' if self.editing is not None else '加入配对')
        self.refresh_actions()

    def edit_pair(self):
        selected = self.table.selectedItems()
        if not selected or self.editing is not None:
            return
        self.editing = selected[0].row()
        pair = self.pairs[self.editing]
        self.refresh_pairs()
        for side, choice in zip(('off', 'on'), self.frame_choices):
            choice.setCurrentIndex(choice.findData(pair[f'{side}_frame_id']))
        self.role.setCurrentIndex(self.role.findData(pair['role']))
        self.refresh_actions()

    def cancel_edit(self):
        self.editing = None
        self.refresh_pairs()

    def add_pair(self):
        if not self.add_button.isEnabled():
            return
        off, on = (choice.currentData() for choice in self.frame_choices)
        try:
            check_laser_frame(self.records[off], 'off')
            check_laser_frame(self.records[on], 'on', self.laser.text().strip())
            from .laser_calibration import pair_camera_readback
            pair_camera_readback(self.records[off], self.records[on])
        except ValueError as exc:
            QMessageBox.warning(self, '配对未通过核对', str(exc))
            return
        pair = {'off_frame_id': off, 'off_image_sha256': self.records[off]['image_sha256'],
                           'on_frame_id': on, 'on_image_sha256': self.records[on]['image_sha256'],
                           'role': self.role.currentData(), 'source': 'independent_stationary_capture'}
        if self.editing is None:
            self.pairs.append(pair)
        else:
            self.pairs[self.editing] = {**self.pairs[self.editing], **pair}
        self.editing = None
        self.refresh_pairs()
        train, holdout = self.counts_by_role()
        if train >= 3 and not holdout:
            self.role.setCurrentIndex(self.role.findData('holdout'))

    def remove_pair(self):
        if self.editing is not None:
            return
        selected = self.table.selectedItems()
        if selected:
            self.pairs.pop(selected[0].row())
            self.refresh_pairs()

    def confirm_save(self):
        if not self.save_button.isEnabled():
            return
        stripe = {'scan_axis': self.scan_axis.currentData(), 'min_contrast': self.contrast.value()}
        text = self.roi.text().strip()
        if text:
            try:
                x, y, width, height = (int(value) for value in text.replace('，', ',').split(','))
                if min(x, y) < 0 or min(width, height) <= 0:
                    raise ValueError
            except ValueError:
                QMessageBox.warning(self, '检测范围有误', '请填写 4 个整数 x, y, 宽, 高，宽和高须大于 0。')
                return
            stripe['roi'] = [x, y, width, height]
        # Keep exact stored numeric precision when the corresponding control was not edited.
        square = self.square.value()
        if self.original:
            if square == self.initial_values[0]:
                square = self.original['target']['square_mm']
            if self.contrast.value() == self.initial_values[1]:
                stripe['min_contrast'] = self.original['stripe']['min_contrast']
            stripe = {**self.original['stripe'], **stripe}
            if not text:
                stripe.pop('roi', None)
        payload = {**(self.original or {}), 'schema_version': 1, 'laser_id': self.laser.text().strip(), 'stripe': stripe,
                        'target': {'columns': self.columns.value(), 'rows': self.rows.value(),
                                   'square_mm': square}, 'pairs': self.pairs}
        try:
            self.payload = validate_pairing_draft(payload, self.records)
        except ValueError as exc:
            QMessageBox.warning(self, '配对设置有误', str(exc))
            return
        self.accept()


class LaserCalibrationWorker(QThread):
    progress = pyqtSignal(int, int, str)
    cancelled = pyqtSignal()
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)
    saved_unverified = pyqtSignal(dict, str)
    inspected = pyqtSignal(dict)

    def __init__(self, paths, parent, *, inspect_only=False):
        super().__init__(parent)
        self.paths = paths
        self.cancel_event = Event()
        self.inspect_only = inspect_only

    def run(self):
        report = None
        try:
            from .laser_calibration import run_laser_calibration
            if self.inspect_only:
                result = run_laser_calibration(**self.paths, inspect_only=True, cancel_event=self.cancel_event,
                                               on_progress=self.progress.emit)
                checkpoint(self.cancel_event)
                self.inspected.emit(result)
                return
            report = run_laser_calibration(**self.paths, cancel_event=self.cancel_event, on_progress=self.progress.emit)
            from .calibration_report import bind_saved_report
            checkpoint(self.cancel_event)
            report = bind_saved_report(report, 'laser')
            checkpoint(self.cancel_event)
        except TaskCancelled:
            if report is not None: self.saved_unverified.emit(report, '写出后的核对已取消')
            else: self.cancelled.emit()
        except Exception as exc:
            if report is not None: self.saved_unverified.emit(report, str(exc) or type(exc).__name__)
            else: self.failed.emit(str(exc) or type(exc).__name__)
        else:
            self.completed.emit(report)


class LaserCalibrationPage(QWidget):
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)
    use_in_reconstruction = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.worker = None
        self.result = None
        self.report_file_problem = False
        self.intrinsics_override = None
        self.closing = False
        self.pair_check = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        card = Card('单激光光平面', '在每个靶标位姿下分别采集关光和开光原图，保留至少一对位姿用于独立留出检查。')
        self.pickers = {}
        form = QFormLayout()
        for key, label, placeholder, folder, filters in (
            ('manifest_path', '采集清单', '包含关光与开光原图的 manifest.jsonl', ROOT / 'captures', '采集清单 (*.jsonl)'),
            ('intrinsics_path', '相机内参', '同一相机与分辨率的 intrinsics.json', ROOT / 'results', '相机内参 (*.json)'),
            ('pairing_path', '图像配对', '选择配对 JSON 或用下方按钮新建', ROOT / 'results', '配对文件 (*.json)'),
        ):
            picker = PathPicker(label, placeholder, folder, filters)
            self.pickers[key] = picker
            picker.field.textChanged.connect(self.refresh_actions)
            picker.field.textChanged.connect(self.clear_pair_check)
            form.addRow(label, picker)
        self.manifest_path = self.pickers['manifest_path'].field
        self.intrinsics_path = self.pickers['intrinsics_path'].field
        self.pairing_path = self.pickers['pairing_path'].field
        card.box.addLayout(form)
        self.intrinsics_binding = IntrinsicsBindingLabel(self.pickers['intrinsics_path'])
        card.box.addWidget(self.intrinsics_binding)
        actions = QHBoxLayout()
        self.pairing_button = QPushButton('新建配对')
        self.pairing_button.clicked.connect(self.configure_pairs)
        actions.addWidget(self.pairing_button)
        self.edit_pairing_button = QPushButton('编辑已有配对')
        self.edit_pairing_button.clicked.connect(lambda: self.configure_pairs(edit=True))
        actions.addWidget(self.edit_pairing_button)
        self.run_button = QPushButton('求解光平面')
        self.run_button.setObjectName('primary')
        self.run_button.clicked.connect(self.run)
        self.check_pairs_button = QPushButton('检查配对')
        self.check_pairs_button.clicked.connect(lambda: self.run(inspect_only=True))
        actions.addWidget(self.check_pairs_button)
        actions.addWidget(self.run_button)
        actions.addStretch()
        card.box.addLayout(actions)
        self.progress = TaskProgress()
        card.box.addWidget(self.progress)
        self.status = QLabel('选择采集清单和相机内参，然后准备关光／开光配对。')
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        card.box.addWidget(self.status)
        self.pair_check_button = QPushButton('查看配对检查明细')
        self.pair_check_button.clicked.connect(self.open_pair_check)
        self.pair_check_button.hide()
        card.box.addWidget(self.pair_check_button)
        layout.addWidget(card)

        output = Card('平面与留出误差')
        self.summary = QLabel('求解完成后可查看相机坐标系平面参数及留出点到平面误差。')
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        output.box.addWidget(self.summary)
        self.report_path = QLineEdit()
        self.report_path.setReadOnly(True)
        self.report_path.setAccessibleName('光平面报告文件')
        self.report_path.hide()
        output.box.addWidget(self.report_path)
        self.report_button = QPushButton('打开光平面报告')
        self.report_button.clicked.connect(self.open_report)
        self.use_button = QPushButton('用于点云重建')
        self.use_button.clicked.connect(self.send_to_reconstruction)
        output_actions = QHBoxLayout()
        output_actions.addWidget(self.report_button)
        self.load_report_button = QPushButton('载入已有报告')
        self.load_report_button.clicked.connect(self.choose_report)
        output_actions.addWidget(self.load_report_button)
        output_actions.addWidget(self.use_button)
        output_actions.addStretch()
        output.box.addLayout(output_actions)
        self.relocate_intrinsics_button = QPushButton('重新定位报告使用的相机内参…')
        self.relocate_intrinsics_button.clicked.connect(self.relocate_intrinsics)
        self.relocate_intrinsics_button.hide()
        output.box.addWidget(self.relocate_intrinsics_button)
        from .saved_result import SavedResultNotice
        self.saved_notice = SavedResultNotice(); output.box.addWidget(self.saved_notice)
        self.saved_notice.retry_requested.connect(self.retry_saved_report)
        self.saved_notice.recovered.connect(lambda result: self.show_result(result, loaded=True))
        layout.addWidget(output)
        layout.addStretch()
        self.refresh_actions()

    def is_running(self):
        return self.worker is not None

    def set_closing(self):
        self.closing = True
        self.progress.request_cancel()
        self.refresh_actions()

    def set_intrinsics(self, review):
        if self.is_running() or self.closing:
            return False
        self.intrinsics_binding.bind(review)
        self.clear_pair_check()
        return True

    def refresh_actions(self):
        editable = not self.is_running() and not self.closing
        self.saved_notice.set_available(editable)
        for picker in self.pickers.values():
            picker.button.setEnabled(editable)
        self.pairing_button.setEnabled(editable and bool(self.manifest_path.text()))
        self.edit_pairing_button.setEnabled(editable and bool(self.manifest_path.text() and self.pairing_path.text()))
        self.run_button.setEnabled(editable and all(picker.field.text() for picker in self.pickers.values()))
        self.check_pairs_button.setEnabled(self.run_button.isEnabled())
        self.pair_check_button.setEnabled(editable and self.pair_check is not None)
        self.report_button.setEnabled(editable and bool(self.result))
        self.load_report_button.setEnabled(editable)
        self.use_button.setEnabled(bool(self.result) and editable and not self.report_file_problem)
        self.relocate_intrinsics_button.setEnabled(bool(self.result) and editable and not self.report_file_problem)

    def verified_report(self):
        from .calibration_report import verify_displayed_report
        try:
            return verify_displayed_report(self.result, 'laser')['report']
        except (OSError, ValueError) as exc:
            self.report_file_problem = True
            self.status.setText('报告未传入重建：' + str(exc))
            self.refresh_actions()
            return None

    def send_to_reconstruction(self):
        if not self.use_button.isEnabled():
            return
        result = self.verified_report()
        if result is None:
            return
        from .calibration_report import resolve_report_intrinsics
        try:
            path = resolve_report_intrinsics(result, self.intrinsics_override)
        except (OSError, ValueError) as exc:
            self.status.setText('报告未传入重建：' + str(exc))
            self.relocate_intrinsics_button.show()
            return
        result['viewer_intrinsics_path'] = path
        self.use_in_reconstruction.emit(result)

    def relocate_intrinsics(self):
        if not self.relocate_intrinsics_button.isEnabled():
            return
        result = self.verified_report()
        if result is None:
            return
        filename, _ = QFileDialog.getOpenFileName(self, '选择光平面报告原先使用的相机内参',
                                                 str(ROOT / 'results'), '相机内参 (*.json)')
        if not filename:
            return
        from .calibration_report import resolve_report_intrinsics
        try:
            path = resolve_report_intrinsics(result, filename)
        except (OSError, ValueError) as exc:
            self.status.setText('内参未重新定位：' + str(exc))
            return
        self.intrinsics_override = path
        self.status.setText('相机内参哈希一致。点击“用于点云重建”继续；原报告文件未修改。')
        self.status.setToolTip(path)

    def configure_pairs(self, checked=False, *, edit=False):
        if self.is_running() or self.closing:
            return
        manifest = Path(self.manifest_path.text())
        try:
            records, digest = _load_manifest(manifest)
            payload = load_pairing_draft(self.pairing_path.text(), records) if edit else None
        except (OSError, ValueError) as exc:
            self.show_error(str(exc))
            return
        dialog = PairingDialog(manifest, records, self, payload, manifest_digest=digest)
        try:
            if not dialog.exec_(): return
        finally:
            dialog.deleteLater()
        directory = ROOT / 'results' / 'workbench' / 'laser_pairings'
        try:
            path = save_pairing_revision(directory, dialog.payload, records)
        except (OSError, ValueError) as exc:
            self.show_error(str(exc))
            return
        self.pickers['pairing_path'].set_path(path)
        train = sum(pair['role'] == 'train' for pair in dialog.payload['pairs'])
        held = len(dialog.payload['pairs']) - train
        self.status.setText(f'已另存配对新版本：求解 {train} 对、留出 {held} 对。'
                            + ('可继续求解。' if train >= 3 and held >= 1 else '草稿可继续编辑，求解至少需要 3 对求解、1 对留出。'))

    def clear_pair_check(self):
        self.pair_check = None
        self.pair_check_button.hide()

    def show_pair_check(self, result):
        if self.closing or self.worker is None or self.worker.cancel_event.is_set():
            return
        current = {str(Path(picker.field.text()).resolve()) for picker in self.pickers.values()}
        if current != set(result['inputs']):
            self.status.setText('检查期间输入选择已变化，请重新检查配对。')
            return
        self.pair_check = result
        failed = sum('error' in pair for pair in result['pairs'])
        self.status.setText(f'配对检查完成 · 通过 {len(result["pairs"]) - failed} 对 · '
                            f'需处理 {failed} 对 · 整批问题 {len(result["issues"])} 项')
        self.pair_check_button.show()

    def open_pair_check(self):
        if not self.pair_check_button.isEnabled():
            return
        from .calibration_report_dialog import raw_stripe_summary

        report = self.pair_check
        dialog = QDialog(self)
        dialog.setWindowTitle('光平面配对检查明细')
        dialog.resize(940, 620)
        layout = QVBoxLayout(dialog)
        lines = [f'激光 {report["laser_id"]} · 通过求解 {report["train"]} 对 · 通过留出 {report["holdout"]} 对',
                 '以下是检查时的记录。求解时会重新读取并检查输入。',
                 *report['issues'], '']
        for row in report['pairs']:
            lines.append(f'第 {row["index"]} 对 · 关光 {row.get("off_frame_id")} / 开光 {row.get("on_frame_id")}')
            if 'error' in row:
                lines.append('需处理 · ' + row['error'])
            else:
                lines.append(f'通过 · 棋盘偏差 RMS {row["pair_corner_rms_px"]:.3f} px，最大 {row["pair_corner_max_px"]:.3f} px，'
                             f'有效靶上点 {row["point_count"]} 个')
                lines.append(raw_stripe_summary(row['raw_stripe_comparison']))
        detail = QPlainTextEdit('\n'.join(lines))
        detail.setReadOnly(True)
        layout.addWidget(detail, 1)
        actions = QHBoxLayout()
        copy = QPushButton('复制检查记录')
        copy.clicked.connect(lambda: QApplication.clipboard().setText(json.dumps(report, ensure_ascii=False, indent=2)))
        actions.addWidget(copy)
        actions.addStretch()
        close = QPushButton('关闭'); close.clicked.connect(dialog.accept)
        actions.addWidget(close)
        layout.addLayout(actions)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

    def run(self, *, inspect_only=False):
        button = self.check_pairs_button if inspect_only else self.run_button
        if not button.isEnabled():
            return
        paths = {key: Path(picker.field.text()) for key, picker in self.pickers.items()}
        for key, path in paths.items():
            if not path.is_file():
                self.show_error(f'{self.pickers[key].label}文件无法读取，请重新选择。')
                return
        if self.intrinsics_binding.expected_sha256 is not None:
            paths['expected_intrinsics_sha256'] = self.intrinsics_binding.expected_sha256
        if inspect_only:
            self.clear_pair_check()
        self.status.setText('正在逐对核对曝光、棋盘位置与条纹…' if inspect_only else '正在估计靶标位姿、提取条纹并验证光平面…')
        if self.result:
            self.status.setText(self.status.text() + ' 下方显示上一次成功结果。')
        self.status.setToolTip('')
        if not self.result and not inspect_only:
            self.summary.setText('正在处理输入图像。')
            self.report_path.hide()
        worker = LaserCalibrationWorker(paths, self, inspect_only=inspect_only)
        self.worker = worker
        self.progress.start(worker.cancel_event)
        worker.progress.connect(self.progress.update_progress)
        if inspect_only:
            worker.cancelled.connect(lambda: self.status.setText('配对检查已取消。'))
            worker.failed.connect(lambda error: self.status.setText('配对检查失败 · ' + error))
        else:
            worker.cancelled.connect(self.show_cancelled)
            worker.failed.connect(self.show_error)
        worker.inspected.connect(self.show_pair_check)
        worker.saved_unverified.connect(self.show_saved_unverified)
        worker.completed.connect(self.show_result)
        worker.finished.connect(self.worker_finished)
        worker.finished.connect(worker.deleteLater)
        self.refresh_actions()
        worker.start()

    def show_saved_unverified(self, result, reason):
        self.saved_notice.offer(result, reason)
        self.status.setText('报告已写出但尚未核对，当前已确认结果保持不变。')

    def retry_saved_report(self):
        if self.is_running() or self.closing or not self.saved_notice.pending: return
        worker = self.saved_notice.make_worker('laser', self.progress)
        self.worker = worker; worker.finished.connect(self.worker_finished)
        self.status.setText('正在核对已写出的报告，不重新求解。')
        self.refresh_actions(); worker.start()

    def show_result(self, result, *, loaded=False):
        self.saved_notice.clear_matching(result)
        self.result = result
        self.report_file_problem = False
        self.intrinsics_override = None
        self.relocate_intrinsics_button.hide()
        coefficients = '，'.join(f'{value:.8g}' for value in result['laser_plane']['coefficients'])
        train, holdout = result['train'], result['holdout']
        source = '演示数据 · ' if result.get('source') == 'demo' else ''
        self.summary.setText(f'{source}相机坐标系平面 [nx, ny, nz, d]  [{coefficients}]\n'
                             f'求解 {train["pair_count"]} 对 · 点到平面 RMS {train["rms_mm"]:.4f} mm\n'
                             f'留出 {holdout["pair_count"]} 对 · RMS {holdout["rms_mm"]:.4f} mm · '
                             f'最大绝对残差 {holdout["max_abs_mm"]:.4f} mm')
        path = str(result['result_path'])
        self.report_path.setText(path)
        self.report_path.setCursorPosition(0)
        self.report_path.setToolTip(path)
        self.report_path.show()
        self.status.setText('已载入已有光平面报告，未重新求解。' if loaded else '已保存光平面和逐对验证报告。')
        self.refresh_actions()
        if not loaded:
            self.completed.emit(result)

    def show_error(self, error):
        self.status.setText(f'光平面标定失败 · {error}')
        self.status.setToolTip(error)
        if self.is_running() and not self.result:
            self.summary.setText('本次未取得光平面结果。')
        elif self.result:
            self.status.setText(self.status.text() + '；下方保留上一次成功结果。')
        self.failed.emit(error)

    def show_cancelled(self):
        self.status.setText('光平面标定已取消。可调整输入后重新开始。')
        if not self.result:
            self.summary.setText('本次任务已取消。')
        else:
            self.status.setText(self.status.text() + ' 下方保留上一次成功结果。')

    def worker_finished(self):
        self.worker = None
        self.progress.finish()
        self.refresh_actions()

    def choose_report(self):
        filename, _ = QFileDialog.getOpenFileName(self, '载入光平面报告', str(ROOT / 'results'), 'JSON (*.json)')
        if filename:
            self.load_report_path(filename)

    def load_report_path(self, path):
        if self.is_running() or self.closing:
            return False
        from .calibration_report import load_calibration_report
        try:
            review = load_calibration_report(path, 'laser')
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
            review = (load_calibration_report(path, 'laser') if path else
                      verify_displayed_report(self.result, 'laser'))
        except (OSError, ValueError) as exc:
            self.status.setText('报告无法打开：' + str(exc)); return
        dialog = CalibrationReportDialog(review, self)
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

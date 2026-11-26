"""Save and recover processing inputs without replaying hardware operations."""
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from PyQt5.QtCore import QThread, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QFileDialog, QMessageBox

from .core import ROOT, utc_now
from .work_document import FORMAT, load_document, path_slots, save_document, validate_document


class RecoveryWorker(QThread):
    saved = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, path, snapshot, parent):
        super().__init__(parent)
        self.path, self.snapshot = path, deepcopy(snapshot)

    def run(self):
        try: save_document(self.path, self.snapshot)
        except Exception as exc: self.failed.emit(str(exc) or type(exc).__name__)
        else: self.saved.emit()


class WorkDocumentController:
    def __init__(self, window, recovery_root=None):
        self.window = window
        self.path = None
        self.reports = dict.fromkeys(('intrinsics', 'laser', 'axis', 'reconstruction'), '')
        self.mode = 'demo' if window.demo else 'hardware'
        self.directory = Path(recovery_root) if recovery_root else ROOT / 'results' / 'workbench' / 'recovery'
        try:
            candidates = sorted(self.directory.glob(f'{self.mode}_*.luma.json'),
                                key=lambda path: path.stat().st_mtime_ns, reverse=True)
        except OSError as exc:
            candidates = []
            window.log('warning', '无法检查自动恢复记录：' + str(exc))
        self.previous_recovery = candidates[0] if candidates else None
        self.recovery_path = self.directory / f'{self.mode}_{uuid4().hex}.luma.json'
        self.saved_snapshot = self.snapshot()
        self.recovered_snapshot = deepcopy(self.saved_snapshot)
        self.last_recovery_error = None
        self.recovery_worker = None
        self.pending_snapshot = None
        self.last_recovery_utc = None
        menu = window.menuBar().addMenu('工作方案')
        self.open_action = menu.addAction('打开工作方案…', self.open_dialog, 'Ctrl+O')
        self.save_action = menu.addAction('保存工作方案', self.save, 'Ctrl+S')
        menu.addAction('另存为…', self.save_as, 'Ctrl+Shift+S')
        self.recover_action = menu.addAction('恢复上次工作', self.recover)
        self.recover_action.setEnabled(self.previous_recovery is not None)
        menu.addSeparator()
        self.references_action = menu.addAction('检查与重新定位引用…', self.review_references)
        self.report_menu = menu.addMenu('查看已有结果')
        self.report_actions = {}
        for key, label in (('intrinsics', '相机内参报告'), ('laser', '光平面报告'),
                           ('axis', '旋转轴报告'), ('reconstruction', '点云重建报告')):
            self.report_actions[key] = self.report_menu.addAction(label, lambda checked=False, k=key: self.open_report(k))
        self.timer = QTimer(window)
        self.timer.setInterval(2000)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.update_title()
        self.recovery_status('自动恢复：等待修改')
        if self.previous_recovery:
            window.log('info', '发现上次工作记录，可从“工作方案 → 恢复上次工作”继续。')

    def snapshot(self):
        w = self.window
        axis = w.axis_calibration_page
        reports = dict(self.reports)
        for key, result in (('intrinsics', w.last_calibration), ('laser', w.laser_calibration_page.result),
                            ('axis', axis.result), ('reconstruction', w.reconstruction_page.result)):
            if result:
                reports[key] = str(result['result_path'])
        return deepcopy(dict(
            format=FORMAT, version=5, mode=self.mode, page=w.pages.currentIndex(),
            scan_draft=w.scan_page.draft(),
            calibration_tab=w.calibration_tabs.currentIndex(), reports=reports,
            intrinsics=dict(columns=w.board_columns.value(), rows=w.board_rows.value(),
                            target_type=w.board_target.currentData(),
                            square_mm=w.board_square.value(), records=w.calibration_records,
                            holdout_hashes=sorted(w.calibration_holdout)),
            laser=dict({key: picker.field.text() for key, picker in w.laser_calibration_page.pickers.items()},
                       intrinsics_sha256=w.laser_calibration_page.intrinsics_binding.expected_sha256 or ''),
            reconstruction=dict({key: field.text() for key, field in w.reconstruction_page.inputs.items()},
                                laser_calibration_sha256=w.reconstruction_page.laser_expected_sha256 or ''),
            axis=dict(manifest_path=axis.manifest.field.text(), intrinsics_path=axis.intrinsics.field.text(),
                      intrinsics_sha256=axis.intrinsics_binding.expected_sha256 or '',
                      loaded_manifest_path=getattr(axis, 'loaded_manifest', '') or '',
                      columns=axis.columns.value(), rows=axis.rows.value(), square_mm=axis.square.value(),
                      note=axis.note.text(), records=list(axis.records.values()),
                      rows_data=[dict(angle_text=axis.table.item(row, 1).text(),
                                      role=axis.table.cellWidget(row, 2).currentData())
                                 for row in range(len(axis.records))])))

    def update_title(self, snapshot=None):
        snapshot = snapshot or self.snapshot()
        dirty = snapshot != self.saved_snapshot
        name = self.path.name.removesuffix('.luma.json') if self.path else '未命名工作'
        self.window.setWindowTitle(f'Luma · {name}' + (' *' if dirty else '')
                                   + (' · 演示模式' if self.window.demo else ''))
        for key, action in self.report_actions.items():
            action.setEnabled(bool(snapshot['reports'][key]))

    def tick(self):
        snapshot = self.snapshot()
        self.request_checkpoint(snapshot)
        self.update_title(snapshot)

    def recovery_status(self, message):
        self.window.recovery_status.setText(message)
        self.window.recovery_status.setToolTip('恢复记录：' + str(self.recovery_path) +
            ('\n最近成功 UTC：' + self.last_recovery_utc if self.last_recovery_utc else '') +
            ('\n' + self.last_recovery_error if self.last_recovery_error else ''))

    def request_checkpoint(self, snapshot=None):
        snapshot = self.snapshot() if snapshot is None else snapshot
        if self.recovery_worker is not None:
            self.pending_snapshot = deepcopy(snapshot) if snapshot != self.recovery_worker.snapshot else None
            if self.pending_snapshot is not None: self.recovery_status('自动恢复：保存中，另有新修改')
            return
        if snapshot == self.recovered_snapshot:
            return
        worker = self.recovery_worker = RecoveryWorker(self.recovery_path, snapshot, self.window)
        worker.saved.connect(lambda: self.recovery_saved(worker.snapshot))
        worker.failed.connect(self.recovery_failed)
        worker.finished.connect(self.recovery_finished)
        self.recovery_status('自动恢复：正在后台保存…')
        worker.start()

    def recovery_saved(self, snapshot):
        self.recovered_snapshot = deepcopy(snapshot)
        self.last_recovery_error = None; self.last_recovery_utc = utc_now()
        self.recovery_status('自动恢复：有新修改待保存' if self.snapshot() != snapshot else '自动恢复：已保存')

    def recovery_failed(self, error):
        message = '自动恢复记录保存失败：' + error
        if message != self.last_recovery_error: self.window.log('error', message)
        self.last_recovery_error = message
        self.recovery_status('自动恢复：保存失败，请另存工作方案')

    def recovery_finished(self):
        worker, self.recovery_worker = self.recovery_worker, None
        worker.deleteLater()
        pending, self.pending_snapshot = self.pending_snapshot, None
        if pending is not None: self.request_checkpoint(pending)

    def checkpoint(self):
        # Explicit final checkpoints remain synchronous; never race the periodic writer.
        if self.recovery_worker is not None: return False
        snapshot = self.snapshot()
        if snapshot == self.recovered_snapshot:
            return True
        try:
            save_document(self.recovery_path, snapshot)
        except (OSError, ValueError) as exc:
            self.recovery_failed(str(exc))
            return False
        self.recovery_saved(snapshot)
        return True

    def save_to(self, path):
        if self.recovery_worker is not None and Path(path).resolve() == self.recovery_path.resolve():
            self.window.log('warning', '此恢复记录正在后台写入，请选择其他工作方案文件名。')
            return False
        snapshot = self.snapshot()
        try:
            save_document(path, snapshot)
        except (OSError, ValueError) as exc:
            self.window.log('error', '工作方案未保存：' + str(exc))
            return False
        self.path = Path(path).resolve()
        self.saved_snapshot = snapshot
        self.update_title(snapshot)
        self.window.log('success', '工作方案已保存：' + str(self.path))
        return True

    def save(self):
        return self.save_to(self.path) if self.path else self.save_as()

    def save_as(self):
        start = self.path or ROOT / 'results' / 'workbench' / 'work.luma.json'
        name, _ = QFileDialog.getSaveFileName(self.window, '保存工作方案', str(start), 'Luma 工作方案 (*.luma.json)')
        if not name:
            return False
        if not name.lower().endswith('.luma.json'):
            name += '.luma.json'
        return self.save_to(name)

    def can_replace(self):
        if self.busy():
            self.window.log('warning', '当前任务正在运行，请完成或取消后再切换工作方案。')
            return False
        w = self.window
        if self.snapshot() == self.saved_snapshot:
            return True
        choice = QMessageBox.question(w, '切换工作方案', '当前工作尚未保存，是否先保存？',
                                      QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                                      QMessageBox.Save)
        return self.save() if choice == QMessageBox.Save else choice == QMessageBox.Discard

    def busy(self):
        w = self.window
        return (w.closing or w.capture_control.pending is not None or w.analysis is not None or w.stage_state.get('busy') or w.image_review.worker is not None
                or w.reconstruction_page.is_running() or w.laser_calibration_page.is_running()
                or w.axis_calibration_page.is_running() or w.scan_page.worker is not None)

    def review_references(self):
        if self.busy():
            self.window.log('warning', '请先结束当前任务，再重新定位工作方案引用。')
            return
        from .work_references_dialog import WorkReferencesDialog
        before = self.snapshot()
        dialog = WorkReferencesDialog(before, self.window)
        try:
            if dialog.exec_() == dialog.Accepted and dialog.result_document is not None:
                self.apply_reference_changes(before, dialog.result_document)
        finally:
            dialog.deleteLater()

    def apply_reference_changes(self, before, document):
        if self.busy() or self.snapshot() != before:
            self.window.log('warning', '工作内容在核对期间改变，未替换引用；请重新打开引用窗口核对。')
            return False
        self.apply(document)
        self.checkpoint(); self.update_title()
        self.window.log('success', '可用引用已更新到当前工作；请保存工作方案。原始文件未修改。')
        return True

    def open_dialog(self):
        name, _ = QFileDialog.getOpenFileName(self.window, '打开工作方案', str(ROOT / 'results'),
                                             'Luma 工作方案 (*.luma.json)')
        if name:
            self.load_from(name)

    def recover(self):
        if self.previous_recovery:
            self.load_from(self.previous_recovery, recovery=True)

    def load_from(self, path, recovery=False):
        try:
            document = load_document(path)
            if document['mode'] != self.mode:
                raise ValueError('此工作方案属于' + ('演示' if document['mode'] == 'demo' else '硬件')
                                 + '模式，请在对应窗口中打开。')
        except (OSError, ValueError) as exc:
            self.window.log('error', '工作方案未打开：' + str(exc))
            return False
        if not self.can_replace():
            return False
        self.apply(document)
        self.path = None if recovery else Path(path).resolve()
        if not recovery:
            self.saved_snapshot = self.snapshot()
        if self.recovery_worker is not None:
            self.request_checkpoint()
        else:
            self.checkpoint()
        self.update_title()
        missing = sorted({owner[key] for owner, key in path_slots(document)
                          if owner[key] and not Path(owner[key]).is_file()})
        self.window.log('warning' if missing else 'success',
                        ('工作已恢复' if recovery else '工作方案已打开')
                        + (f'；{len(missing)} 个引用文件缺失，请重新定位。' if missing else '。'))
        for name in missing:
            self.window.log('warning', '文件缺失：' + name)
        return True

    def apply(self, document):
        data = deepcopy(validate_document(document))
        w = self.window
        intrinsic, axis_data = data['intrinsics'], data['axis']
        from .scan_draft import DEFAULT_DRAFT
        w.scan_page.apply_draft(data.get('scan_draft', DEFAULT_DRAFT))
        w.dataset_history.clear()
        w.calibration_import_status.clear(); w.calibration_import_status.hide()
        w.calibration_import_rows = []; w.import_review_button.hide()
        w.calibration_search.clear()
        w.calibration_role_filter.setCurrentIndex(0)
        w.board_target.setCurrentIndex(w.board_target.findData(intrinsic.get('target_type', 'checkerboard')))
        for name, field in (('columns', w.board_columns), ('rows', w.board_rows), ('square_mm', w.board_square)):
            field.setValue(intrinsic[name])
        w.calibration_records = intrinsic['records']
        w.calibration_holdout = set(intrinsic['holdout_hashes'])
        w.refresh_calibration_table()
        for section, page in (('laser', w.laser_calibration_page), ('reconstruction', w.reconstruction_page)):
            for name, picker in page.pickers.items():
                picker.set_path(data[section][name])
        axis = w.axis_calibration_page
        axis.manifest.set_path(axis_data['manifest_path'])
        axis.intrinsics.set_path(axis_data['intrinsics_path'])
        w.laser_calibration_page.intrinsics_binding.restore(data['laser'].get('intrinsics_sha256'))
        axis.intrinsics_binding.restore(axis_data.get('intrinsics_sha256'))
        axis.loaded_manifest = axis_data['loaded_manifest_path']
        axis.records = {record['frame_id']: record for record in axis_data['records']}
        for name, field in (('columns', axis.columns), ('rows', axis.rows), ('square_mm', axis.square)):
            field.setValue(axis_data[name])
        axis.note.setText(axis_data['note'])
        axis.populate_table(axis_data['rows_data'])
        self.reports = data['reports']
        # Clear displayed outcomes from the previous work, never label restored input as a new result.
        w.last_calibration = None
        w.intrinsics_file_problem = False
        w.intrinsics_task_status.setText('工作输入已恢复，尚未执行本次求解。')
        w.open_intrinsics_button.setEnabled(False)
        w.use_intrinsics_button.setEnabled(False)
        w.calibration_result.setPlainText('工作输入已恢复；已有结果可从“工作方案 → 查看已有结果”打开。')
        w.calibration_canvas.corners = []
        w.calibration_canvas.update()
        w.refresh_intrinsics_context(force=True)
        laser, reconstruction = w.laser_calibration_page, w.reconstruction_page
        laser.result = axis.result = reconstruction.result = None
        laser.report_file_problem = False
        laser.intrinsics_override = None
        laser.relocate_intrinsics_button.hide()
        laser.summary.setText('工作输入已恢复。')
        laser.report_path.clear()
        laser.report_path.hide()
        laser.status.setText('可继续编辑配对或重新求解。')
        laser.refresh_actions()
        axis.status.setText('角度记录已恢复；求解时会再次校验原图身份。')
        axis.result_summary.setText('工作输入已恢复；已有结果可从工作方案菜单查看。')
        axis.refresh()
        reconstruction.output_summary.setText('工作输入已恢复。已有报告可从工作方案菜单打开。')
        reconstruction.output_path.clear()
        reconstruction.output_path.hide()
        reconstruction.export_path.clear()
        reconstruction.clear_saved_result()
        reconstruction.export_path.hide()
        reconstruction.input_check = None
        reconstruction.set_laser_binding(data['reconstruction'].get('laser_calibration_sha256'))
        reconstruction.check_current = False
        reconstruction.check_summary.setText('可先检查输入与全部原图，定位缺失或不匹配的文件。')
        reconstruction.preview.points = None
        reconstruction.preview_panel.hide()
        reconstruction.status.setText('核对输入后可生成点云。')
        reconstruction.refresh_buttons()
        w.calibration_tabs.setCurrentIndex(int(data['calibration_tab']))
        w.switch_page(int(data['page']))
        w.nav.button(int(data['page'])).setChecked(True)

    def open_report(self, key):
        path = self.snapshot()['reports'][key]
        if key == 'intrinsics' and path:
            self.window.show_intrinsics_report(path)
            return
        if key in ('laser', 'axis') and path:
            page = self.window.laser_calibration_page if key == 'laser' else self.window.axis_calibration_page
            page.open_report(path=path)
            return
        if key == 'reconstruction' and path and Path(path).is_file():
            if self.window.reconstruction_page.load_report_path(path):
                self.window.switch_page(self.window.RECONSTRUCTION_INDEX)
            else:
                self.window.log('warning', '请等待当前重建任务完成后再载入结果。')
            return
        if not path or not Path(path).is_file() or not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
            self.window.log('error', '报告无法打开：' + path)

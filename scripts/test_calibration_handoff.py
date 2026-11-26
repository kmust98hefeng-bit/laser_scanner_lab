"""Calibrated values passed downstream remain bound to reviewed report bytes."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest
import numpy as np
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication
from scanner_app.calibration_report import bind_saved_report, load_calibration_report, resolve_report_intrinsics
from scanner_app.laser_calibration_page import LaserCalibrationPage, LaserCalibrationWorker
from scanner_app.axis_calibration_page import AxisCalibrationPage, AxisWorker
from scanner_app.rotary_geometry_dialog import RotaryGeometryDialog
from scanner_app.reconstruction_page import ReconstructionPage
import test_axis_calibration as axis_fixture
import test_scanner_laser_calibration as laser_fixture


class CalibrationHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.axis = axis_fixture.AxisTests(); cls.axis.setUp()
        cls.laser = laser_fixture.LaserCalibrationTests(); cls.laser.setUp()
        cls.reports = dict(axis=cls.axis.compute(), laser=cls.laser.calibrate())

    @classmethod
    def tearDownClass(cls):
        cls.axis.doCleanups(); cls.laser.doCleanups()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def copy_report(self, kind):
        report = deepcopy(self.reports[kind])
        path = self.root / (kind + '.json')
        report['result_path'] = str(path)
        # These relocated fixtures deliberately exercise absolute legacy references.
        for reference in report['inputs'].values(): reference.pop('relative_path', None)
        path.write_text(json.dumps(report), encoding='utf-8')
        return report, path

    def wait(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(predicate())

    def test_both_workers_reject_output_changed_after_solver_before_display(self):
        for kind, worker_type, module in (('laser', LaserCalibrationWorker, 'laser_calibration'),
                                          ('axis', AxisWorker, 'axis_calibration')):
            report, path = self.copy_report(kind)
            bound = bind_saved_report(report, kind)
            self.assertEqual(len(bound['viewer_report_sha256']), 64)
            altered = deepcopy(report)
            if kind == 'laser': altered['laser_plane']['coefficients'][3] += 1
            else: altered['reference_deg'] += 1
            path.write_text(json.dumps(altered), encoding='utf-8')
            worker = worker_type({}, None); completed, failed, saved = [], [], []
            worker.completed.connect(completed.append); worker.failed.connect(failed.append)
            worker.saved_unverified.connect(lambda result, reason: saved.append((result, reason)))
            with patch(f'scanner_app.{module}.run_{module}', return_value=report):
                worker.start(); self.wait(lambda: not worker.isRunning()); self.app.processEvents()
            self.assertEqual(completed, []); self.assertEqual(failed, [])
            self.assertIn('写出后内容发生变化', saved[0][1])
            worker.deleteLater()

    def test_bound_intrinsics_change_blocks_pair_check_and_axis_solve(self):
        import hashlib
        laser, axis = LaserCalibrationPage(), AxisCalibrationPage()
        self.addCleanup(laser.close)
        self.addCleanup(axis.close)
        def bind_and_restore(page, source, name):
            path = self.root / name
            original = source.read_bytes()
            path.write_bytes(original)
            self.assertTrue(page.set_intrinsics(dict(report_path=str(path), report_sha256=hashlib.sha256(original).hexdigest(),
                report=dict(planar_constraints=dict(status='weak', views=8, evaluated_views=8, fifth_relative_strength=.0001)))))
            self.assertIn('约束偏弱', page.intrinsics_binding.text())
            expected = page.intrinsics_binding.expected_sha256
            page.intrinsics_binding.clear_binding()
            page.intrinsics_binding.restore(expected)
            path.write_bytes(original + b'\n')
            return path

        laser_path = bind_and_restore(laser, self.laser.intrinsics, 'laser_intrinsics.json')
        laser.pickers['manifest_path'].set_path(self.laser.manifest)
        laser.pickers['pairing_path'].set_path(self.laser.pairing_path)
        laser.check_pairs_button.click()
        self.wait(lambda: laser.worker is None)
        self.assertIn('与工作台交接时不同', laser.status.text())
        self.assertIsNone(laser.pair_check)
        laser_path.write_bytes(self.laser.intrinsics.read_bytes())
        laser.check_pairs_button.click()
        self.wait(lambda: laser.worker is None)
        self.assertEqual(len(laser.pair_check['pairs']), 4)
        laser.pickers['intrinsics_path'].set_path(self.laser.intrinsics)
        self.assertIsNone(laser.intrinsics_binding.expected_sha256)
        self.assertTrue(laser.intrinsics_binding.isHidden())

        bind_and_restore(axis, self.axis.intrinsics, 'axis_intrinsics.json')
        axis.manifest.set_path(self.axis.manifest)
        axis.load_button.click()
        axis.columns.setValue(9); axis.rows.setValue(6); axis.square.setValue(10)
        axis.note.setText('合成台面角度记录')
        for row, entry in enumerate(self.axis.frames.values()):
            axis.table.item(row, 1).setText(str(entry['angle_deg']))
        axis.run_button.click()
        self.wait(lambda: axis.worker is None)
        self.assertIn('与工作台交接时不同', axis.status.text())
        self.assertIsNone(axis.result)

    def test_modified_display_report_blocks_use_until_explicit_reload(self):
        report, path = self.copy_report('laser'); page = LaserCalibrationPage()
        try:
            page.load_report_path(path); summary = page.summary.text()
            sent = []; page.use_in_reconstruction.connect(sent.append)
            path.write_text(path.read_text(encoding='utf-8') + '\n', encoding='utf-8')
            page.use_button.click()
            self.assertEqual(sent, []); self.assertFalse(page.use_button.isEnabled())
            self.assertEqual(page.summary.text(), summary)
            self.assertIn('重新载入', page.status.text())
            page.load_report_path(path); page.use_button.click()
            self.assertEqual(len(sent), 1)
            self.assertEqual(sent[0]['viewer_intrinsics_path'], str(self.laser.intrinsics))
            page.worker = object(); page.refresh_actions()
            self.assertFalse(page.use_button.isEnabled())
        finally:
            page.worker = None; page.close(); page.deleteLater()

    def test_missing_intrinsics_relocation_checks_hash_and_preserves_report(self):
        report, path = self.copy_report('laser')
        report['inputs']['intrinsics']['path'] = str(self.root / 'missing.json')
        path.write_text(json.dumps(report), encoding='utf-8'); before = path.read_bytes()
        wrong = self.root / 'wrong.json'; wrong.write_text('{}')
        page = LaserCalibrationPage()
        try:
            page.load_report_path(path); sent = []; page.use_in_reconstruction.connect(sent.append)
            page.use_button.click(); self.assertEqual(sent, [])
            self.assertFalse(page.relocate_intrinsics_button.isHidden())
            with patch('scanner_app.laser_calibration_page.QFileDialog.getOpenFileName', return_value=(str(wrong), '')):
                page.relocate_intrinsics_button.click()
            self.assertIsNone(page.intrinsics_override)
            with patch('scanner_app.laser_calibration_page.QFileDialog.getOpenFileName', return_value=(str(self.laser.intrinsics), '')):
                page.relocate_intrinsics_button.click()
            page.use_button.click(); self.assertEqual(len(sent), 1)
            self.assertEqual(sent[0]['viewer_intrinsics_path'], str(self.laser.intrinsics))
            self.assertEqual(path.read_bytes(), before)
            page.show_result(sent[0], loaded=True)
            self.assertIsNone(page.intrinsics_override)
        finally:
            page.close(); page.deleteLater()

    def test_new_reports_resolve_matching_relative_intrinsics_after_tree_copy(self):
        for kind, fixture in (('laser', self.laser), ('axis', self.axis)):
            directory = self.root / kind
            source = fixture.intrinsics.parent
            shutil.copytree(source, directory)
            copied = directory / Path(self.reports[kind]['result_path']).relative_to(source)
            result = load_calibration_report(copied, kind)['report']
            resolved = Path(resolve_report_intrinsics(result))
            self.assertTrue(resolved.is_relative_to(directory))
            self.assertEqual(resolved.read_bytes(), fixture.intrinsics.read_bytes())

    def test_invalid_axis_report_leaves_geometry_fields_unchanged(self):
        report, path = self.copy_report('axis')
        report['frames'][0]['frame_id'] = report['frames'][1]['frame_id']
        path.write_text(json.dumps(report), encoding='utf-8')
        dialog = RotaryGeometryDialog(self.axis.manifest, intrinsics_path=self.axis.intrinsics)
        try:
            dialog.point.setText('1, 2, 3'); dialog.reference.setText('12')
            with patch('scanner_app.rotary_geometry_dialog.QFileDialog.getOpenFileName', return_value=(str(path), '')):
                dialog.axis_report_button.click()
            self.assertEqual(dialog.point.text(), '1, 2, 3'); self.assertEqual(dialog.reference.text(), '12')
            self.assertIn('重复', dialog.status.text())
        finally:
            dialog.close(); dialog.deleteLater()

    def test_workspace_axis_handoff_binds_saved_geometry_to_intrinsics_and_manifest(self):
        from scanner_app.reconstruction import prepare_reconstruction
        report, path = self.copy_report('axis')
        bound = bind_saved_report(report, 'axis')
        dialog = RotaryGeometryDialog(self.axis.manifest, intrinsics_path=self.axis.intrinsics, current_axis=bound)
        try:
            dialog.current_axis_button.click()
            self.assertIn('axis.json', dialog.axis_source.text())
            dialog.measurement.setText('合成台面角度记录')
            for row, frame in enumerate(self.axis.frames.values()):
                dialog.table.item(row, 2).setText(str(frame['angle_deg']))
            initial = path.read_bytes()
            path.write_bytes(initial + b'\n')
            dialog.save_button.click()
            self.assertIsNone(dialog.result_path)
            self.assertIn('载入后已变化', dialog.status.text())
            path.write_bytes(initial)
            with patch('scanner_app.rotary_geometry.ROOT', self.root):
                dialog.save_button.click()
            geometry = Path(dialog.result_path)
            payload = json.loads(geometry.read_text(encoding='utf-8'))
            self.assertEqual(payload['rotary_measurement']['axis_calibration']['sha256'], bound['viewer_report_sha256'])
            self.assertEqual(payload['rotary_measurement']['measurement_note'], '合成台面角度记录')
            payload.update(laser_plane=dict(laser_id='line_1', coefficients=[0, 0, 1, -210]),
                           stripe=dict(scan_axis='rows', min_contrast=25))
            geometry.write_text(json.dumps(payload), encoding='utf-8')
            prepare_reconstruction(self.axis.manifest, self.axis.intrinsics, geometry)
            another_intrinsics = self.root / 'another_intrinsics.json'
            another_intrinsics.write_bytes(self.axis.intrinsics.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, '转台几何使用了另一份相机内参'):
                prepare_reconstruction(self.axis.manifest, another_intrinsics, geometry)
            changed_manifest = self.root / 'manifest.jsonl'
            changed_manifest.write_bytes(self.axis.manifest.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, '采集清单已变化'):
                prepare_reconstruction(changed_manifest, self.axis.intrinsics, geometry)
        finally:
            dialog.close(); dialog.deleteLater()

    def test_reconstruction_and_preflight_recheck_handoff_binding_keep_old_cloud(self):
        report, path = self.copy_report('laser')
        bound = bind_saved_report(report, 'laser')
        geometry = self.root / 'geometry.json'
        geometry.write_text(json.dumps(dict(schema_version=1, poses=[dict(frame_id=key,
            image_sha256=row['image_sha256'], source='synthetic', reference_from_camera=np.eye(4).tolist())
            for key, row in self.laser.records.items()])), encoding='utf-8')
        page = ReconstructionPage()
        try:
            page.set_manifest(self.laser.manifest)
            page.pickers['geometry_path'].set_path(geometry)
            page.set_laser_calibration(path, self.laser.intrinsics, bound['viewer_report_sha256'])
            with patch('scanner_app.reconstruction.ROOT', self.root):
                page.run(); self.wait(lambda: page.worker is None)
            previous = page.result
            self.assertIsNotNone(previous, page.status.text()); self.assertGreater(previous['vertex_count'], 0)
            path.write_text(path.read_text(encoding='utf-8') + '\n', encoding='utf-8')
            with patch('scanner_app.reconstruction_check.ROOT', self.root):
                page.check_inputs(); self.wait(lambda: page.worker is None)
            self.assertEqual(page.input_check['status'], 'failed')
            self.assertIn('交接时', json.dumps(page.input_check, ensure_ascii=False))
            with patch('scanner_app.reconstruction.ROOT', self.root):
                page.run(); self.wait(lambda: page.worker is None)
            self.assertIs(page.result, previous); self.assertIn('光平面报告已改变', page.status.text())
        finally:
            page.close(); page.deleteLater()

    def test_work_document_preserves_binding_and_legacy_has_explicit_unbound_state(self):
        import test_work_document as fixture
        from scanner_app.work_document import load_document, validate_document
        fx = fixture.WorkDocumentTests(); fx.setUpClass(); fx.setUp()
        w = fx.w
        try:
            report, path = self.copy_report('laser'); bound = bind_saved_report(report, 'laser')
            page = w.reconstruction_page
            page.set_laser_calibration(path, self.laser.intrinsics, bound['viewer_report_sha256'])
            saved = self.root / 'bound.luma.json'; self.assertTrue(w.work_document.save_to(saved))
            document = load_document(saved)
            self.assertEqual(document['version'], 5)
            page.set_laser_binding(None); w.work_document.apply(document)
            self.assertEqual(page.laser_expected_sha256, bound['viewer_report_sha256'])
            invalid = deepcopy(document); invalid['reconstruction']['laser_calibration_sha256'] = 'bad'
            with self.assertRaises(ValueError): validate_document(invalid)
            legacy = deepcopy(document); legacy['version'] = 3
            legacy['reconstruction'].pop('laser_calibration_sha256')
            for section in ('laser', 'axis'): legacy[section].pop('intrinsics_sha256')
            w.work_document.apply(legacy)
            self.assertIsNone(page.laser_expected_sha256)
            self.assertIn('尚未绑定', page.laser_binding_status.text())
        finally:
            self.wait(lambda: w.session_catalog.worker is None)
            fx.tearDown()


if __name__ == '__main__':
    unittest.main()

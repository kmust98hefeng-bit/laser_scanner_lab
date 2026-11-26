"""Explicit provenance checks never relabel old cloud data as a new reconstruction."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt5.QtWidgets import QApplication
from scanner_app.reconstruction_context import compare_result_inputs, INPUTS
from scanner_app.reconstruction_page import ReconstructionPage
from scanner_app.task_control import checkpoint


class ReconstructionContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(); self.root = Path(self.temporary.name)
        self.inputs, self.paths = {}, {}
        for key, field, label in INPUTS:
            if key == 'laser_calibration': continue
            path = self.root / (key + '.json'); path.write_text(json.dumps({'kind': key}), encoding='utf-8')
            self.paths[field] = str(path)
            self.inputs[key] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        self.report_path = self.root / 'report.json'
        self.result = dict(inputs=self.inputs, result_path=str(self.report_path), source='demo',
            accepted_frames=3, rejected_frames=0, vertex_count=3, created_utc='2026-11-13T00:00:00+00:00')
        self.report_path.write_text(json.dumps(self.result), encoding='utf-8')
        self.result['viewer_report_sha256'] = hashlib.sha256(self.report_path.read_bytes()).hexdigest()
        self.page = ReconstructionPage()
        for key, value in self.paths.items(): self.page.set_path(self.page.inputs[key], value)
        self.page.show_result(deepcopy(self.result), np.array([[1., 2, 3], [4, 5, 6], [7, 8, 9]]))

    def tearDown(self):
        if self.page.worker is not None:
            self.page.worker.cancel_event.set(); self.wait(lambda: self.page.worker is None)
        self.page.deleteLater(); self.app.processEvents(); self.temporary.cleanup()

    def wait(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(predicate())

    def test_identical_content_at_relocated_paths_matches_without_raw_access(self):
        relocated = self.root / 'moved.json'; relocated.write_bytes(Path(self.paths['geometry_path']).read_bytes())
        paths = dict(self.paths, geometry_path=str(relocated))
        outcome = compare_result_inputs(self.result, paths)
        self.assertEqual(outcome['status'], 'matched')
        self.assertTrue(all(row['status'] == 'matched' for row in outcome['checks']))
        self.assertEqual(outcome['checks'][2]['path'], str(relocated))

    def test_content_changes_missing_files_and_optional_input_are_distinguished(self):
        Path(self.paths['geometry_path']).write_text('changed', encoding='utf-8')
        Path(self.paths['intrinsics_path']).unlink()
        outcome = compare_result_inputs(self.result, dict(self.paths, laser_calibration_path='new_laser.json'))
        self.assertEqual([row['status'] for row in outcome['checks']], ['matched', 'unknown', 'different', 'different'])
        self.assertEqual(outcome['status'], 'different')
        outcome = compare_result_inputs(self.result, {})
        self.assertEqual(outcome['checks'][0]['message'], '当前未选择此输入')
        old = deepcopy(self.result); old['inputs'].pop('intrinsics')
        outcome = compare_result_inputs(old, self.paths)
        self.assertIn('缺少有效输入哈希', outcome['checks'][1]['message'])

    def test_report_change_or_missing_binding_is_not_accepted(self):
        with self.assertRaises(ValueError): compare_result_inputs(dict(self.result, viewer_report_sha256=None), self.paths)
        self.report_path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '报告已改变'): compare_result_inputs(self.result, self.paths)

    def test_report_modified_during_comparison_is_rejected(self):
        def progress(done, total, message):
            if done == 3: self.report_path.write_bytes(b'changed during comparison')
        with self.assertRaisesRegex(ValueError, '报告在核对期间改变'):
            compare_result_inputs(self.result, self.paths, on_progress=progress)

    def test_qt_check_preserves_cloud_and_measurement_and_input_change_invalidates(self):
        page = self.page; original = page.preview.points
        marker = dict(indices=[0]); page.show_measurement(marker)
        self.assertIn('尚未核对', page.result_context.text())
        page.compare_inputs_button.click(); self.wait(lambda: page.worker is None)
        self.assertEqual(page.context_comparison['status'], 'matched')
        self.assertIs(page.preview.points, original); self.assertIs(page.measurement, marker)
        page.context_details_button.click(); self.assertFalse(page.context_details.isHidden())
        self.assertIn(self.paths['manifest_path'], page.context_details.toPlainText())
        page.set_path(page.geometry_path, self.root / 'new_geometry.json')
        self.assertIsNone(page.context_comparison); self.assertIn('未重新计算', page.result_context.text())
        self.assertIs(page.preview.points, original); self.assertTrue(page.context_details.isHidden())

    def test_late_comparison_cannot_apply_to_changed_inputs(self):
        entered, release = Event(), Event()
        outcome = compare_result_inputs(self.result, self.paths)
        def slow(*args): entered.set(); release.wait(5); return outcome
        with patch('scanner_app.reconstruction_context.compare_result_inputs', side_effect=slow):
            page = self.page; page.compare_inputs_button.click(); self.assertTrue(entered.wait(2))
            page.set_path(page.manifest_path, self.root / 'different.jsonl')
            release.set(); self.wait(lambda: page.worker is None)
        self.assertIsNone(page.context_comparison); self.assertIn('输入选择已改变', page.result_context.text())

    def test_cancel_then_retry_and_report_failure_preserve_result(self):
        entered = Event(); page = self.page; previous = page.result
        def slow(result, paths, event, progress): entered.set(); event.wait(5); checkpoint(event)
        with patch('scanner_app.reconstruction_context.compare_result_inputs', side_effect=slow):
            page.compare_inputs_button.click(); self.assertTrue(entered.wait(2))
            page.progress.request_cancel(); self.wait(lambda: page.worker is None)
        self.assertIn('已取消', page.result_context.text()); self.assertIs(page.result, previous)
        page.compare_inputs_button.click(); self.wait(lambda: page.worker is None)
        self.assertEqual(page.context_comparison['status'], 'matched')
        self.report_path.write_bytes(b'changed')
        page.compare_inputs_button.click(); self.wait(lambda: page.worker is None)
        self.assertIsNone(page.context_comparison); self.assertIn('报告已改变', page.result_context.text())
        self.assertIs(page.result, previous)

    def test_actual_reconstruction_report_reopens_and_matches_its_inputs(self):
        import test_scanner_reconstruction as fixture
        fx = fixture.ReconstructionTests(); fx.setUp(); self.addCleanup(fx.doCleanups)
        result = fx.reconstruct(); page = self.page
        page.set_path(page.manifest_path, fx.manifest)
        page.set_path(page.intrinsics_path, fx.intrinsics)
        page.set_path(page.geometry_path, fx.geometry)
        self.assertTrue(page.load_report_path(result['result_path']))
        self.wait(lambda: page.worker is None)
        self.assertIn('尚未核对', page.result_context.text())
        points = page.preview.points
        page.compare_inputs_button.click(); self.wait(lambda: page.worker is None)
        self.assertEqual(page.context_comparison['status'], 'matched')
        self.assertIs(page.preview.points, points)
        page.result = None; page.refresh_buttons()
        self.assertTrue(page.context_panel.isHidden()); self.assertIsNone(page.context_comparison)

    def test_reopened_result_restores_verified_inputs_and_clears_unrelated_laser(self):
        import test_scanner_reconstruction as fixture
        fx = fixture.ReconstructionTests(); fx.setUp(); self.addCleanup(fx.doCleanups)
        result = fx.reconstruct()
        page = self.page
        page.set_laser_calibration(self.root / 'other_laser.json', expected_sha256='a' * 64)
        self.assertTrue(page.load_report_path(result['result_path']))
        self.wait(lambda: page.worker is None)
        points = page.preview.points
        page.restore_inputs_button.click()
        self.wait(lambda: page.worker is None)
        self.assertEqual(page.manifest_path.text(), str(fx.manifest))
        self.assertEqual(page.intrinsics_path.text(), str(fx.intrinsics))
        self.assertEqual(page.geometry_path.text(), str(fx.geometry))
        self.assertEqual(page.laser_calibration_path.text(), '')
        self.assertIsNone(page.laser_expected_sha256)
        self.assertIs(page.preview.points, points)
        self.assertIn('报告输入已载入', page.result_context.text())

    def test_restore_is_atomic_and_binds_the_reported_laser_hash(self):
        page = self.page
        laser = self.root / 'laser.json'; laser.write_bytes(b'calibration')
        digest = hashlib.sha256(laser.read_bytes()).hexdigest()
        result = deepcopy(self.result)
        result['inputs']['laser_calibration'] = dict(path=str(laser), sha256=digest)
        self.report_path.write_text(json.dumps(result), encoding='utf-8')
        result['viewer_report_sha256'] = hashlib.sha256(self.report_path.read_bytes()).hexdigest()
        page.show_result(result, page.preview.points)
        page.set_laser_calibration(self.root / 'draft_laser.json', expected_sha256='b' * 64)
        page.set_manifest(self.root / 'draft_manifest.jsonl')
        before = {key: field.text() for key, field in page.inputs.items()}
        laser.write_bytes(b'changed')
        page.restore_inputs_button.click()
        self.wait(lambda: page.worker is None)
        self.assertEqual({key: field.text() for key, field in page.inputs.items()}, before)
        self.assertEqual(page.laser_expected_sha256, 'b' * 64)
        self.assertIn('光平面报告 不一致', page.result_context.text())
        self.assertFalse(page.context_details.isHidden())
        laser.write_bytes(b'calibration')
        page.restore_inputs_button.click()
        self.wait(lambda: page.worker is None)
        self.assertEqual(page.manifest_path.text(), self.paths['manifest_path'])
        self.assertEqual(page.laser_calibration_path.text(), str(laser))
        self.assertEqual(page.laser_expected_sha256, digest)

    def test_late_cancel_does_not_replace_inputs(self):
        page = self.page
        draft = self.root / 'draft.jsonl'
        page.set_manifest(draft)
        outcome = compare_result_inputs(self.result, self.paths)

        def cancel_after_read(result, paths, event, progress):
            event.set()
            return outcome

        with patch('scanner_app.reconstruction_context.compare_result_inputs', side_effect=cancel_after_read):
            page.restore_inputs_button.click()
            self.wait(lambda: page.worker is None)
        self.assertEqual(page.manifest_path.text(), str(draft))
        self.assertIsNone(page.context_comparison)
        self.assertIn('已取消', page.result_context.text())


if __name__ == '__main__': unittest.main()

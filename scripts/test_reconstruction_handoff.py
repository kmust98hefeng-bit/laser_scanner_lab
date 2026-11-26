"""Saved reconstruction -> verified preview -> retry, without hardware access."""
from copy import deepcopy
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt5.QtWidgets import QApplication
from scanner_app.cloud_io import hash_file, load_result, read_result_report
from scanner_app.reconstruction_page import ReconstructionPage, ReconstructionWorker
from scanner_app.task_control import TaskCancelled
import test_scanner_reconstruction as fixture


class ReconstructionHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.fx = fixture.ReconstructionTests(); self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.raw = self.fx.reconstruct()
        self.path = Path(self.raw['result_path'])

    def wait(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.app.processEvents()
        self.assertTrue(predicate())

    def page(self):
        page = ReconstructionPage()
        page.manifest_path.setText(str(self.fx.manifest))
        page.intrinsics_path.setText(str(self.fx.intrinsics))
        page.geometry_path.setText(str(self.fx.geometry))
        report, preview = load_result(self.path)
        page.show_result(report, preview)
        self.addCleanup(page.deleteLater)
        self.addCleanup(page.close)
        return page

    def test_new_worker_binds_same_report_and_cloud_bytes_as_reopen(self):
        worker = ReconstructionWorker({}); completed, errors = [], []
        worker.completed.connect(lambda report, preview: completed.append((report, preview)))
        worker.failed.connect(errors.append)
        with patch('scanner_app.reconstruction.run_reconstruction', return_value=self.raw):
            worker.start(); self.wait(lambda: not worker.isRunning())
        self.assertEqual(errors, [])
        actual, preview = completed[0]; reopened, other = load_result(self.path)
        self.assertEqual(actual, reopened)
        self.assertEqual(actual['viewer_report_sha256'], hash_file(self.path))
        np.testing.assert_array_equal(preview['points'], other['points'])
        worker.deleteLater()

    def test_changed_saved_report_rejected_before_display_and_old_result_preserved(self):
        page = self.page(); previous = page.result
        altered = deepcopy(self.raw); altered['camera_serial'] = 'OTHER-CAMERA'
        self.path.write_text(json.dumps(altered), encoding='utf-8')
        with patch('scanner_app.reconstruction.run_reconstruction', return_value=self.raw):
            page.run(); self.wait(lambda: page.worker is None)
        self.assertIs(page.result, previous)
        self.assertIn('写出后内容发生变化', page.status.text())
        self.assertFalse(page.retry_saved_button.isHidden())
        page.retry_saved_button.click(); self.wait(lambda: page.worker is None)
        self.assertIs(page.result, previous)
        self.assertIn('写出后内容发生变化', page.status.text())

    def test_preview_failure_preserves_cloud_and_measurement_and_retry_recovers(self):
        page = self.page(); previous = page.result
        points = page.preview.points.copy()
        page.preview.selection = [0, 1]
        second = self.fx.reconstruct(); cloud = Path(second['ply_path']); original = cloud.read_bytes()
        cloud.write_bytes(b'broken')
        with patch('scanner_app.reconstruction.run_reconstruction', return_value=second):
            page.run(); self.wait(lambda: page.worker is None)
        self.assertIs(page.result, previous)
        np.testing.assert_array_equal(page.preview.points, points)
        self.assertEqual(page.preview.selection, [0, 1])
        self.assertEqual(page.saved_result_path, second['result_path'])
        self.assertFalse(page.retry_saved_button.isHidden())
        self.assertTrue(page.retry_saved_button.isEnabled())
        page.retry_saved_button.click(); self.wait(lambda: page.worker is None)
        self.assertIs(page.result, previous)
        self.assertEqual(page.saved_result_path, second['result_path'])
        cloud.write_bytes(original)
        page.retry_saved_button.click(); self.wait(lambda: page.worker is None)
        self.assertEqual(page.result['result_path'], second['result_path'])
        self.assertIsNone(page.saved_result_path)
        self.assertTrue(page.retry_saved_button.isHidden())

    def test_cancel_after_saved_before_binding_keeps_result_and_offers_retry(self):
        page = self.page(); previous = page.result
        def compute(**options):
            options['cancel_event'].set()
            return self.raw
        with patch('scanner_app.reconstruction.run_reconstruction', side_effect=compute):
            page.run(); self.wait(lambda: page.worker is None)
        self.assertIs(page.result, previous)
        self.assertIn('已保存', page.status.text())
        self.assertEqual(page.saved_result_path, self.raw['result_path'])
        page.retry_saved_button.click(); self.wait(lambda: page.worker is None)
        self.assertTrue(page.result['viewer_reopened'])

    def test_cancel_during_preview_preserves_previous_result(self):
        page = self.page(); previous = page.result
        with patch('scanner_app.reconstruction.run_reconstruction', return_value=self.raw), \
             patch('scanner_app.reconstruction_page.read_result_cloud', side_effect=TaskCancelled):
            page.run(); self.wait(lambda: page.worker is None)
        self.assertIs(page.result, previous)
        self.assertIn('预览读取已取消', page.status.text())
        self.assertTrue(page.retry_saved_button.isEnabled())

    def test_saved_viewer_fields_cannot_override_current_integrity_or_notice(self):
        altered = deepcopy(self.raw)
        altered.update(viewer_notice='untrusted', viewer_reopened=True,
                       viewer_integrity='legacy_without_hash', viewer_report_sha256='0' * 64)
        self.path.write_text(json.dumps(altered), encoding='utf-8')
        bound = read_result_report(self.path, expected_result=self.raw)
        self.assertEqual(bound['viewer_report_sha256'], hash_file(self.path))
        report, _ = load_result(self.path)
        self.assertEqual(report['viewer_integrity'], 'verified')
        self.assertNotIn('viewer_notice', report)
        self.assertNotIn('viewer_reopened', report)

    def test_work_document_restore_clears_saved_retry_without_device_commands(self):
        import test_work_document as documents
        fx = documents.WorkDocumentTests(); fx.setUpClass(); fx.setUp()
        try:
            page = fx.w.reconstruction_page
            document = fx.w.work_document.snapshot()
            page.show_saved_unopened(self.raw['result_path'], '预览读取已取消')
            fx.mocks[2].reset_mock(); fx.mocks[3].reset_mock()
            fx.w.work_document.apply(document)
            self.assertIsNone(page.saved_result_path)
            self.assertTrue(page.retry_saved_button.isHidden())
            fx.mocks[2].assert_not_called(); fx.mocks[3].assert_not_called()
            self.wait(lambda: fx.w.session_catalog.worker is None)
        finally:
            fx.tearDown()


if __name__ == '__main__':
    unittest.main()

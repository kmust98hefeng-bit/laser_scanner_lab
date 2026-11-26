"""Scan handoff verifies current evidence and never replays acquisition."""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
from scanner_app.scan_job import ScanJob, ScanPlan, run_scan, job_lease
from scanner_app.scan_review import review_scan
from scanner_app.scan_page import ScanPage
from scanner_app.task_control import checkpoint
import test_scan_job as fixture


class ScanReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.job = ScanJob.create(ScanPlan('demo', 'TEST', (16, 12), (0., 10.), 2000., 0., settle_s=.1), self.root)
        run_scan(self.job, fixture.Stage(), fixture.Camera(), Event())
        self.records = self.job.committed()
        self.path = self.job.directory / 'scan_job.json'
        self.camera = Mock(); self.page = ScanPage(self.camera, demo=True)
        self.page.loaded(self.job, self.records); self.sent = []
        self.page.use_manifest.connect(self.sent.append)
        self.release = Event()

    def wait(self):
        deadline = time.monotonic() + 5
        while self.page.worker is not None and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertIsNone(self.page.worker)

    def tearDown(self):
        self.release.set(); self.wait()
        self.assertFalse(self.camera.mock_calls)
        self.page.close(); self.page.deleteLater(); self.app.processEvents()
        self.temp.cleanup()

    def test_handoff_rejects_changed_image_then_retry_succeeds_without_acquisition(self):
        image = self.job.directory / self.records[0]['image_relative_path']; original = image.read_bytes()
        image.write_bytes(b'damaged')
        self.page.send_to_reconstruction(); self.assertFalse(self.sent); self.wait()
        self.assertFalse(self.sent); self.assertFalse(self.page.records_current)
        self.assertEqual(self.page.records, self.records)
        self.assertIn('待复核', self.page.table.item(0, 3).text())
        self.assertIn('站点待复核', self.page.start_button.text())
        image.write_bytes(original)
        self.page.send_to_reconstruction(); self.wait()
        self.assertEqual(self.sent, [str(self.job.directory / 'manifest.jsonl')])
        self.assertTrue(self.page.records_current); self.assertIn('最近核对 UTC', self.page.verification_label.text())

    def test_recheck_refreshes_partial_counts_and_empty_handoff_does_not_transfer(self):
        manifest = self.job.directory / 'manifest.jsonl'; original = manifest.read_bytes()
        manifest.write_bytes(original.splitlines(keepends=True)[0])
        self.page.review_button.click(); self.wait()
        self.assertEqual(len(self.page.records), 1); self.assertFalse(self.sent)
        self.assertEqual(self.page.table.item(1, 3).text(), '待采集')
        manifest.write_bytes(b'')
        self.page.send_to_reconstruction(); self.wait()
        self.assertFalse(self.sent); self.assertEqual(self.page.records, [])
        self.assertIn('没有已保存站点', self.page.verification_label.text())

    def test_plan_identity_change_requires_explicit_reopen(self):
        value = json.loads(self.path.read_text())
        plan = replace(self.job.plan, exposure_us=3000.)
        value['plan']['exposure_us'] = plan.exposure_us; value['plan_sha256'] = plan.digest
        self.path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, '当前显示的计划不同'):
            review_scan(self.path, 'demo', expected=self.job)
        self.page.send_to_reconstruction(); self.wait()
        self.assertFalse(self.sent); self.assertIs(self.page.job, self.job)
        self.assertIn('重新打开任务', self.page.status.text())

    def test_manifest_and_earlier_raw_changes_during_review_are_rejected(self):
        manifest = self.job.directory / 'manifest.jsonl'; original = manifest.read_bytes()
        def alter_manifest(done, total, message):
            if done == 1: manifest.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, '核对期间变化'):
            review_scan(self.path, 'demo', progress=alter_manifest)
        manifest.write_bytes(original)
        image = self.job.directory / self.records[0]['image_relative_path']
        def alter_image(done, total, message):
            if done == 1: image.write_bytes(b'changed after its own hash check')
        with self.assertRaisesRegex(ValueError, '核对期间变化'):
            review_scan(self.path, 'demo', progress=alter_image)

    def test_cancel_keeps_ui_responsive_and_prevents_handoff_then_can_retry(self):
        entered, responsive = Event(), []
        original = ScanJob.committed
        def slow(job, cancel_event=None, progress=None):
            entered.set(); self.release.wait(4); checkpoint(cancel_event)
            return original(job, cancel_event, progress)
        with patch.object(ScanJob, 'committed', slow):
            self.page.send_to_reconstruction(); self.assertTrue(entered.wait(2))
            QTimer.singleShot(0, lambda: responsive.append(True)); self.app.processEvents()
            self.assertTrue(responsive); self.assertFalse(self.page.review_button.isEnabled())
            self.page.progress.request_cancel(); self.release.set(); self.wait()
        self.assertFalse(self.sent); self.assertEqual(self.page.records, self.records)
        self.page.send_to_reconstruction(); self.wait(); self.assertEqual(len(self.sent), 1)

    def test_mode_lease_and_closing_never_transfer(self):
        with self.assertRaisesRegex(ValueError, '各自窗口'):
            review_scan(self.path, 'hardware')
        with job_lease(self.job.directory):
            with self.assertRaisesRegex(RuntimeError, '另一个窗口'):
                review_scan(self.path, 'demo')
        self.page.send_to_reconstruction(); self.page.set_closing(); self.wait()
        self.assertFalse(self.sent)

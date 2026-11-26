"""Persisted attempts never substitute for verified raw commits or current device state."""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication
from scanner_app.scan_job import ScanJob, ScanPlan, run_scan
from scanner_app.scan_history import read_scan_history, history_summary
from scanner_app.scan_history_dialog import ScanHistoryDialog
from scanner_app.scan_page import ScanPage
from scanner_app.task_control import TaskCancelled
import test_scan_job as fixtures


class ScanHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.plan = ScanPlan('demo', 'TEST', (16, 12), (0., 10.), 2000., 0., settle_s=.1)
        self.job = ScanJob.create(self.plan, self.root)

    def test_cancel_resume_history_survives_reopen_without_replaying_motion(self):
        cancel = Event()
        def progress(done, total, message):
            if done == 1: cancel.set()
        first = run_scan(self.job, fixtures.Stage(), fixtures.Camera(), cancel, progress)
        second = run_scan(self.job, fixtures.Stage(), fixtures.Camera(), Event())
        before = {p: p.read_bytes() for p in self.job.directory.glob('attempt_*.jsonl')}
        history = read_scan_history(ScanJob.load(self.job.directory / 'scan_job.json'))
        self.assertEqual([item['status'] for item in history], ['completed', 'cancelled'])
        self.assertEqual(history[0]['resume_from'], 1)
        self.assertEqual(history[0]['committed'], 2)
        self.assertEqual(history[1]['committed'], 1)
        self.assertTrue(all(item['identity'] == 'job_and_plan' for item in history))
        self.assertIn('不是当前设备状态', history_summary(history))
        for p, content in before.items(): self.assertEqual(p.read_bytes(), content)
        page = ScanPage(camera=None, demo=True)
        try:
            page.open_job(self.job.directory / 'scan_job.json')
            deadline = time.monotonic() + 3
            while page.worker is not None and time.monotonic() < deadline:
                self.app.processEvents(); time.sleep(.01)
            self.assertIsNone(page.worker)
            self.assertEqual(len(page.records), 2)
            self.assertEqual(len(page.history), 2)
            self.assertTrue(page.history_button.isEnabled())
            self.assertFalse(page.start_button.isEnabled())
            self.assertIn('站点已采齐', page.start_button.text())
            self.assertIn('全部站点原图已核对', page.readiness.text())
        finally:
            page.close()

    def write_attempt(self, values, tail=b''):
        path = self.job.directory / 'attempt_fixture.jsonl'
        path.write_bytes(b''.join((json.dumps(value)+'\n').encode() for value in values) + tail)
        return path

    def started(self):
        return dict(phase='started', utc='2026-11-13T00:00:00+00:00', plan_sha256=self.plan.digest,
                    job_id=self.job.job_id, resume_from=0)

    def test_no_finished_or_partial_tail_is_unknown_not_success(self):
        path = self.write_attempt([self.started(),dict(phase='positioning',station=1)],b'{"phase":"finished"')
        history = read_scan_history(self.job)
        self.assertEqual(history[0]['status'], 'unfinished')
        self.assertIsNone(history[0]['committed'])
        self.assertIsNone(history[0]['stop'])
        self.assertEqual(history[0]['last_station'], 1)
        self.assertTrue(history[0]['incomplete_tail'])
        dialog = ScanHistoryDialog(history)
        try:
            self.assertIn('未记录停止快照', dialog.details.toPlainText())
        finally:
            dialog.close()

    def test_foreign_task_and_malformed_record_stay_visible_as_invalid(self):
        started = self.started(); started['job_id'] = '0' * 32
        self.write_attempt([started])
        self.assertEqual(read_scan_history(self.job)[0]['status'], 'invalid')
        self.write_attempt([self.started()], b'bad json\n')
        self.assertEqual(read_scan_history(self.job)[0]['status'], 'invalid')
        started.pop('job_id'); self.write_attempt([started])
        history = read_scan_history(self.job)
        self.assertEqual(history[0]['identity'], 'plan_only')
        self.assertIn('旧记录', history_summary(history))

    def test_failed_stop_snapshot_and_cleanup_errors_are_visible(self):
        stage = fixtures.Stage()
        stage.stop_and_verify = lambda: dict(disabled=False, stationary=False, alarm=0)
        result = run_scan(self.job, stage, fixtures.Camera(), Event())
        history = read_scan_history(self.job)
        self.assertEqual(history[0]['status'], 'stop_unverified')
        self.assertTrue(history[0]['cleanup_errors'])
        dialog = ScanHistoryDialog(history)
        try:
            self.assertIn('停止末态未确认', dialog.details.toPlainText())
            self.assertIn('撤能 否 · 静止 否', dialog.details.toPlainText())
        finally:
            dialog.close()

    def test_invalid_finished_count_and_cancel_are_rejected(self):
        self.write_attempt([self.started(),dict(phase='finished',status='completed',committed=1,total=2)])
        self.assertEqual(read_scan_history(self.job)[0]['status'], 'invalid')
        event = Event(); event.set()
        with self.assertRaises(TaskCancelled): read_scan_history(self.job,cancel_event=event)


if __name__ == '__main__': unittest.main()

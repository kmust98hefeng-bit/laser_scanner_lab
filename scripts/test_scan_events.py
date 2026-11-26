"""Attempt timeline preserves evidence and stays responsive during refresh."""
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
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QDialog
from scanner_app.scan_job import ScanJob, ScanPlan, run_scan
from scanner_app.scan_history import read_scan_history
from scanner_app.scan_events import read_scan_events
from scanner_app.scan_events_dialog import ScanEventsDialog
from scanner_app.scan_history_dialog import ScanHistoryDialog
from scanner_app.task_control import checkpoint, TaskCancelled
import test_scan_job as fixtures


class ScanEventsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = ScanJob.create(ScanPlan('demo', 'TEST', (16, 12), (0., 10.), 2000., 0., settle_s=.1), self.root)
        result = run_scan(self.job, fixtures.Stage(), fixtures.Camera(), Event())
        self.path = Path(result['journal_path'])

    def wait(self, condition, timeout=4):
        end = time.monotonic() + timeout
        while not condition() and time.monotonic() < end:
            self.app.processEvents(); time.sleep(.005)
        self.assertTrue(condition())

    def dialog(self):
        d = ScanEventsDialog(self.job, self.path); d.show()
        self.addCleanup(lambda: self.close(d))
        self.wait(lambda: d.snapshot is not None and d.worker is None)
        return d

    def close(self, d):
        d.close(); self.wait(lambda: d.worker is None); d.deleteLater(); self.app.processEvents()

    def test_snapshot_matches_actual_execution_bytes_and_summary(self):
        raw = self.path.read_bytes()
        result = read_scan_events(self.job, self.path)
        self.assertEqual(result['status'], read_scan_history(self.job)[0]['status'])
        self.assertEqual(result['sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual([e['value'] for e in result['events']], [json.loads(line) for line in raw.splitlines()])
        self.assertEqual([e['line'] for e in result['events']], list(range(1, len(result['events']) + 1)))
        self.assertEqual(self.path.read_bytes(), raw)

    def test_invalid_and_incomplete_journals_remain_visible_without_success(self):
        values = [json.loads(line) for line in self.path.read_bytes().splitlines()]
        self.path.write_bytes(b''.join((json.dumps(x)+'\n').encode() for x in values[:-1]) + b'{"phase":')
        result = read_scan_events(self.job, self.path)
        self.assertEqual(result['status'], 'unfinished'); self.assertTrue(result['incomplete_tail'])
        self.assertIsNone(result['stop']); self.assertEqual(len(result['events']), len(values)-1)
        self.path.write_bytes(self.path.read_bytes() + b'broken}\n')
        self.assertEqual(read_scan_events(self.job, self.path)['status'], 'invalid')
        values[0]['job_id'] = '0' * 32
        self.path.write_text(json.dumps(values[0])+'\n', encoding='utf-8')
        result = read_scan_events(self.job, self.path)
        self.assertEqual(result['status'], 'invalid'); self.assertEqual(len(result['events']), 1)
        self.assertIn('另一个', result['error'])

    def test_limits_cancellation_and_file_changes_refuse_snapshot(self):
        outside = self.root / 'attempt_other.jsonl'; outside.write_bytes(self.path.read_bytes())
        with self.assertRaisesRegex(ValueError, '目录'): read_scan_events(self.job, outside)
        event = Event(); event.set()
        with self.assertRaises(TaskCancelled): read_scan_events(self.job, self.path, event)
        from scanner_app.scan_events import _parse_attempt
        def change(*args, **kwargs):
            result = _parse_attempt(*args, **kwargs)
            with self.path.open('ab') as f: f.write(b'\n')
            return result
        with patch('scanner_app.scan_events._parse_attempt', side_effect=change):
            with self.assertRaisesRegex(ValueError, '变化'): read_scan_events(self.job, self.path)
        with self.path.open('wb') as f: f.truncate(20*1024*1024+1)
        with self.assertRaisesRegex(ValueError, '20 MB'): read_scan_events(self.job, self.path)

    def test_ui_filter_copy_page_and_refresh_error_keep_previous_snapshot(self):
        d = self.dialog(); original = d.snapshot
        d.filter.setCurrentIndex(d.filter.findData('committed'))
        self.assertEqual(d.table.rowCount(), 2); self.assertEqual(d.table.item(0, 2).text(), '1')
        d.copy_button.click(); self.assertEqual(json.loads(self.app.clipboard().text())['phase'], 'committed')
        self.path.rename(self.path.with_suffix('.missing'))
        d.reload_button.click(); self.wait(lambda: d.worker is None)
        self.assertIs(d.snapshot, original); self.assertIn('保留上次快照', d.status.text())
        self.path.with_suffix('.missing').rename(self.path)
        d.reload_button.click(); self.wait(lambda: d.worker is None)
        self.assertIn('记录状态：完成', d.status.text())
        d.snapshot['events'] = [dict(line=i+1, value=dict(phase='positioning', station=i, utc='original')) for i in range(405)]
        d.filter.setCurrentIndex(0)
        self.assertEqual(d.table.rowCount(), 200); d.next.click(); d.next.click()
        self.assertEqual(d.table.rowCount(), 5); self.assertEqual(d.table.item(0,0).text(), '401')
        self.assertFalse(d.next.isEnabled()); d.previous.click(); self.assertEqual(d.table.item(0,0).text(), '201')

    def test_slow_refresh_cancel_close_wait_and_no_partial_result_publish(self):
        d = self.dialog(); original = d.snapshot
        entered, release = Event(), Event(); ticks = []
        timer = QTimer(); timer.setInterval(5); timer.timeout.connect(lambda: ticks.append(1)); timer.start()
        def slow(*args):
            entered.set(); release.wait(3)
            return read_scan_events(*args)
        with patch('scanner_app.scan_events_dialog.read_scan_events', side_effect=slow):
            d.reload_button.click(); self.wait(entered.is_set)
            d.progress.request_cancel(); self.wait(lambda: len(ticks) > 2)
            self.assertIsNotNone(d.worker); self.assertIs(d.snapshot, original)
            d.done(QDialog.Rejected); d.done(QDialog.Accepted)
            self.assertEqual(d.pending_done, QDialog.Rejected); self.assertTrue(d.isVisible())
            release.set(); self.wait(lambda: d.worker is None)
        timer.stop(); self.assertFalse(d.isVisible()); self.assertIs(d.snapshot, original)

    def test_cancel_after_result_signal_before_finish_does_not_replace_snapshot(self):
        d = self.dialog(); original = d.snapshot
        d.reload(); d.worker.loaded.connect(lambda _: d.worker.cancel_event.set())
        self.wait(lambda: d.worker is None)
        self.assertIs(d.snapshot, original); self.assertIn('取消', d.status.text())

    def test_history_entry_opens_selected_attempt_and_invalid_raw_event_is_readable(self):
        history = read_scan_history(self.job)
        h = ScanHistoryDialog(history, job=self.job)
        seen = []
        with patch.object(ScanEventsDialog, 'exec_', lambda d: seen.append((d.job.job_id, str(d.path)))):
            h.events_button.click()
        h.close(); h.deleteLater()
        self.assertEqual(seen, [(self.job.job_id, str(self.path))])
        self.path.write_text('[]\n', encoding='utf-8')
        d = self.dialog()
        self.assertIn('记录无效', d.status.text()); self.assertEqual(d.details.toPlainText(), '[]')


if __name__ == '__main__': unittest.main()

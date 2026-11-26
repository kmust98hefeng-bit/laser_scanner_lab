"""Local support snapshots: readable filters, frozen state and failed-write preservation."""
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication
from scanner_app.diagnostics import write_diagnostics, MAX_EVENTS, MAX_MESSAGE_CHARS
from scanner_app.task_control import TaskCancelled
import test_work_document as fixture


class DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.fx = fixture.WorkDocumentTests(); self.fx.setUpClass(); self.fx.setUp()
        self.w = self.fx.w
        self.addCleanup(self.fx.tearDown)

    def wait(self, condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(condition())

    def test_filter_pause_and_copy_do_not_stop_recording_or_filter_export_snapshot(self):
        w = self.w
        w.log('error', 'camera disconnected\n请检查连接'); w.log('info', 'other status')
        w.log_level.setCurrentIndex(w.log_level.findData('error')); w.log_search.setText('camera')
        w.log_pause.setChecked(True)
        frozen = w.full_log.toPlainText()
        w.log('error', 'camera new failure'); w.refresh_log_view()
        self.assertEqual(w.full_log.toPlainText(), frozen)
        w.log_copy_button.click(); self.assertEqual(self.app.clipboard().text(), frozen)
        snapshot = w.diagnostics()
        self.assertIn('camera new failure', [r['message'] for r in snapshot['recent_events']])
        self.assertIn('other status', [r['message'] for r in snapshot['recent_events']])
        w.log_pause.setChecked(False)
        self.assertIn('new failure', w.full_log.toPlainText())
        self.assertNotIn('other status', w.full_log.toPlainText())

    def test_event_limits_and_diagnostic_state_are_explicit_and_independent(self):
        w = self.w
        for index in range(MAX_EVENTS + 4): w.log('info', f'event {index}')
        w.log('warning', '长' * (MAX_MESSAGE_CHARS + 10))
        snapshot = w.diagnostics()
        self.assertEqual(len(snapshot['recent_events']), MAX_EVENTS)
        self.assertEqual(snapshot['event_retention']['retained'], MAX_EVENTS)
        self.assertGreater(snapshot['event_retention']['omitted'], 0)
        self.assertEqual(len(snapshot['recent_events'][-1]['message']), MAX_MESSAGE_CHARS)
        self.assertIn('截断', snapshot['recent_events'][-1]['message'])
        w.camera_state['test_change'] = 'later'
        self.assertNotIn('test_change', snapshot['camera'])
        self.assertFalse(snapshot['raw_images_included'])
        self.assertNotIn('recent_events', w.diagnostics(include_events=False))

    def test_export_failures_and_cancellation_preserve_destination_and_remove_temporary(self):
        path = self.fx.root / 'report.json'; path.write_bytes(b'previous')
        snapshot = self.w.diagnostics()
        with self.assertRaises(FileExistsError): write_diagnostics(path, snapshot)
        with patch('scanner_app.diagnostics.os.fsync', side_effect=OSError('disk full')):
            with self.assertRaises(OSError): write_diagnostics(path, snapshot, overwrite=True)
        with patch('scanner_app.diagnostics.os.replace', side_effect=OSError('locked')):
            with self.assertRaises(OSError): write_diagnostics(path, snapshot, overwrite=True)
        cancel = Event()
        def cancel_at_sync(fd): cancel.set()
        with patch('scanner_app.diagnostics.os.fsync', side_effect=cancel_at_sync):
            with self.assertRaises(TaskCancelled): write_diagnostics(path, snapshot, overwrite=True, cancel_event=cancel)
        self.assertEqual(path.read_bytes(), b'previous')
        self.assertEqual(list(self.fx.root.glob('.luma_diagnostics_*')), [])
        result = write_diagnostics(path, snapshot, overwrite=True)
        self.assertEqual(json.loads(path.read_bytes()), snapshot)
        self.assertEqual(len(result['sha256']), 64)

    def test_async_export_captures_click_time_and_keeps_ui_responsive(self):
        w = self.w; entered, release = Event(), Event(); destination = self.fx.root / 'diagnostics.json'
        original = write_diagnostics
        def slow(path, snapshot, **options):
            entered.set()
            if not release.wait(5): raise RuntimeError('test timeout')
            return original(path, snapshot, **options)
        w.log('warning', 'before export')
        with patch('scanner_app.diagnostics.write_diagnostics', side_effect=slow):
            self.assertTrue(w.export_diagnostics_to(destination)); self.assertTrue(entered.wait(2))
            self.assertFalse(w.diagnostic_export_button.isEnabled())
            w.camera_state['later_state'] = True; w.log('error', 'after export')
            w.log_search.setText('after export'); self.app.processEvents()
            self.assertIn('after export', w.full_log.toPlainText())
            release.set(); self.wait(lambda: w.diagnostic_export_worker is None)
        saved = json.loads(destination.read_bytes())
        self.assertIn('before export', [r['message'] for r in saved['recent_events']])
        self.assertNotIn('after export', [r['message'] for r in saved['recent_events']])
        self.assertNotIn('later_state', saved['camera'])
        self.assertEqual(w.diagnostic_export_path.text(), str(destination))

    def test_ui_export_failure_retains_previous_success_path_and_allows_retry(self):
        w = self.w; path = self.fx.root / 'diagnostics.json'
        w.export_diagnostics_to(path); self.wait(lambda: w.diagnostic_export_worker is None)
        previous = path.read_bytes()
        with patch('scanner_app.diagnostics.os.fsync', side_effect=OSError('disk full')):
            w.export_diagnostics_to(path, overwrite=True); self.wait(lambda: w.diagnostic_export_worker is None)
        self.assertEqual(path.read_bytes(), previous)
        self.assertIn('未导出', w.diagnostic_export_status.text())
        self.assertEqual(w.diagnostic_export_path.text(), str(path))
        self.assertTrue(w.diagnostic_export_button.isEnabled())

    def test_close_cancels_pending_export_before_commit(self):
        w = self.w; path = self.fx.root / 'diagnostics.json'; path.write_bytes(b'previous')
        entered, release = Event(), Event(); original = write_diagnostics
        def slow(path, snapshot, **options):
            entered.set(); release.wait(5)
            return original(path, snapshot, **options)
        self.wait(lambda: w.session_catalog.worker is None)
        with patch('scanner_app.diagnostics.write_diagnostics', side_effect=slow):
            w.export_diagnostics_to(path, overwrite=True); self.assertTrue(entered.wait(2))
            w.close(); self.assertTrue(w.closing)
            self.assertTrue(w.diagnostic_export_worker.cancel_event.is_set())
            release.set(); self.wait(lambda: w.diagnostic_export_worker is None)
        self.assertEqual(path.read_bytes(), b'previous')


if __name__ == '__main__':
    unittest.main()

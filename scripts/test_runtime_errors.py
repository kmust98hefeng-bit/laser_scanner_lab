"""Unhandled error recovery exercised through Qt and Python hooks, without devices."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
from scanner_app.runtime_errors import RuntimeErrorController, error_record, write_runtime_error
from scanner_app.window import Workbench


class RuntimeErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.controller = RuntimeErrorController(self.root, show_dialogs=False)
        self.window = None

    def wait(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.005)
        self.assertTrue(predicate())

    def tearDown(self):
        self.controller.restore()
        self.wait(lambda: self.controller.worker is None)
        if self.controller.dialog: self.controller.dialog.close()
        if self.window:
            self.window.close(); self.app.processEvents(); self.window.deleteLater()
        self.app.processEvents(); self.temp.cleanup()

    def make_window(self):
        with patch('scanner_app.window.CameraWorker.start'), patch('scanner_app.window.StageWorker.start'):
            self.window = Workbench(persist_work=True, recovery_root=self.root/'recovery')
        self.window.work_document.timer.stop()
        self.window.clock_timer.stop()
        self.controller.attach(self.window)
        return self.window

    def inject(self, message='injected error'):
        try: raise RuntimeError(message)
        except RuntimeError: self.controller.hook(*sys.exc_info())

    def test_real_qt_callback_and_thread_exception_share_one_record(self):
        original, thread_original = sys.excepthook, threading.excepthook
        self.controller.install()
        def fail(): raise RuntimeError('Qt callback failure')
        QTimer.singleShot(0, fail)
        self.wait(lambda: self.controller.record_path != '')
        thread = threading.Thread(target=lambda: (_ for _ in ()).throw(ValueError('thread failure')))
        thread.start(); thread.join()
        self.wait(lambda: self.controller.count == 2)
        self.controller.restore()
        self.assertEqual(sys.excepthook, original); self.assertEqual(threading.excepthook, thread_original)
        saved = json.loads(Path(self.controller.record_path).read_text(encoding='utf-8'))
        self.assertEqual(saved['message'], 'Qt callback failure')
        self.assertIn('test_runtime_errors.py', saved['traceback'])
        self.assertFalse(saved['stop_verified'])
        self.assertEqual(len(list(self.root.rglob('*.json'))), 1)

    def test_duplicate_storm_does_not_reopen_closed_dialog(self):
        self.controller.show_dialogs = True
        for i in range(200): self.inject(str(i))
        self.wait(lambda: self.controller.record_path != '')
        first = self.controller.dialog
        self.assertIsNotNone(first); self.assertEqual(self.controller.count, 200)
        first.reject(); self.app.processEvents()
        self.inject('later')
        self.wait(lambda: self.controller.count == 201)
        self.assertIsNone(self.controller.dialog)
        self.controller.show_dialog()
        self.assertIsNotNone(self.controller.dialog)
        self.controller.dialog.copy()
        copied = json.loads(self.app.clipboard().text())
        self.assertEqual(copied['current_session']['count'], 201)
        self.assertEqual(copied['first_error']['message'], '0')
        self.assertEqual(len(list(self.root.rglob('*.json'))), 1)

    def test_workbench_requests_stop_cancels_work_keeps_draft_and_reopens(self):
        w = self.make_window(); w.board_square.setValue(12.345)
        event = threading.Event(); w.analysis = SimpleNamespace(cancel_event=event, action='intrinsics')
        w.camera_state['connected'] = True
        try:
            with patch.object(w.stage, 'request_stop') as stop, patch.object(w.camera, 'submit') as camera:
                self.inject(); self.wait(lambda: self.controller.record_path != '')
                stop.assert_called_once(); camera.assert_called_once_with('live', enabled=False)
                self.assertTrue(event.is_set()); self.assertEqual(w.board_square.value(), 12.345)
                self.assertTrue(w.work_document.save_to(self.root/'saved.luma.json'))
                w.runtime_error_button.click()
                self.assertIsNotNone(self.controller.dialog)
                self.assertEqual(w.diagnostics()['runtime_error']['count'], 1)
        finally:
            w.analysis = None; w.camera_state['connected'] = False

    def test_failed_stop_request_is_recorded_without_stationary_claim(self):
        w = self.make_window()
        with patch.object(w.stage, 'request_stop', side_effect=OSError('stop failed')):
            self.inject(); self.wait(lambda: self.controller.record_path != '')
        saved = json.loads(Path(self.controller.record_path).read_text(encoding='utf-8'))
        self.assertEqual(saved['stop_requests'][0]['status'], 'request_failed')
        self.assertEqual(saved['stop_requests'][0]['error'], 'stop failed')
        self.assertFalse(saved['stop_verified'])

    def test_atomic_record_fallback_and_total_write_failure(self):
        record = error_record(ValueError, ValueError('value'), None)
        blocked = self.root/'blocked'; blocked.write_bytes(b'original')
        result = write_runtime_error(record, blocked, self.root/'fallback')
        self.assertTrue(result['fallback']); self.assertEqual(blocked.read_bytes(), b'original')
        self.assertEqual(json.loads(Path(result['path']).read_text(encoding='utf-8')), record)
        with patch('scanner_app.runtime_errors.os.fsync', side_effect=OSError('disk failure')):
            with self.assertRaisesRegex(OSError, 'disk failure'):
                write_runtime_error(record, self.root/'another', self.root/'fallback')
        self.assertEqual(list(self.root.rglob('*.tmp')), [])

    def test_failed_writer_preserves_copy_details(self):
        with patch('scanner_app.runtime_errors.write_runtime_error', side_effect=OSError('no space')):
            self.inject(); self.wait(lambda: self.controller.first is not None and self.controller.worker is None)
        self.assertEqual(self.controller.record_path, '')
        self.assertIn('no space', self.controller.record_status)
        self.controller.show_dialog(); self.controller.dialog.copy()
        self.assertFalse(self.controller.dialog.folder_button.isEnabled())
        self.assertEqual(json.loads(self.app.clipboard().text())['first_error']['message'], 'injected error')

    def test_bounded_message_and_exception_with_broken_str(self):
        class Broken(Exception):
            def __str__(self): raise ValueError('str failed')
        record = error_record(Broken, Broken(), None)
        self.assertIn('无法转换', record['message'])
        record = error_record(RuntimeError, RuntimeError('x'*200000), None)
        self.assertLess(len(record['message']), 8300); self.assertLess(len(record['traceback']), 132000)
        self.assertFalse(record['raw_images_included'])

    def test_slow_writer_keeps_ui_responsive_and_close_waits(self):
        w = self.make_window(); w.show()
        release = threading.Event(); ticks = []
        original = write_runtime_error
        def slow(*args):
            if not release.wait(5): raise TimeoutError('test release')
            return original(*args)
        try:
            with patch('scanner_app.runtime_errors.write_runtime_error', side_effect=slow):
                self.inject(); self.wait(lambda: self.controller.worker is not None)
                QTimer.singleShot(0, lambda: ticks.append(1))
                self.wait(lambda: bool(ticks))
                w.close(); self.assertTrue(w.isVisible()); self.assertTrue(w.closing)
                release.set(); self.wait(lambda: self.controller.worker is None)
                self.wait(lambda: not w.isVisible())
        finally: release.set()


if __name__ == '__main__': unittest.main()

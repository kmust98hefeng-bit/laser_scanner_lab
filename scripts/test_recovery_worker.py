"""Periodic recovery IO stays off the UI thread and cannot reorder snapshots."""
from pathlib import Path
from threading import Event
import time
import unittest
from unittest.mock import patch
from PyQt5.QtCore import QTimer
from scanner_app.work_document import load_document, save_document
import test_work_document as fixture


class RecoveryWorkerTests(unittest.TestCase):
    def setUp(self):
        self.fx = fixture.WorkDocumentTests(); self.fx.setUpClass(); self.fx.setUp()
        self.w, self.app = self.fx.w, self.fx.app
        self.doc = self.w.work_document
        self.release = Event()

    def wait(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(predicate())

    def tearDown(self):
        self.release.set(); self.wait(lambda: self.doc.recovery_worker is None)
        self.fx.tearDown()

    def test_slow_write_keeps_ui_responsive_and_coalesces_latest_snapshot(self):
        entered, writes, responsive = Event(), [], []
        def slow(path, data):
            writes.append(data['intrinsics']['square_mm'])
            if len(writes) == 1: entered.set(); self.release.wait(5)
            save_document(path, data)
        with patch('scanner_app.work_document_ui.save_document', side_effect=slow):
            self.w.board_square.setValue(10); self.doc.tick(); self.assertTrue(entered.wait(2))
            QTimer.singleShot(0, lambda: responsive.append(True)); self.app.processEvents(); self.assertTrue(responsive)
            self.w.board_square.setValue(11); self.doc.tick()
            self.w.board_square.setValue(12); self.doc.tick()
            self.assertIn('另有新修改', self.w.recovery_status.text())
            self.release.set(); self.wait(lambda: self.doc.recovery_worker is None)
        self.assertEqual(writes, [10, 12])
        self.assertEqual(load_document(self.doc.recovery_path)['intrinsics']['square_mm'], 12)
        self.assertIn('*', self.w.windowTitle()); self.assertIn('已保存', self.w.recovery_status.text())

    def test_failure_preserves_previous_recovery_deduplicates_log_and_retry_succeeds(self):
        self.w.board_square.setValue(10); self.assertTrue(self.doc.checkpoint())
        previous = self.doc.recovery_path.read_bytes(); self.w.board_square.setValue(20)
        with patch('scanner_app.work_document.os.replace', side_effect=OSError('disk unavailable')):
            for _ in range(2):
                self.doc.tick(); self.wait(lambda: self.doc.recovery_worker is None)
        self.assertEqual(self.doc.recovery_path.read_bytes(), previous)
        self.assertEqual(sum('disk unavailable' in row['message'] for row in self.w.logs), 1)
        self.assertIn('保存失败', self.w.recovery_status.text())
        self.doc.tick(); self.wait(lambda: self.doc.recovery_worker is None)
        self.assertIsNone(self.doc.last_recovery_error)
        self.assertEqual(load_document(self.doc.recovery_path)['intrinsics']['square_mm'], 20)

    def test_load_new_work_during_old_write_eventually_saves_new_inputs(self):
        self.w.board_square.setValue(30); target = self.fx.root / 'new_work.luma.json'
        self.assertTrue(self.doc.save_to(target)); self.w.board_square.setValue(10)
        entered = Event()
        def slow(path, data):
            if data['intrinsics']['square_mm'] == 10: entered.set(); self.release.wait(5)
            save_document(path, data)
        with patch('scanner_app.work_document_ui.save_document', side_effect=slow):
            self.doc.tick(); self.assertTrue(entered.wait(2))
            with patch.object(self.doc, 'can_replace', return_value=True): self.assertTrue(self.doc.load_from(target))
            self.release.set(); self.wait(lambda: self.doc.recovery_worker is None)
        self.assertEqual(load_document(self.doc.recovery_path)['intrinsics']['square_mm'], 30)
        self.assertEqual(self.doc.saved_snapshot['intrinsics']['square_mm'], 30)

    def test_close_waits_for_inflight_write_then_captures_final_change(self):
        self.w.show(); self.wait(lambda: self.w.session_catalog.worker is None)
        entered = Event()
        def slow(path, data): entered.set(); self.release.wait(5); save_document(path, data)
        with patch('scanner_app.work_document_ui.save_document', side_effect=slow):
            self.w.board_square.setValue(10); self.doc.tick(); self.assertTrue(entered.wait(2))
            self.w.board_square.setValue(40); self.w.close()
            self.assertTrue(self.w.isVisible()); self.assertFalse(self.doc.timer.isActive())
            self.release.set(); self.wait(lambda: not self.w.isVisible())
        self.assertEqual(load_document(self.doc.recovery_path)['intrinsics']['square_mm'], 40)

    def test_manual_save_cannot_race_the_same_recovery_target(self):
        entered = Event()
        def slow(path, data): entered.set(); self.release.wait(5); save_document(path, data)
        with patch('scanner_app.work_document_ui.save_document', side_effect=slow):
            self.w.board_square.setValue(10); self.doc.tick(); self.assertTrue(entered.wait(2))
            self.assertFalse(self.doc.save_to(self.doc.recovery_path))
            self.assertFalse(self.doc.checkpoint())
            self.release.set(); self.wait(lambda: self.doc.recovery_worker is None)
        self.assertEqual(load_document(self.doc.recovery_path)['intrinsics']['square_mm'], 10)

    def test_readback_failure_preserves_previous_document_and_removes_temp(self):
        target = self.fx.root / 'manual.luma.json'; self.assertTrue(self.doc.save_to(target))
        previous = target.read_bytes(); original = Path.read_bytes
        def read(path): return b'wrong' if path.suffix == '.tmp' else original(path)
        self.w.board_square.setValue(20)
        with patch('pathlib.Path.read_bytes', read): self.assertFalse(self.doc.save_to(target))
        self.assertEqual(target.read_bytes(), previous)
        self.assertEqual(list(self.fx.root.glob('.*.tmp')), [])


if __name__ == '__main__': unittest.main()

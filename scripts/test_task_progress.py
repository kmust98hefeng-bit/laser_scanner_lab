"""Timing is observational; stage completion and cancellation requests are not task outcomes."""
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
from scanner_app.task_progress import TaskProgress, duration
from scanner_app.task_control import TaskCancelled
from scanner_app.reconstruction_page import ReconstructionPage
import test_work_document as fixture


class ProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def wait(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(predicate())

    def test_stage_counts_reset_without_claiming_task_completion_or_resetting_elapsed(self):
        p = TaskProgress()
        with patch('scanner_app.task_progress.time.monotonic', return_value=100.) as clock:
            p.start(Event()); p.update_progress(10, 10, '图像处理完成')
            self.assertTrue(p.snapshot()['running']); self.assertIn('当前阶段', p.bar.format())
            clock.return_value = 165.; p.update_progress(0, 0, '保存结果')
            self.assertEqual(p.bar.maximum(), 0)
            self.assertIn('未提供数量', p.phase_label.text())
            self.assertEqual(p.snapshot()['elapsed_seconds'], 65.)
            clock.return_value = 180.; p.refresh_timing()
            self.assertIn('00:01:20', p.timing.text()); self.assertIn('00:00:15', p.timing.text())
            self.assertEqual(p.snapshot()['phase'], '保存结果')
            p.finish()
        p.close(); p.deleteLater()

    def test_external_and_repeated_cancel_keep_original_wait_time_and_do_not_finish(self):
        p = TaskProgress(); cancel = Event()
        with patch('scanner_app.task_progress.time.monotonic', return_value=10.) as clock:
            p.start(cancel); p.update_progress(1, 12, '处理原图')
            clock.return_value = 15.; cancel.set(); p.refresh_timing()
            clock.return_value = 25.; p.request_cancel()
            self.assertEqual(p.snapshot()['cancellation_wait_seconds'], 10.)
            self.assertTrue(p.snapshot()['running']); self.assertFalse(p.cancel_button.isEnabled())
            self.assertIn('等待当前操作返回', p.phase_label.text())
            self.assertEqual(p.snapshot()['phase_done'], 1)
            p.finish()
        p.close(); p.deleteLater()

    def test_finish_freezes_observation_late_progress_ignored_restart_clean_and_copy_stable(self):
        p = TaskProgress()
        with patch('scanner_app.task_progress.time.monotonic', return_value=0.) as clock:
            p.start(Event()); p.update_progress(2, 10, '长阶段说明，允许选择复制')
            p.phase_label.selectAll(); selected = p.phase_label.selectedText()
            clock.return_value = 5.; p.refresh_timing()
            self.assertEqual(p.phase_label.selectedText(), selected)
            p.finish(); snapshot = p.snapshot(); self.assertFalse(p.timer.isActive())
            self.assertFalse(snapshot['running']); self.assertEqual(snapshot['elapsed_seconds'], 5.)
            clock.return_value = 200.; p.update_progress(10, 10, '迟到消息')
            self.assertEqual(p.snapshot(), snapshot)
            p.start(Event()); self.assertTrue(p.cancel_button.isEnabled())
            self.assertEqual(p.snapshot()['elapsed_seconds'], 0.)
            self.assertFalse(p.snapshot()['cancellation_requested']); p.finish()
        self.assertEqual(duration(90061.9), '25:01:01')
        p.close(); p.deleteLater()

    def test_real_reconstruction_worker_waits_for_cancel_without_destroying_previous_result(self):
        p = ReconstructionPage(); entered, release, observed_cancel = Event(), Event(), Event()
        responsive = []
        def processing(*, cancel_event, on_progress, **unused):
            on_progress(1, 5, '模拟耗时计算阶段'); entered.set()
            if cancel_event.wait(3): observed_cancel.set()
            release.wait(3)
            raise TaskCancelled()
        try:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'input.json'; path.write_text('{}')
                for key in p.required_inputs: p.inputs[key].setText(str(path))
                previous = dict(result_path=str(path), vertex_count=0)
                p.result = previous; p.output_summary.setText('上一次成功结果')
                with patch('scanner_app.reconstruction.run_reconstruction', side_effect=processing):
                    p.run(); self.assertTrue(entered.wait(2)); self.app.processEvents()
                    p.progress.cancel_button.click(); self.assertTrue(observed_cancel.wait(2))
                    QTimer.singleShot(0, lambda: responsive.append(True)); self.app.processEvents()
                    self.assertTrue(responsive); self.assertTrue(p.is_running())
                    self.assertTrue(p.progress.snapshot()['running']); self.assertIs(p.result, previous)
                    self.assertIn('等待当前操作返回', p.progress.phase_label.text())
                    release.set(); self.wait(lambda: not p.is_running())
                self.assertIn('保留上一次', p.status.text()); self.assertIs(p.result, previous)
                self.assertFalse(p.progress.snapshot()['running'])
                self.assertTrue(p.progress.snapshot()['cancellation_requested'])
        finally:
            release.set(); p.set_closing(); self.wait(lambda: not p.is_running()); p.close(); p.deleteLater()

    def test_diagnostics_freeze_latest_observed_timing_without_inventing_outcome(self):
        fx = fixture.WorkDocumentTests(); fx.setUpClass(); fx.setUp()
        try:
            p = fx.w.scan_page.progress; p.start(Event()); p.update_progress(2, 10, '核对站点')
            report = fx.w.diagnostics()['task_progress_snapshots']
            self.assertTrue(report['scan']['running']); self.assertEqual(report['scan']['phase_done'], 2)
            p.request_cancel(); p.finish()
            self.assertFalse(report['scan']['cancellation_requested'])
            current = fx.w.diagnostics()['task_progress_snapshots']['scan']
            self.assertFalse(current['running']); self.assertTrue(current['cancellation_requested'])
            self.assertNotIn('success', current)
        finally: fx.tearDown()

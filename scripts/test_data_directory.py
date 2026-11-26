"""Data-root selection inspects first and launches separately, without moving active writers."""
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
from scanner_app.data_directory import inspect_data_directory
from scanner_app.data_directory_dialog import DataDirectoryDialog
from scanner_app.task_control import checkpoint
import test_camera_settings as fixture


class DataDirectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.current = self.root / 'current'; self.current.mkdir()
        self.sentinel = self.current / 'existing_capture.png'; self.sentinel.write_bytes(b'unchanged original')
        self.target = self.root / '新项目 with spaces'
        self.dialog = DataDirectoryDialog(self.current, True, 'dark'); self.release = Event()

    def wait(self, condition=None):
        condition = condition or (lambda: self.dialog.worker is None)
        end = time.monotonic() + 5
        while not condition() and time.monotonic() < end:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(condition())

    def tearDown(self):
        self.release.set(); self.dialog.reject(); self.wait()
        self.assertEqual(self.sentinel.read_bytes(), b'unchanged original')
        self.dialog.deleteLater(); self.app.processEvents(); self.temp.cleanup()

    def check(self):
        self.dialog.path.setText(str(self.target)); self.dialog.check_button.click(); self.wait()

    def test_nonexistent_target_and_existing_layout_are_read_only_snapshots(self):
        result = inspect_data_directory(self.target)
        self.assertFalse(result['exists']); self.assertFalse(result['write_access_verified'])
        self.assertFalse(self.target.exists())
        self.assertEqual(result['locations']['captures'], str(self.target / 'captures/workbench'))
        self.target.mkdir(); (self.target / 'configs').mkdir()
        config = self.target / 'configs' / 'turntable_motion_guard.json'; config.write_text('existing local configuration')
        self.assertTrue(inspect_data_directory(self.target)['exists'])
        self.assertEqual(config.read_text(), 'existing local configuration')

    def test_bad_paths_and_layout_conflicts_are_rejected_without_changes(self):
        for value in ('', 'relative/folder', self.sentinel):
            with self.subTest(value=value), self.assertRaises(ValueError): inspect_data_directory(value)
        self.target.mkdir(); collision = self.target / 'captures'; collision.write_text('keep')
        with self.assertRaisesRegex(ValueError, 'captures'): inspect_data_directory(self.target)
        self.assertEqual(collision.read_text(), 'keep')
        with patch('scanner_app.data_directory.capacity_snapshot', side_effect=OSError('disk unavailable')):
            self.dialog.path.setText(str(self.root / 'other')); self.dialog.check(); self.wait()
        self.assertFalse(self.dialog.launch_button.isEnabled()); self.assertIn('disk unavailable', self.dialog.status.text())

    def test_launch_uses_checked_root_and_mode_without_changing_process_root_or_environment(self):
        before = dict(os.environ); self.check(); self.assertTrue(self.dialog.launch_button.isEnabled())
        with patch('scanner_app.data_directory_dialog.subprocess.Popen', return_value=Mock(pid=1234)) as launch:
            self.dialog.launch_button.click(); self.dialog.launch_button.click()
        self.assertEqual(launch.call_count, 1)
        command = launch.call_args.args[0]
        self.assertEqual(command[command.index('--data-dir') + 1], str(self.target))
        self.assertIn('--demo', command); self.assertEqual(command[command.index('--theme') + 1], 'dark')
        self.assertEqual(launch.call_args.kwargs['cwd'], str(self.current))
        self.assertEqual(dict(os.environ), before); self.assertFalse(self.target.exists())
        self.assertIn('已发送启动请求', self.dialog.status.text())
        self.assertFalse(self.dialog.launch_button.isEnabled())

    def test_launch_failure_allows_retry_and_same_root_does_not_launch(self):
        self.check()
        with patch('scanner_app.data_directory_dialog.subprocess.Popen', side_effect=OSError('executable missing')):
            self.dialog.launch()
        self.assertTrue(self.dialog.launch_button.isEnabled()); self.assertIn('未能发起', self.dialog.status.text())
        self.dialog.path.setText(str(self.current)); self.dialog.check(); self.wait()
        self.assertFalse(self.dialog.launch_button.isEnabled()); self.assertIn('当前数据目录', self.dialog.status.text())

    def test_edit_during_slow_check_keeps_ui_responsive_and_rejects_old_result(self):
        entered, responsive = Event(), []
        def slow(value, cancel):
            entered.set(); self.release.wait(4)
            return inspect_data_directory(value)  # late result despite cancellation
        with patch('scanner_app.data_directory_dialog.inspect_data_directory', side_effect=slow):
            self.dialog.path.setText(str(self.target)); self.dialog.check(); self.assertTrue(entered.wait(2))
            self.dialog.path.setText(str(self.root / 'newer'))
            QTimer.singleShot(0, lambda: responsive.append(True)); self.app.processEvents(); self.assertTrue(responsive)
            self.release.set(); self.wait()
        self.assertIsNone(self.dialog.checked); self.assertFalse(self.dialog.launch_button.isEnabled())
        self.assertIn('重新检查', self.dialog.status.text()); self.assertFalse(self.target.exists())

    def test_cancel_and_close_wait_for_inflight_check_never_launch(self):
        entered = Event()
        def slow(value, cancel):
            entered.set(); self.release.wait(4); checkpoint(cancel)
            return inspect_data_directory(value)
        self.dialog.show()
        with patch('scanner_app.data_directory_dialog.inspect_data_directory', side_effect=slow), \
                patch('scanner_app.data_directory_dialog.subprocess.Popen') as launch:
            self.dialog.path.setText(str(self.target)); self.dialog.check(); self.assertTrue(entered.wait(2))
            self.dialog.progress.cancel_button.click(); self.dialog.close()
            self.assertTrue(self.dialog.isVisible()); self.release.set(); self.wait()
            self.assertFalse(self.dialog.isVisible()); launch.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_workbench_entry_disabled_during_motion_scan_and_capture(self):
        fx = fixture.CameraSettingsTests(); fx.setUpClass(); fx.setUp()
        try:
            w = fx.window
            self.assertTrue(w.data_directory_button.isEnabled())
            w.stage_state['busy'] = True; w.refresh_controls(); self.assertFalse(w.data_directory_button.isEnabled())
            w.stage_state['busy'] = False; w.scan_page.worker = Mock(); w.refresh_controls()
            self.assertFalse(w.data_directory_button.isEnabled()); w.scan_page.worker = None
            w.capture_control.pending = 'request'; w.refresh_controls(); self.assertFalse(w.data_directory_button.isEnabled())
            w.capture_control.pending = None; w.refresh_controls(); self.assertTrue(w.data_directory_button.isEnabled())
        finally: fx.tearDown(); fx.doCleanups()

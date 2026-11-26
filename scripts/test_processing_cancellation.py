"""Desktop cancellation must release workers and restore usable controls."""
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication
from scanner_app.laser_calibration_page import LaserCalibrationPage
from scanner_app.reconstruction_page import ReconstructionPage
from scanner_app.task_control import TaskCancelled


class CancellationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait_finished(self, page):
        deadline = time.monotonic() + 3
        while page.is_running() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertFalse(page.is_running())

    def test_cancel_button_and_window_closing_release_both_processing_workers(self):
        def processing(*, cancel_event, on_progress, **paths):
            on_progress(1, 10, '正在处理')
            if not cancel_event.wait(2):
                raise AssertionError('Cancellation did not reach worker')
            raise TaskCancelled()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.json'
            path.write_text('{}', encoding='utf-8')
            for page_type, backend, names in (
                (ReconstructionPage, 'scanner_app.reconstruction.run_reconstruction',
                 ('manifest_path', 'intrinsics_path', 'geometry_path')),
                (LaserCalibrationPage, 'scanner_app.laser_calibration.run_laser_calibration',
                 ('manifest_path', 'intrinsics_path', 'pairing_path')),
            ):
                with self.subTest(page=page_type.__name__), patch(backend, side_effect=processing):
                    page = page_type()
                    failures, results = [], []
                    page.failed.connect(failures.append)
                    page.completed.connect(results.append)
                    try:
                        for name in names:
                            getattr(page, name).setText(str(path))
                        page.run_button.click()
                        self.assertFalse(page.run_button.isEnabled())
                        page.progress.cancel_button.click()
                        self.wait_finished(page)
                        self.assertIn('已取消', page.status.text())
                        self.assertTrue(page.run_button.isEnabled())
                        page.run_button.click()
                        page.set_closing()
                        self.wait_finished(page)
                        self.assertFalse(page.run_button.isEnabled())
                        self.assertEqual(failures, [])
                        self.assertEqual(results, [])
                    finally:
                        page.set_closing()
                        self.wait_finished(page)
                        page.close()

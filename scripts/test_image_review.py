"""Verified inline review: frozen records, latest selection, and live-frame separation."""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
from threading import Event
import time
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication
from scanner_app.image_review import read_bound_image
from scanner_app.core import image_statistics
import test_work_document as fixture


class ImageReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.fx = fixture.WorkDocumentTests(); self.fx.setUpClass(); self.fx.setUp()
        self.w = self.fx.w; self.addCleanup(self.fx.tearDown)
        self.records = []
        for index in range(3):
            gray = np.full((30, 40), 50 + index * 50, np.uint8)
            path = self.fx.root / f'frame_{index}.png'; payload = cv2.imencode('.png', gray)[1].tobytes(); path.write_bytes(payload)
            self.records.append(dict(image_path=str(path), image_sha256=hashlib.sha256(payload).hexdigest(),
                source='hardware', serial='HISTORY-CAM', width=40, height=30, frame_id=f'frame_{index}'))

    def wait(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(predicate())

    def review(self, record):
        self.w.view_record(record); self.wait(lambda: self.w.image_review.worker is None)

    def test_hash_or_dimensions_changed_preserves_previous_view_and_statistics(self):
        w = self.w; self.review(self.records[0]); previous = w.current_gray
        path = Path(self.records[1]['image_path']); path.write_bytes(Path(self.records[2]['image_path']).read_bytes())
        self.review(self.records[1]); self.assertIs(w.current_gray, previous)
        self.assertIn('SHA256', w.image_review_status.text())
        self.assertEqual(w.stat_brightness.value.text(), '50.0')
        self.review(dict(self.records[2], width=41)); self.assertIs(w.current_gray, previous)
        self.assertIn('尺寸', w.image_review_status.text())

    def test_fast_selection_ignores_late_reply_and_runs_only_latest_pending(self):
        entered, release, paths = Event(), Event(), []
        def read(record, cancel_event):
            paths.append(record['image_path'])
            if record['frame_id'] == 'frame_0':
                entered.set(); release.wait(5)
                return read_bound_image(record)  # Deliberately late result despite cancellation.
            return read_bound_image(record, cancel_event)
        with patch('scanner_app.image_review.read_bound_image', side_effect=read):
            self.w.view_record(self.records[0]); self.assertTrue(entered.wait(2))
            self.w.view_record(self.records[1]); self.w.view_record(self.records[2])
            release.set(); self.wait(lambda: self.w.image_review.worker is None)
        self.assertEqual(paths, [self.records[0]['image_path'], self.records[2]['image_path']])
        self.assertEqual(self.w.current_metadata['frame_id'], 'frame_2')

    def test_late_live_frame_cannot_replace_history_and_scan_uses_live_identity(self):
        w = self.w; self.review(self.records[0]); previous = w.current_gray
        live = np.full((24, 32), 200, np.uint8)
        metadata = dict(source='hardware', serial='LIVE-CAM', width=32, height=24, frame_number=1,
            statistics=image_statistics(live), trigger_perf_counter_ns=1)
        w.on_camera_state(dict(connected=True, live=False, frame_available=True, serial='LIVE-CAM', exposure_us=2000., gain_db=0.))
        w.on_frame(live, metadata)
        self.assertIs(w.current_gray, previous)
        self.assertEqual(w.scan_page.frame_metadata['serial'], 'LIVE-CAM')
        self.assertEqual(w.current_metadata['serial'], 'HISTORY-CAM')
        self.assertEqual(w.live_button.text(), '返回相机预览')
        w.toggle_live(); w.on_frame(live, metadata)
        self.assertIs(w.current_gray, previous)
        w.on_frame(live, dict(metadata, trigger_perf_counter_ns=time.perf_counter_ns()))
        self.assertFalse(w.viewing_record); self.assertEqual(w.current_metadata['serial'], 'LIVE-CAM')

    def test_historical_roi_does_not_write_camera_and_resume_restores_live_roi(self):
        w = self.w; w.canvas.roi = [2, 3, 4, 5]
        self.review(self.records[0]); self.assertIsNone(w.canvas.roi)
        self.fx.mocks[2].reset_mock(); self.fx.mocks[3].reset_mock()
        w.canvas.roi = [4, 5, 6, 7]; w.on_roi(w.canvas.roi)
        self.assertIn('历史图', w.stat_brightness.detail.text())
        self.fx.mocks[2].assert_not_called(); self.fx.mocks[3].assert_not_called()
        w.image_review.resume(); self.assertEqual(w.canvas.roi, [2, 3, 4, 5])

    def test_close_cancels_reader_and_rejects_late_display(self):
        w = self.w; entered, release = Event(), Event()
        self.wait(lambda: w.session_catalog.worker is None)
        def slow(record, cancel_event):
            entered.set(); release.wait(5); return read_bound_image(record)
        with patch('scanner_app.image_review.read_bound_image', side_effect=slow):
            w.view_record(self.records[0]); self.assertTrue(entered.wait(2))
            self.assertTrue(w.work_document.busy())
            w.close(); self.assertTrue(w.closing)
            release.set(); self.wait(lambda: w.image_review.worker is None)
        self.assertIsNone(w.current_gray)

    def test_busy_scan_rejects_review_before_any_camera_request(self):
        w = self.w; w.stage_state['busy'] = True
        self.fx.mocks[2].reset_mock()
        w.view_record(self.records[0])
        self.assertIsNone(w.image_review.worker); self.assertFalse(w.image_review.active)
        self.fx.mocks[2].assert_not_called()

    def test_cancel_button_preserves_previous_image_and_retry_succeeds(self):
        from scanner_app.task_control import TaskCancelled
        w = self.w; self.review(self.records[0]); previous = w.current_gray
        entered = Event()
        def slow(record, cancel_event):
            entered.set()
            cancel_event.wait(5)
            raise TaskCancelled()
        with patch('scanner_app.image_review.read_bound_image', side_effect=slow):
            w.view_record(self.records[1]); self.assertTrue(entered.wait(2))
            self.assertFalse(w.cancel_image_review_button.isHidden())
            w.cancel_image_review_button.click(); self.wait(lambda: w.image_review.worker is None)
        self.assertIs(w.current_gray, previous); self.assertIn('已取消', w.image_review_status.text())
        self.review(self.records[1]); self.assertEqual(w.current_metadata['frame_id'], 'frame_1')


if __name__ == '__main__': unittest.main()

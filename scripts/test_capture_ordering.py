"""Manual acquisition keeps its destination and purpose across asynchronous UI actions."""
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt5.QtWidgets import QApplication
from scanner_app.core import SessionStore
from scanner_app.services import CameraWorker, StageWorker


class CaptureOrderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait_for(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertTrue(predicate())

    def test_session_switch_waits_for_exposure_and_save_then_routes_next_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            sessions = SessionStore(directory)
            first = sessions.new('demo')
            worker = CameraWorker(sessions, lambda: {}, True)
            worker.connected = True
            entered, release = threading.Event(), threading.Event()
            captured, created, errors = [], [], []
            worker.saved.connect(captured.append)
            worker.session_created.connect(created.append)
            worker.message.connect(lambda level, text: errors.append(text) if level == 'error' else None)
            calls = []

            def acquire():
                calls.append(1)
                if len(calls) == 1:
                    entered.set()
                    if not release.wait(5):
                        raise RuntimeError('test exposure timed out')
                return np.full((4, 4), len(calls), np.uint8), {'source': 'demo'}

            with patch.object(worker, 'acquire', side_effect=acquire):
                worker.start()
                try:
                    worker.submit('capture', add_to_calibration=True,
                                  laser_capture={'state': 'off', 'source': 'operator'})
                    self.wait_for(entered.is_set)
                    worker.submit('new_session')
                    worker.submit('capture', add_to_calibration=False)
                    self.assertEqual(sessions.directory.name, first['session_id'])
                    release.set()
                    self.wait_for(lambda: len(captured) == 2 and len(created) == 1)
                finally:
                    release.set()
                    worker.shutdown()
                    self.assertTrue(worker.wait(5000))
            self.assertFalse(errors)
            self.assertEqual(captured[0]['session_id'], first['session_id'])
            self.assertEqual(captured[0]['laser_capture'], {'state': 'off', 'source': 'operator'})
            self.assertNotIn('laser_capture', captured[1])
            sidecar = Path(captured[0]['image_path']).with_suffix('.json')
            self.assertEqual(json.loads(sidecar.read_text(encoding='utf-8'))['laser_capture'], captured[0]['laser_capture'])
            self.assertEqual(captured[1]['session_id'], created[0]['session_id'])
            for record, expected in zip(captured, (True, False)):
                self.assertEqual(record['session_frame_count'], 1)
                self.assertEqual(record['capture_intent']['add_to_calibration'], expected)
                sidecar = json.loads(Path(record['image_path']).with_suffix('.json').read_bytes())
                self.assertEqual(record, sidecar)
                records, interrupted = sessions.records(Path(record['image_path']).parent.parent)
                self.assertFalse(interrupted)
                self.assertEqual(records, [record])

    def test_gui_uses_click_time_purpose_and_committed_count(self):
        from scanner_app.window import Workbench
        with tempfile.TemporaryDirectory() as directory, patch.object(CameraWorker, 'start'), \
                patch.object(StageWorker, 'start'):
            window = Workbench(False, persist_work=False)
            window.sessions.root = Path(directory)
            try:
                window.add_to_calibration.setChecked(True)
                window.capture_laser.setCurrentIndex(window.capture_laser.findData('on'))
                window.capture_laser_id.setText('line_2')
                window.camera_state['connected'] = True
                window.refresh_controls()
                with patch.object(window.camera, 'submit') as submit:
                    window.capture()
                submit.assert_called_once_with('capture', add_to_calibration=True,
                    capture_request_id=window.capture_control.pending,
                    laser_capture={'state': 'on', 'laser_id': 'line_2', 'source': 'operator'})
                window.add_to_calibration.setChecked(False)
                record = window.sessions.save(np.zeros((4, 4), np.uint8),
                    {'source': 'hardware', 'capture_intent': {'add_to_calibration': True}}, {})
                window.sessions.count = 12  # A later completion must not change this frame's displayed count.
                window.on_saved(record)
                self.assertEqual(window.stat_captures.value.text(), '1')
                self.assertEqual(window.calibration_records, [record])
                window.add_to_calibration.setChecked(True)
                record = dict(record, capture_intent={'add_to_calibration': False})
                window.on_saved(record)
                self.assertEqual(len(window.calibration_records), 1)
                with patch.object(window.sessions, 'new') as create, patch.object(window.camera, 'submit') as submit:
                    window.new_session()
                create.assert_not_called()
                submit.assert_called_once_with('new_session')
                window.camera.session_created.emit({'session_id': 'new-session'})
                self.assertIn('new-session', window.footer_session.text())
                self.assertEqual(window.stat_captures.value.text(), '0')
            finally:
                window.close()


if __name__ == '__main__':
    unittest.main()

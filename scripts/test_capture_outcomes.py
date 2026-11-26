"""Correlated manual capture outcomes, disk ambiguity and single-request UI behavior."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt5.QtCore import QThread
from PyQt5.QtWidgets import QApplication
from scanner_app.core import SessionStore
from scanner_app.services import CameraWorker
import test_work_document as fixture


class CaptureOutcomeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(); self.root = Path(self.temporary.name)
        self.sessions = SessionStore(self.root / 'captures')
        self.worker = CameraWorker(self.sessions, lambda: {}, True)
        self.worker.connected = True
        self.worker.failure_path = self.root / 'failures.jsonl'
        self.outcomes, self.saved, self.phases = [], [], []
        self.worker.capture_completed.connect(self.outcomes.append)
        self.worker.capture_progress.connect(self.phases.append)
        self.worker.saved.connect(self.saved.append)
        self.frames = 0
        def acquire():
            self.frames += 1
            return np.full((12, 16), self.frames, np.uint8), dict(source='demo', width=16, height=12, pixel_format='Mono8')
        self.acquire_patch = patch.object(self.worker, 'acquire', side_effect=acquire); self.acquire_mock = self.acquire_patch.start()

    def tearDown(self):
        self.worker.shutdown(); self.assertTrue(self.worker.wait(5000)); self.app.processEvents()
        self.acquire_patch.stop(); self.temporary.cleanup()

    def wait(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.assertTrue(predicate())

    def test_success_emits_bound_commit_after_acquiring_and_saving(self):
        self.worker.start(); self.worker.submit('capture', capture_request_id='request-a', add_to_calibration=True)
        self.wait(lambda: len(self.outcomes) == 1)
        self.assertTrue(self.outcomes[0]['success'])
        self.assertEqual([state['phase'] for state in self.phases], ['acquiring', 'saving'])
        record = self.saved[0]; self.assertEqual(self.outcomes[0]['frame_id'], record['frame_id'])
        self.assertEqual(record['capture_intent'], {'request_id': 'request-a', 'add_to_calibration': True})
        self.assertEqual(json.loads(Path(record['image_path']).with_suffix('.json').read_bytes()), record)

    def test_acquire_failure_has_no_save_and_records_request_phase(self):
        self.acquire_mock.side_effect = OSError('camera transfer failed')
        self.worker.start(); self.worker.submit('capture', capture_request_id='request-a')
        self.wait(lambda: len(self.outcomes) == 1)
        self.assertEqual(self.outcomes[0]['phase'], 'acquiring')
        self.assertFalse(self.outcomes[0]['success']); self.assertEqual(self.saved, [])
        self.assertIsNone(self.sessions.directory)
        failure = json.loads(self.worker.failure_path.read_text(encoding='utf-8').splitlines()[0])
        self.assertEqual(failure['capture_request_id'], 'request-a')
        self.assertEqual(failure['capture_phase'], 'acquiring')

    def test_disk_failure_retry_acquires_new_frame_instead_of_reusing_old(self):
        self.worker.start()
        with patch.object(self.sessions, 'save', side_effect=OSError('disk full')):
            self.worker.submit('capture', capture_request_id='request-a'); self.wait(lambda: len(self.outcomes) == 1)
        self.assertEqual(self.outcomes[0]['phase'], 'saving'); self.assertFalse(self.outcomes[0]['success'])
        self.worker.submit('capture', capture_request_id='request-b'); self.wait(lambda: len(self.outcomes) == 2)
        self.assertEqual(self.frames, 2); self.assertEqual(len(self.saved), 1)
        self.assertTrue(self.outcomes[1]['success']); self.assertEqual(self.sessions.count, 1)

    def test_uncertain_manifest_commit_keeps_evidence_and_never_emits_saved(self):
        with patch.object(self.sessions, '_append_manifest', side_effect=SessionStore.UnverifiedIndexWrite('commit uncertain')):
            self.worker.start(); self.worker.submit('capture', capture_request_id='request-a')
            self.wait(lambda: len(self.outcomes) == 1)
        self.assertTrue(self.outcomes[0]['uncertain']); self.assertFalse(self.outcomes[0]['success'])
        self.assertEqual(len(list((self.sessions.directory / 'raw').glob('*.png'))), 1)
        self.assertEqual(len(list((self.sessions.directory / 'raw').glob('*.json'))), 1)
        self.assertEqual(self.saved, [])

    def test_shutdown_reports_queued_request_as_unexecuted(self):
        self.worker.submit('capture', capture_request_id='request-a')
        self.worker.shutdown(); self.worker.start(); self.wait(lambda: len(self.outcomes) == 1)
        self.assertTrue(self.outcomes[0]['cancelled']); self.assertEqual(self.outcomes[0]['phase'], 'queued')
        self.assertEqual(self.frames, 0); self.assertEqual(self.saved, [])

    def test_ui_repeated_clicks_and_late_signals_cannot_duplicate_or_finish_request(self):
        fx = fixture.WorkDocumentTests(); fx.setUpClass(); fx.setUp()
        try:
            w = fx.w; w.camera_state['connected'] = True; w.refresh_controls()
            fx.mocks[2].reset_mock(); w.add_to_calibration.setChecked(True)
            w.capture_button.click(); request = w.capture_control.pending
            w.capture_button.click(); w.capture(); w.add_to_calibration.setChecked(False)
            fx.mocks[2].assert_called_once_with('capture', capture_request_id=request, add_to_calibration=True)
            self.assertTrue(w.work_document.busy()); self.assertFalse(w.capture_button.isEnabled())
            w.capture_control.completed(dict(request_id='older', success=True)); self.assertEqual(w.capture_control.pending, request)
            w.capture_control.progress(dict(request_id=request, phase='saving')); self.assertIn('正在保存', w.capture_status.text())
            w.capture_control.completed(dict(request_id=request, success=False, phase='saving', uncertain=True,
                error='manifest uncertain', session_directory=str(self.root)))
            self.assertIn('未确认', w.capture_status.text()); self.assertFalse(w.capture_error.isHidden())
            self.assertIn(request, w.capture_error.toPlainText()); self.assertTrue(w.capture_button.isEnabled())
            self.assertEqual(w.diagnostics()['last_manual_capture']['request_id'], request)
        finally: fx.tearDown()

    def test_real_worker_completion_restores_ui_and_updates_committed_count(self):
        fx = fixture.WorkDocumentTests(); fx.setUpClass(); fx.setUp()
        try:
            w = fx.w; w.camera.connected = True; w.camera_state['connected'] = True; w.refresh_controls()
            # Start only the SDK-free camera thread; fixture's device start/submit calls remain mocked elsewhere.
            with patch.object(w.camera, 'acquire', return_value=(np.zeros((12, 16), np.uint8),
                    dict(source='hardware', serial='SYNTHETIC', width=16, height=12, pixel_format='Mono8'))):
                QThread.start(w.camera)
                with patch.object(w.camera, 'submit', side_effect=lambda action, **values:
                        w.camera.commands.put((10, 1, action, values))):
                    w.capture_button.click(); self.wait(lambda: w.capture_control.pending is None)
                self.assertEqual(w.stat_captures.value.text(), '1'); self.assertIn('已保存', w.capture_status.text())
                self.assertTrue(w.capture_button.isEnabled())
        finally:
            fx.w.camera.shutdown(); self.assertTrue(fx.w.camera.wait(5000)); self.app.processEvents(); fx.tearDown()


if __name__ == '__main__': unittest.main()

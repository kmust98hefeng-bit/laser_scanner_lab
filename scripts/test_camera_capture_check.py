"""Camera verification through its worker and workbench controls, with no device I/O."""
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

from scanner_app.core import SessionStore
from scanner_app.services import CameraWorker, StageWorker
from scanner_app.window import Workbench


class CameraCaptureCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sessions = SessionStore(self.root)
        self.session = self.sessions.new('demo')
        self.worker = CameraWorker(self.sessions, lambda: {}, demo=True)
        self.worker.connect_camera('TEST-CAMERA', 5000, 1)
        self.worker.acquire()
        self.results = []
        self.worker.capture_check_completed.connect(self.results.append)
        self.request = dict(request_id='batch', count=4, cancel_event=Event(),
                            serial='TEST-CAMERA', size=(1280, 960), exposure_us=5000, gain_db=1)

    def wait_for(self, predicate):
        deadline = time.monotonic() + 10
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertTrue(predicate())

    def verify_files(self, result, count):
        directory = Path(result['session_directory'])
        self.assertEqual(json.loads(Path(result['report_path']).read_bytes())['frames'], result['frames'])
        records, interrupted = self.sessions.records(directory)
        self.assertFalse(interrupted)
        self.assertEqual(len(records), count)
        for index, record in enumerate(records, 1):
            self.assertEqual(record['capture_check_id'], 'batch')
            self.assertEqual(record['capture_check_frame'], index)
            self.assertIsNone(record['stage_measured_output_deg'])
        self.assertEqual(self.sessions.directory.name, self.session['session_id'])
        self.assertEqual(self.sessions.count, 0)

    def test_camera_dialog_completes_separate_session_and_keeps_preview_available(self):
        with patch.object(StageWorker, 'start'), patch.object(Workbench, 'refresh_sessions'):
            window = Workbench(True, persist_work=False)
        try:
            window.sessions.root = self.root
            self.wait_for(lambda: bool(window.latest_camera_metadata))
            self.assertTrue(window.camera_state['live'])
            window.camera_capture_check_button.click()
            dialog = window.capture_check_dialog
            self.assertTrue(dialog.isVisible())
            self.assertTrue(dialog.start_button.isEnabled())
            dialog.count.setValue(3)
            dialog.start_button.click()
            self.assertFalse(window.capture_button.isEnabled())
            self.assertFalse(window.camera_parameters_button.isEnabled())
            self.wait_for(lambda: dialog.report is not None)
            result = dialog.report
            self.assertEqual(result['status'], 'passed')
            self.assertEqual(len(result['frames']), 3)
            self.assertTrue(result['file_verification']['passed'])
            self.assertEqual(result['parameter_readback_before']['exposure_us'], result['parameter_readback_after']['exposure_us'])
            self.assertTrue(window.camera_state['live'])
            self.assertIsNone(window.sessions.directory)
            self.assertEqual(window.diagnostics()['last_camera_capture_check'], result)
            self.assertIn('验收通过', dialog.status.text())
            dialog.close_button.click()
            self.assertFalse(dialog.isVisible())
        finally:
            window.camera.shutdown()
            self.assertTrue(window.camera.wait(5000))
            self.app.processEvents()
            window.close()

    def test_duplicate_frame_stops_immediately_and_keeps_preceding_file(self):
        self.worker.live = False
        original = self.worker.acquire

        def acquire(**options):
            gray, meta = original(**options)
            return gray, dict(meta, frame_number=3)

        with patch.object(self.worker, 'acquire', side_effect=acquire) as mocked:
            self.worker.start()
            try:
                self.worker.submit('capture_check', **self.request)
                self.wait_for(lambda: bool(self.results))
                result = self.results[0]
                self.assertEqual(result['status'], 'failed')
                self.assertIn('重复帧号', result['error'])
                self.assertEqual(mocked.call_count, 2)
                self.verify_files(result, 1)
            finally:
                self.worker.shutdown()
                self.assertTrue(self.worker.wait(5000))

    def test_cancel_during_second_exposure_keeps_only_first_commit(self):
        original = self.worker.acquire

        def acquire(**options):
            value = original(**options)
            if self.worker.number == 3:
                self.request['cancel_event'].set()
            return value

        with patch.object(self.worker, 'acquire', side_effect=acquire):
            result = self.worker.execute('capture_check', self.request)
        self.assertEqual(result['status'], 'cancelled')
        self.assertTrue(result['file_verification']['passed'])
        self.verify_files(result, 1)

    def test_parameter_readback_change_stops_before_any_exposure(self):
        self.worker.exposure = 6200
        with patch.object(self.worker, 'acquire') as acquire:
            result = self.worker.execute('capture_check', self.request)
        acquire.assert_not_called()
        self.assertEqual(result['phase'], 'prepare')
        self.assertIn('读回已变化', result['error'])
        self.assertIsNone(result['session_directory'])

    def test_saved_image_changed_before_readback_prevents_pass(self):
        save = SessionStore.save

        def corrupt_last(store, *args, **options):
            record = save(store, *args, **options)
            if record['capture_check_frame'] == self.request['count']:
                Path(record['image_path']).write_bytes(b'altered')
            return record

        with patch.object(SessionStore, 'save', corrupt_last):
            result = self.worker.execute('capture_check', self.request)
        self.assertEqual((result['status'], result['phase']), ('failed', 'verify'))
        self.assertFalse(result['file_verification']['passed'])
        self.assertEqual(result['file_verification']['checked_frames'], 3)
        self.verify_files(result, 4)

    def test_uncertain_write_ends_batch_and_leaves_raw_evidence(self):
        with patch.object(SessionStore, '_append_manifest',
                          side_effect=SessionStore.UnverifiedIndexWrite('index could not be confirmed')):
            result = self.worker.execute('capture_check', self.request)
        self.assertEqual((result['status'], result['phase']), ('failed', 'save'))
        self.assertTrue(result['save_uncertain'])
        self.assertEqual(self.worker.number, 2)
        self.assertFalse(result['file_verification']['passed'])
        raw = Path(result['session_directory']) / 'raw'
        self.assertEqual(sorted(path.suffix for path in raw.iterdir()), ['.json', '.png'])
        self.verify_files(result, 0)

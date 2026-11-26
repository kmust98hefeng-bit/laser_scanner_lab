"""Imported captures keep verified identity; arbitrary images never acquire one."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication
from scanner_app.core import SessionStore, calibrate_intrinsics
from scanner_app.image_import import import_image_records, read_image_record, verify_import_identity
from scanner_app.services import CameraWorker, StageWorker
from scanner_app.task_control import TaskCancelled
from scanner_app.window import Workbench
from scanner_app.work_document import load_document, save_document


class ImageImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        store = SessionStore(self.root)
        self.original = store.save(np.arange(64, dtype=np.uint8).reshape(8, 8),
                                   dict(source='hardware', serial='CAM-A', pixel_format='Mono8', width=8, height=8), {})
        self.path = Path(self.original['image_path'])
        self.sidecar = self.path.with_suffix('.json')

    def test_workbench_and_sdk_sidecars_keep_identity_and_raw_files_unchanged(self):
        before = self.path.read_bytes()
        record = read_image_record(self.path)
        self.assertEqual((record['source'], record['serial']), ('hardware', 'CAM-A'))
        self.assertEqual(record['image_sha256'], self.original['image_sha256'])
        verify_import_identity(record)
        sdk = dict(self.original)
        sdk.pop('source'); sdk.pop('serial')
        sdk['camera'] = dict(serial='CAM-B', model='camera', transport='gige')
        self.sidecar.write_text(json.dumps(sdk), encoding='utf-8')
        record = read_image_record(self.path)
        self.assertEqual((record['source'], record['serial']), ('hardware', 'CAM-B'))
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(record['capture_metadata']['sha256'], hashlib.sha256(self.sidecar.read_bytes()).hexdigest())

    def test_bad_identity_is_rejected_without_falling_back_to_plain_import(self):
        variants = [dict(image_sha256='0' * 64), dict(width=9), dict(pixel_format='RGB8'),
                    dict(serial=''), dict(camera={'serial': 'different'}),
                    dict(settings_readback={'capture_window': [0, 0, 8, 8]}),
                    dict(acquisition_window=dict(offset_px=[2, 0], size_px=[8, 8])),
                    dict(acquisition_window=dict(offset_px=[0, 0], size_px=[8, 8], max_size_px=[16, 16]))]
        for changes in variants:
            with self.subTest(changes=changes):
                self.sidecar.write_text(json.dumps({**self.original, **changes}), encoding='utf-8')
                result = import_image_records([self.path])
                self.assertEqual(result['records'], [])
                self.assertEqual(len(result['rejected']), 1)
        self.sidecar.write_text('{broken', encoding='utf-8')
        self.assertEqual(len(import_image_records([self.path])['rejected']), 1)

    def test_plain_image_never_binds_current_camera_and_duplicates_are_reported(self):
        plain = self.root / 'plain.png'
        plain.write_bytes(cv2.imencode('.png', np.full((8, 8, 3), 50, np.uint8))[1].tobytes())
        result = import_image_records([plain, plain, self.path])
        self.assertEqual(result['duplicates'], 1)
        self.assertEqual(result['records'][0]['source'], 'import')
        self.assertNotIn('serial', result['records'][0])
        self.assertEqual(result['records'][1]['serial'], 'CAM-A')

    def test_solver_rechecks_metadata_and_rejects_missing_hardware_identity(self):
        record = read_image_record(self.path)
        records = [record, *[dict(record, image_sha256=str(index) * 64) for index in range(7)]]
        self.sidecar.write_text(json.dumps({**self.original, 'serial': 'CAM-B'}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '元数据已改变'):
            calibrate_intrinsics(records, 7, 7, 10, self.root / 'outputs')
        records[0] = dict(record, serial=None)
        with self.assertRaisesRegex(ValueError, '每张硬件'):
            calibrate_intrinsics(records, 7, 7, 10, self.root / 'outputs')
        self.assertFalse((self.root / 'outputs').exists())

    def test_live_capture_window_blocks_intrinsics_even_with_matching_dimensions(self):
        cropped = dict(self.original, acquisition_window=dict(offset_px=[4, 0], size_px=[8, 8]))
        records = [cropped, *[dict(self.original, image_sha256=str(index) * 64) for index in range(7)]]
        with self.assertRaisesRegex(ValueError, '全幅'):
            calibrate_intrinsics(records, 7, 7, 10, self.root / 'outputs')
        self.assertFalse((self.root / 'outputs').exists())

    def test_cancel_does_not_return_partial_batch(self):
        cancel = threading.Event()
        def progress(done, total, text):
            if done == 1:
                cancel.set()
        with self.assertRaises(TaskCancelled):
            import_image_records([self.path, self.path], cancel_event=cancel, on_progress=progress)

    def test_gui_import_is_async_and_metadata_reference_survives_folder_move(self):
        with patch.object(CameraWorker, 'start'), patch.object(StageWorker, 'start'):
            w = Workbench(False, persist_work=True, recovery_root=self.root / 'recovery')
        entered, release = threading.Event(), threading.Event()
        original_read = read_image_record
        def slow_read(path):
            entered.set()
            if not release.wait(5):
                raise RuntimeError('test timed out')
            return original_read(path)
        try:
            with patch('scanner_app.image_import.read_image_record', side_effect=slow_read), \
                    patch('scanner_app.window.QFileDialog.getOpenFileNames', return_value=([str(self.path)], '')):
                w.import_images()
                self.assertIsNotNone(w.analysis)
                self.assertFalse(w.import_calibration_button.isEnabled())
                self.assertTrue(entered.wait(2))
                self.app.processEvents()
                self.assertEqual(w.calibration_records, [])
                release.set()
                deadline = time.monotonic() + 5
                while w.analysis is not None and time.monotonic() < deadline:
                    self.app.processEvents(); time.sleep(.005)
                self.assertIsNone(w.analysis)
            self.assertEqual(w.calibration_records[0]['serial'], 'CAM-A')
            bundle = self.path.parent.parent
            work = bundle / 'work.luma.json'
            save_document(work, w.work_document.snapshot())
            moved = bundle.with_name('relocated')
            bundle.rename(moved)
            loaded = load_document(moved / 'work.luma.json')
            imported = loaded['intrinsics']['records'][0]
            self.assertTrue(Path(imported['capture_metadata']['path']).is_relative_to(moved))
            verify_import_identity(imported)
        finally:
            release.set()
            if w.analysis:
                w.analysis.cancel_event.set(); w.analysis.wait(5000); self.app.processEvents()
            w.close(); w.deleteLater(); self.app.processEvents()

    def test_imported_image_can_be_opened_and_detected_without_a_camera(self):
        image = self.root / 'plain_board.png'
        sample = CameraWorker(None, lambda: {}, True).demo_frame()
        image.write_bytes(cv2.imencode('.png', sample)[1].tobytes())
        record = read_image_record(image)
        self.assertNotIn('frame_id', record)
        with patch.object(CameraWorker, 'start'), patch.object(StageWorker, 'start'):
            w = Workbench(False, persist_work=False)
        try:
            w.calibration_records = [record]
            w.refresh_calibration_table()
            w.board_columns.setValue(9); w.board_rows.setValue(6)
            w.board_table.cellDoubleClicked.emit(0, 0)
            deadline = time.monotonic() + 5
            while w.image_review.worker is not None and time.monotonic() < deadline:
                self.app.processEvents(); time.sleep(.005)
            self.assertIsNone(w.image_review.worker)
            self.assertTrue(w.viewing_record)
            w.on_camera_state(dict(connected=False, live=False, frame_available=False))
            self.assertIsNotNone(w.current_gray)
            w.detect_button.click()
            deadline = time.monotonic() + 5
            while w.analysis is not None and time.monotonic() < deadline:
                self.app.processEvents(); time.sleep(.005)
            self.assertIsNone(w.analysis)
            self.assertFalse(w.analysis_frame_from_camera)
            self.assertIn('角点 54', w.board_result.text())
        finally:
            if w.analysis:
                w.analysis.cancel_event.set(); w.analysis.wait(5000); self.app.processEvents()
            w.close(); w.deleteLater(); self.app.processEvents()


if __name__ == '__main__':
    unittest.main()

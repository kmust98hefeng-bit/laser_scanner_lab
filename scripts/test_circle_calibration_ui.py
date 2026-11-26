"""Circle targets must reach the existing solver and survive work-file round trips."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication
from scanner_app.services import CameraWorker, StageWorker
from scanner_app.window import Workbench
from scanner_app.work_document import validate_document, load_document


class CircleCalibrationUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        with patch.object(CameraWorker, 'start'), patch.object(StageWorker, 'start'):
            self.window = Workbench(False, persist_work=True, recovery_root=self.root / 'recovery')
        self.window.work_document.timer.stop()
        self.window.board_target.setCurrentIndex(1)
        self.window.board_columns.setValue(7)
        self.window.board_rows.setValue(7)
        self.window.board_square.setValue(10)

    def tearDown(self):
        if self.window.analysis:
            self.window.analysis.cancel_event.set()
            self.window.analysis.wait(5000)
            self.app.processEvents()
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()
        self.temp.cleanup()

    def wait_for(self, predicate):
        deadline = time.monotonic() + 10
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertTrue(predicate())

    def test_detects_rendered_circle_grid_through_ui_worker(self):
        gray = np.full((480, 640), 220, np.uint8)
        for row in range(7):
            for col in range(7):
                cv2.circle(gray, (140 + col * 50, 80 + row * 50), 12, 20, -1, cv2.LINE_AA)
        self.window.current_gray = gray
        self.window.current_metadata = {'frame_id': 'synthetic'}
        self.window.detect_current()
        self.assertFalse(self.window.board_target.isEnabled())
        self.wait_for(lambda: self.window.analysis is None)
        self.assertIn('圆心 49', self.window.board_result.text())
        self.assertIn('圆心间距', self.window.board_spec_labels[2].text())
        self.assertEqual(len(self.window.calibration_canvas.corners), 49)
        self.assertTrue(self.window.board_target.isEnabled())
        with patch.object(self.window, 'start_analysis') as start:
            self.window.run_calibration()
        self.assertEqual(start.call_args.args[1]['target_type'], 'symmetric_circle_grid')
        self.window.board_target.setCurrentIndex(0)
        self.assertEqual(self.window.calibration_canvas.corners, [])
        self.assertEqual(self.window.board_spec_labels[2].text(), '方格边长')
        # Render while the previous image remains: empty overlays must be iterable.
        errors = []
        with patch('sys.excepthook', side_effect=lambda *args: errors.append(args)):
            self.window.calibration_canvas.grab()
        self.assertFalse(errors)

    def test_work_document_restores_target_and_migrates_old_checkerboard(self):
        controller = self.window.work_document
        path = self.root / 'circle.luma.json'
        self.assertTrue(controller.save_to(path))
        saved = load_document(path)
        self.assertEqual(saved['version'], 5)
        self.window.board_target.setCurrentIndex(0)
        controller.apply(saved)
        self.assertEqual(self.window.board_target.currentData(), 'symmetric_circle_grid')
        legacy = deepcopy(saved)
        legacy['version'] = 1
        legacy.pop('scan_draft')
        legacy['reconstruction'].pop('laser_calibration_sha256')
        for section in ('laser', 'axis'): legacy[section].pop('intrinsics_sha256')
        legacy['intrinsics'].pop('target_type')
        controller.apply(legacy)
        self.assertEqual(self.window.board_target.currentData(), 'checkerboard')
        self.assertEqual(self.window.calibration_canvas.corners, [])
        self.assertEqual(controller.snapshot()['version'], 5)
        for version, target in ((1, 'symmetric_circle_grid'), (2, 'unknown')):
            invalid = deepcopy(saved)
            invalid['version'] = version
            invalid.pop('scan_draft')
            invalid['reconstruction'].pop('laser_calibration_sha256')
            for section in ('laser', 'axis'): invalid[section].pop('intrinsics_sha256')
            invalid['intrinsics']['target_type'] = target
            with self.assertRaises(ValueError):
                validate_document(invalid)

    def test_rendered_views_solve_through_gui_and_keep_holdout_separate(self):
        matrix = np.array([[900., 0, 640], [0, 910, 480], [0, 0, 1]])
        theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        ring = np.column_stack((2.5 * np.cos(theta), 2.5 * np.sin(theta), np.zeros(64)))
        records = []
        for index in range(10):
            gray = np.full((1920, 2560), 220, np.uint8)
            rotation = np.array([.08 * index - .35, .12 * (index % 4) - .2, .03 * index])
            translation = np.array([-35. + 3 * index, -30. + index, 260. + 12 * index])
            for row in range(7):
                for col in range(7):
                    points, _ = cv2.projectPoints(ring + [col * 10, row * 10, 0], rotation,
                                                 translation, matrix, np.zeros(5))
                    cv2.fillConvexPoly(gray, np.rint(points[:, 0] * 2).astype(np.int32), 20, cv2.LINE_AA)
            gray = cv2.resize(gray, (1280, 960), interpolation=cv2.INTER_AREA)
            path = self.root / f'circle_{index}.png'
            path.write_bytes(cv2.imencode('.png', gray)[1].tobytes())
            records.append(dict(image_path=str(path), image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                source='import', width=1280, height=960))
        self.window.calibration_records = records
        self.window.calibration_holdout = {row['image_sha256'] for row in records[-2:]}
        self.window.refresh_calibration_table()
        with patch('scanner_app.core.ROOT', self.root):
            self.window.calibrate_button.click()
            self.wait_for(lambda: self.window.analysis is None)
        result = self.window.last_calibration
        self.assertIsNotNone(result, self.window.calibration_result.toPlainText())
        self.assertEqual(self.window.intrinsics_context_state, 'matching')
        self.assertIn('viewer_report_sha256', result)
        self.assertEqual(result['board']['type'], 'symmetric_circle_grid')
        self.assertEqual(result['board']['pitch_mm'], 10)
        self.assertEqual(len(result['used_images']), 8)
        self.assertEqual(result['holdout']['evaluated'], 2)
        self.assertFalse({row['sha256'] for row in result['used_images']} & self.window.calibration_holdout)
        self.assertLess(result['holdout']['rms_reprojection_px'], .3)
        self.assertAlmostEqual(result['camera_matrix'][0][0], 900, delta=45)
        self.assertEqual(json.loads(Path(result['result_path']).read_bytes())['board'], result['board'])


if __name__ == '__main__':
    unittest.main()

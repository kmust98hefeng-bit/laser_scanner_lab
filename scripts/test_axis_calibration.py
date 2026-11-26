"""Known rigid-body trajectories verify axis fit and held-out independence."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scanner_app.axis_calibration import axis_angle_coverage, run_axis_calibration
from scanner_app.core import SessionStore


class AxisTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.axis = np.array([.1, .9, .2])
        self.axis /= np.linalg.norm(self.axis)
        self.center = np.array([5., -7., 420.])
        self.intrinsics = self.root / 'intrinsics.json'
        matrix = np.array([[900., 0, 640], [0, 905., 480], [0, 0, 1]])
        self.intrinsics.write_text(json.dumps({'source': 'demo', 'serial': 'AXIS-TEST', 'image_size': [1280, 960],
                                               'model': 'OpenCV pinhole + Brown distortion',
                                               'camera_matrix': matrix.tolist(), 'distortion': [0] * 5}), encoding='utf-8')
        template = np.zeros((35, 3))
        template[:, :2] = np.mgrid[0:7, 0:5].T.reshape(-1, 2) * 10
        initial_rotation = cv2.Rodrigues(np.array([.12, -.1, .05]))[0]
        initial_translation = np.array([-30., -20., 400.])
        store = SessionStore(self.root / 'captures')
        self.frames, self.boards = {}, []
        for i, angle in enumerate([0, 20, 40, 60]):
            motion = cv2.Rodrigues(self.axis * np.deg2rad(angle))[0]
            rotation = motion @ initial_rotation
            translation = self.center + motion @ (initial_translation - self.center)
            corners = cv2.projectPoints(template, cv2.Rodrigues(rotation)[0], translation, matrix, np.zeros(5))[0].reshape(-1, 2)
            if i == 1:
                corners = corners[::-1]
            self.boards.append({'found': True, 'corners': corners.tolist()})
            record = store.save(np.full((960, 1280), i, np.uint8),
                                {'source': 'demo', 'serial': 'AXIS-TEST', 'width': 1280, 'height': 960, 'pixel_format': 'Mono8'}, {})
            self.frames[record['frame_id']] = {'image_sha256': record['image_sha256'], 'angle_deg': angle,
                                               'role': 'holdout' if i == 3 else 'train'}
        self.manifest = store.directory / 'manifest.jsonl'

    def compute(self):
        with patch('scanner_app.axis_calibration.detect_board', side_effect=self.boards):
            return run_axis_calibration(self.manifest, self.intrinsics, columns=7, rows=5, square_mm=10,
                                        frames=self.frames, measurement_note='Synthetic known rigid poses',
                                        output_root=self.root / 'output')

    def test_axis_recovered_with_reversed_corner_order(self):
        result = self.compute()
        np.testing.assert_allclose(result['axis_camera'], self.axis, atol=1e-7)
        closest = self.center - (self.center @ self.axis) * self.axis
        np.testing.assert_allclose(result['point_camera_mm'], closest, atol=1e-4)
        self.assertTrue(result['frames'][1]['reversed_corner_order'])
        self.assertLess(max(row['translation_error_mm'] for row in result['frames']), 1e-4)
        self.assertTrue(Path(result['result_path']).is_file())

    def test_holdout_angle_change_cannot_change_estimated_axis(self):
        first = self.compute()
        self.frames[next(reversed(self.frames))]['angle_deg'] += 5
        changed = self.compute()
        self.assertEqual(first['axis_camera'], changed['axis_camera'])
        self.assertEqual(first['point_camera_mm'], changed['point_camera_mm'])
        self.assertGreater(changed['frames'][-1]['rotation_error_deg'], 4.9)

    def test_angle_coverage_wraps_and_rejects_repeats_before_image_detection(self):
        entries = list(self.frames.values())
        for entry, angle in zip(entries, [350, 0, 10, 370]):
            entry['angle_deg'] = angle
        coverage = axis_angle_coverage(entries)
        self.assertEqual(coverage['training_span_deg'], 20.)
        self.assertEqual(coverage['distinct_training_angles'], 3)
        self.assertEqual(coverage['holdout_at_training_angle'], 1)
        entries[2]['angle_deg'] = 360
        with patch('scanner_app.axis_calibration._read_frame', side_effect=AssertionError('unexpected image read')):
            with self.assertRaisesRegex(ValueError, '至少三个不同'):
                self.compute()

    def test_missing_holdout_and_wrong_frame_hash_are_refused(self):
        last = self.frames[next(reversed(self.frames))]
        last['role'] = 'train'
        with self.assertRaises(ValueError):
            self.compute()
        last['role'] = 'holdout'
        last['image_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            self.compute()
        self.assertFalse((self.root / 'output').exists())

    def test_pose_preflight_collects_failures_without_fitting(self):
        from scanner_app.reconstruction import _load_manifest
        records, _ = _load_manifest(self.manifest)
        keys = list(records)
        Path(records[keys[0]]['image_path']).unlink()
        output = self.root / 'output'
        with patch('scanner_app.axis_calibration.detect_board', side_effect=[dict(found=False), *self.boards[2:]]), patch(
                'scanner_app.axis_calibration.fit_axis', side_effect=AssertionError('must not fit an axis')):
            result = run_axis_calibration(self.manifest, self.intrinsics, columns=7, rows=5, square_mm=10,
                frames=self.frames, measurement_note='', output_root=output, inspect_only=True)
        self.assertEqual([row['status'] for row in result['checks']], ['failed', 'failed', 'passed', 'passed'])
        self.assertIn('未检出完整棋盘', result['checks'][1]['error'])
        self.assertEqual(result['angle_coverage']['distinct_training_angles'], 1)
        self.assertFalse(output.exists())

    def test_ui_solves_and_report_prefills_scan_geometry(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PyQt5.QtWidgets import QApplication
        from scanner_app.axis_calibration_page import AxisCalibrationPage
        from scanner_app.rotary_geometry_dialog import RotaryGeometryDialog
        app = QApplication.instance() or QApplication([])
        page = AxisCalibrationPage()
        try:
            page.manifest.field.setText(str(self.manifest))
            page.intrinsics.field.setText(str(self.intrinsics))
            page.load_button.click()
            page.columns.setValue(7)
            page.rows.setValue(5)
            page.square.setValue(10)
            page.note.setText('Synthetic known rigid poses')
            for row, entry in enumerate(self.frames.values()):
                page.table.item(row, 1).setText(str(entry['angle_deg']))
                page.table.cellWidget(row, 2).setCurrentIndex(1 if entry['role'] == 'holdout' else 0)
            page.check_angles_button.click()
            self.assertIn('最短圆周覆盖 40°', page.angle_summary.text())
            page.table.cellWidget(3, 2).setCurrentIndex(0)
            self.assertTrue(page.angle_summary.isHidden())
            page.check_angles_button.click()
            self.assertIn('一个留出姿态', page.angle_summary.text())
            page.table.cellWidget(3, 2).setCurrentIndex(1)
            with patch('scanner_app.axis_calibration.detect_board', side_effect=self.boards):
                page.check_poses_button.click()
                deadline = time.monotonic() + 5
                while page.is_running() and time.monotonic() < deadline:
                    app.processEvents(); time.sleep(.01)
                self.assertIsNone(page.worker)
                self.assertTrue(page.pose_details_button.isEnabled())
                self.assertIn('通过 4 帧', page.status.text())
                self.assertIsNone(page.result)
            page.table.item(0, 1).setText('360')
            self.assertFalse(page.pose_details_button.isEnabled())
            page.table.item(0, 1).setText('0')
            with patch('scanner_app.axis_calibration.detect_board', side_effect=self.boards), \
                 patch('scanner_app.axis_calibration.ROOT', self.root):
                page.run_button.click()
                deadline = time.monotonic() + 5
                while page.is_running() and time.monotonic() < deadline:
                    app.processEvents()
                    time.sleep(.01)
                self.assertFalse(page.is_running())
                self.assertIsNotNone(page.result, page.status.text())
            dialog = RotaryGeometryDialog(self.manifest, intrinsics_path=str(self.intrinsics))
            try:
                with patch('scanner_app.rotary_geometry_dialog.QFileDialog.getOpenFileName',
                           return_value=(page.result['result_path'], 'JSON')):
                    dialog.axis_report_button.click()
                np.testing.assert_allclose([float(value) for value in dialog.direction.text().split(',')], self.axis, atol=1e-7)
                self.assertIn('SHA256', dialog.axis_source.toolTip())
            finally:
                dialog.close()
        finally:
            page.set_closing()
            if page.worker:
                page.worker.wait(5000)
                app.processEvents()
            page.close()

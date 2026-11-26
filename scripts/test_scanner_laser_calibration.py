"""Offline checkerboard-pair and held-out laser-plane calibration checks."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scanner_app.core import SessionStore
from scanner_app.laser_calibration import _fit_plane, run_laser_calibration


WIDTH, HEIGHT = 500, 390
COLUMNS, ROWS, SQUARE = 7, 5, 10
MATRIX = np.array([[610., 0., 247.5], [0., 616., 192.], [0., 0., 1.]])
DISTORTION = np.array([-.045, .012, .001, -.002, 0])
POSES = [
    ([.12, -.19, .07], [-30., -22., 205.]),
    ([-.17, .11, -.08], [-35., -21., 242.]),
    ([.23, .17, .02], [-28., -20., 281.]),
    ([-.09, -.22, .08], [-33., -19., 260.]),
]
PLANE = np.array([-1., 0., .12, -28.]) / np.hypot(1, .12)


def _board_pair(rotation, translation, offset_px=0):
    rotation = np.asarray(rotation)
    translation = np.asarray(translation)
    off = np.full((HEIGHT, WIDTH), 105, np.uint8)
    square = np.array([[0., 0., 0.], [SQUARE, 0., 0.],
                       [SQUARE, SQUARE, 0.], [0., SQUARE, 0.]])
    for row in range(-1, ROWS):
        for column in range(-1, COLUMNS):
            corners = square + [column * SQUARE, row * SQUARE, 0]
            pixels = cv2.projectPoints(corners, rotation, translation, MATRIX, DISTORTION)[0].reshape(-1, 2)
            cv2.fillConvexPoly(off, np.rint(pixels * 16).astype(np.int32), 25 if (row + column) % 2 else 172,
                               lineType=cv2.LINE_AA, shift=4)
    off = cv2.GaussianBlur(off, (3, 3), .6)
    board_normal = cv2.Rodrigues(rotation)[0][:, 2]
    y = np.linspace(-90, 90, 1001)
    z = (board_normal @ translation + 28 * board_normal[0] - y * board_normal[1]) / (
        board_normal[2] + .12 * board_normal[0])
    stripe = np.column_stack((.12 * z - 28, y, z))
    pixels = cv2.projectPoints(stripe, np.zeros(3), np.zeros(3), MATRIX, DISTORTION)[0].reshape(-1, 2)
    center = np.interp(np.arange(HEIGHT), pixels[:, 1], pixels[:, 0]) + offset_px
    signal = 66 * np.exp(-0.5 * ((np.arange(WIDTH) - center[:, None]) / .86) ** 2)
    on = np.clip(np.rint(off.astype(float) + signal), 0, 255).astype(np.uint8)
    return off, on


class LaserCalibrationTests(unittest.TestCase):
    def test_cancel_between_pairs_or_before_publish_cleans_output(self):
        from scanner_app.task_control import TaskCancelled
        self.pairing_path.write_text(json.dumps(self.pairing), encoding='utf-8')
        for phase in ('检测靶标与激光条纹', '保存标定结果'):
            cancel = Event()
            def progress(done, total, message):
                if message == phase:
                    cancel.set()
            with self.subTest(phase=phase), self.assertRaises(TaskCancelled):
                run_laser_calibration(self.manifest, self.intrinsics, self.pairing_path, self.output,
                                      cancel_event=cancel, on_progress=progress)
            self.assertEqual(list(self.output.iterdir()) if self.output.exists() else [], [])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.output = root / "results"
        self.pairing_path = root / "pairing.json"
        self.intrinsics = root / "intrinsics.json"
        self.serial = "DEMO-LASER-001"
        self.intrinsics.write_text(json.dumps({"source": "demo", "serial": self.serial,
                                               "image_size": [WIDTH, HEIGHT],
                                               "model": "OpenCV pinhole + Brown distortion",
                                               "camera_matrix": MATRIX.tolist(), "distortion": DISTORTION.tolist()}),
                                   encoding="utf-8")
        store = SessionStore(root / "captures")
        self.records = {}
        self.pairing = {"schema_version": 1, "laser_id": "line_1",
                        "target": {"columns": COLUMNS, "rows": ROWS, "square_mm": SQUARE},
                        "stripe": {"scan_axis": "rows", "roi": [150, 55, 200, 275], "min_contrast": 25},
                        "pairs": []}
        for index, pose in enumerate(POSES):
            pair = {"source": "independent_stationary_capture", "role": "holdout" if index == 3 else "train"}
            for side, gray in zip(("off", "on"), _board_pair(*pose)):
                record = store.save(gray, {"source": "demo", "serial": self.serial, "pixel_format": "Mono8",
                                           "width": WIDTH, "height": HEIGHT}, {})
                self.records[record["frame_id"]] = record
                pair[f"{side}_frame_id"] = record["frame_id"]
                pair[f"{side}_image_sha256"] = record["image_sha256"]
            self.pairing["pairs"].append(pair)
        self.manifest = store.directory / "manifest.jsonl"

    def calibrate(self):
        self.pairing_path.write_text(json.dumps(self.pairing), encoding="utf-8")
        return run_laser_calibration(self.manifest, self.intrinsics, self.pairing_path, self.output)

    def replace_frame(self, pair, side, image):
        record = self.records[pair[f"{side}_frame_id"]]
        path = Path(record["image_path"])
        self.assertTrue(cv2.imwrite(str(path), image))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        record["image_sha256"] = pair[f"{side}_image_sha256"] = digest
        self.manifest.write_text("".join(json.dumps(r) + "\n" for r in self.records.values()), encoding="utf-8")

    def test_checkerboard_pairs_fit_known_plane_and_score_held_out_pose(self):
        result = self.calibrate()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["laser_plane"]["laser_id"], "line_1")
        coefficients = np.asarray(result["laser_plane"]["coefficients"])
        np.testing.assert_allclose(coefficients[:3], PLANE[:3], atol=.01)
        self.assertAlmostEqual(coefficients[3], PLANE[3], delta=1.5)
        self.assertEqual(result["train"]["pair_count"], 3)
        self.assertEqual(result["holdout"]["pair_count"], 1)
        self.assertLess(result["train"]["rms_mm"], .15)
        self.assertLess(result["holdout"]["rms_mm"], .15)
        self.assertTrue(all(pair["point_count"] > 40 for pair in result["pairs"]))
        self.assertTrue(all(pair['pair_corner_rms_px'] <= .5 and pair['pair_corner_max_px'] <= 1 for pair in result['pairs']))
        for pair in result['pairs']:
            comparison = pair['raw_stripe_comparison']
            self.assertEqual(comparison['difference_on_board_points'], pair['inside_board_points'])
            self.assertGreater(comparison['common_profiles'], 0)
            self.assertLess(comparison['common_profiles'], comparison['difference_on_board_points'])
            self.assertLessEqual(comparison['lateral_rms_px'], comparison['lateral_max_px'])
        self.assertEqual(result['pairs'][0]['matched_camera_readback'], {})
        self.assertEqual(json.loads(Path(result["result_path"]).read_text(encoding="utf-8")), result)

    def test_pair_settings_and_target_motion_block_plane_publication(self):
        pair = self.pairing['pairs'][0]
        off_record, on_record = (self.records[pair[f'{side}_frame_id']] for side in ('off', 'on'))
        off_record['settings_readback'] = dict(ExposureTime=2000., Gain=0.)
        on_record['settings_readback'] = dict(ExposureTime=3000., Gain=0.)
        self.manifest.write_text(''.join(json.dumps(row) + '\n' for row in self.records.values()), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '曝光不一致'):
            self.calibrate()
        on_record['settings_readback']['ExposureTime'] = 2000.
        _, on = _board_pair(*POSES[0])
        moved = cv2.warpAffine(on, np.array([[1., 0, 3.], [0, 1., 0]]), (WIDTH, HEIGHT))
        self.replace_frame(pair, 'on', moved)
        with self.assertRaisesRegex(ValueError, '棋盘角点偏移过大'):
            self.calibrate()
        self.assertFalse(self.output.exists())
        self.replace_frame(pair, 'on', on)
        self.assertEqual(self.calibrate()['pairs'][0]['matched_camera_readback'], dict(ExposureTime=2000., Gain=0.))

    def test_batch_check_button_reports_exposure_and_motion_in_one_pass(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PyQt5.QtWidgets import QApplication
        from scanner_app.laser_calibration_page import LaserCalibrationPage

        first, second = self.pairing['pairs'][:2]
        for side, exposure in (('off', 2000.), ('on', 3000.)):
            self.records[first[f'{side}_frame_id']]['settings_readback'] = {'ExposureTime': exposure}
        _, on = _board_pair(*POSES[1])
        self.replace_frame(second, 'on', cv2.warpAffine(on, np.array([[1., 0, 3.], [0, 1., 0]]), (WIDTH, HEIGHT)))
        self.pairing_path.write_text(json.dumps(self.pairing), encoding='utf-8')
        app = QApplication.instance() or QApplication([])
        page = LaserCalibrationPage()
        try:
            page.manifest_path.setText(str(self.manifest))
            page.intrinsics_path.setText(str(self.intrinsics))
            page.pairing_path.setText(str(self.pairing_path))
            with patch('scanner_app.laser_calibration._fit_plane', side_effect=AssertionError('unexpected fit')):
                page.check_pairs_button.click()
                deadline = time.monotonic() + 8
                while page.is_running() and time.monotonic() < deadline:
                    app.processEvents()
                    time.sleep(.01)
                self.assertFalse(page.is_running())
            report = page.pair_check
            self.assertIn('曝光不一致', report['pairs'][0]['error'])
            self.assertIn('棋盘角点偏移过大', report['pairs'][1]['error'])
            self.assertEqual((report['train'], report['holdout']), (1, 1))
            self.assertIn('需处理 2 对', page.status.text())
            self.assertIsNone(page.result)
            self.assertFalse(self.output.exists())
            page.pairing_path.setText('')
            self.assertIsNone(page.pair_check)
            self.assertTrue(page.pair_check_button.isHidden())
        finally:
            if page.worker is not None:
                page.worker.cancel_event.set()
                page.worker.wait(5000)
                app.processEvents()
            page.close()

    def test_shifted_holdout_changes_report_but_not_fitted_plane(self):
        baseline = self.calibrate()
        _, on = _board_pair(*POSES[-1], offset_px=4)
        self.replace_frame(self.pairing["pairs"][-1], "on", on)
        shifted = self.calibrate()
        self.assertEqual(shifted["laser_plane"], baseline["laser_plane"])
        self.assertEqual(shifted["train"], baseline["train"])
        self.assertGreater(shifted["holdout"]["rms_mm"], baseline["holdout"]["rms_mm"] + 1.)

    def test_reused_frames_missing_holdout_and_digest_mismatch_are_refused(self):
        first, second, third, fourth = self.pairing["pairs"]
        duplicate = {**second, "off_frame_id": first["off_frame_id"], "off_image_sha256": first["off_image_sha256"]}
        cases = [
            ([first, duplicate, third, fourth], "may only be used once"),
            ([first, second, third], "one holdout"),
            ([first, second, third, {**fourth, "off_image_sha256": "0" * 64}], "SHA-256 differs"),
            ([first, second, third, {**fourth, "source": "latest_unsynchronized_stage_state"}],
             "independent_stationary_capture"),
        ]
        for pairs, message in cases:
            with self.subTest(message=message):
                self.pairing["pairs"] = pairs
                with self.assertRaisesRegex(ValueError, message):
                    self.calibrate()
        self.assertFalse(self.output.exists())

    def test_repeat_board_pose_and_collinear_stripes_fail_geometry_checks(self):
        off, on = _board_pair(*POSES[0])
        repeated = self.pairing["pairs"][-1]
        self.replace_frame(repeated, "off", off + 1)
        self.replace_frame(repeated, "on", on + 1)
        with self.assertRaisesRegex(ValueError, "Checkerboard planes are too similar"):
            self.calibrate()
        groups = [np.column_stack((np.arange(8.) + step, np.zeros(8), np.full(8, 200.)))
                  for step in range(3)]
        with self.assertRaisesRegex(ValueError, "insufficient transverse spread"):
            _fit_plane(groups, SQUARE)
        self.assertFalse(self.output.exists())

    def test_desktop_passes_plane_report_into_point_cloud_workflow(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PyQt5.QtWidgets import QApplication
        from scanner_app.window import Workbench

        app = QApplication.instance() or QApplication([])
        root = self.output.parent
        self.pairing_path.write_text(json.dumps(self.pairing), encoding='utf-8')
        store = SessionStore(root / 'scan')
        columns = np.arange(WIDTH)[None, :]
        poses = []
        for center in (216.2, 240.6):
            gray = np.repeat(np.rint(20 + 125 * np.exp(-0.5 * ((columns - center) / .9) ** 2))
                             .astype(np.uint8), HEIGHT, axis=0)
            record = store.save(gray, {'source': 'demo', 'serial': self.serial, 'pixel_format': 'Mono8',
                                       'width': WIDTH, 'height': HEIGHT}, {})
            transform = np.eye(4)
            transform[0, 3] = center - 216.2
            poses.append({'frame_id': record['frame_id'], 'image_sha256': record['image_sha256'],
                          'source': 'synthetic', 'reference_from_camera': transform.tolist()})
        geometry = root / 'scan_geometry.json'
        geometry.write_text(json.dumps({'schema_version': 1, 'poses': poses}), encoding='utf-8')

        def wait_until(predicate):
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                app.processEvents()
                if predicate():
                    return
                time.sleep(.015)
            self.fail('Timed out waiting for desktop workflow')

        with patch('serial.Serial', side_effect=AssertionError('No hardware')), \
             patch('scanner_app.laser_calibration.ROOT', root), patch('scanner_app.reconstruction.ROOT', root):
            window = Workbench(True)
            try:
                laser = window.laser_calibration_page
                laser.manifest_path.setText(str(self.manifest))
                laser.intrinsics_path.setText(str(self.intrinsics))
                laser.pairing_path.setText(str(self.pairing_path))
                laser.run_button.click()
                wait_until(lambda: laser.result and not laser.is_running())
                laser.use_button.click()
                page = window.reconstruction_page
                self.assertEqual(window.pages.currentIndex(), window.RECONSTRUCTION_INDEX)
                self.assertEqual(page.laser_calibration_path.text(), laser.result['result_path'])
                window.sessions.root = store.root
                window.refresh_sessions()
                wait_until(lambda: window.session_catalog.worker is None)
                window.session_table.selectRow(0)
                window.session_to_reconstruction()
                self.assertEqual(page.manifest_path.text(), str(store.directory / 'manifest.jsonl'))
                page.geometry_path.setText(str(geometry))
                page.run_button.click()
                wait_until(lambda: page.result and not page.is_running())
                self.assertEqual(page.result['status'], 'completed')
                self.assertEqual(page.result['accepted_frames'], 2)
                self.assertTrue(Path(page.result['ply_path']).is_file())
                self.assertGreater(len(page.preview.points), 0)
            finally:
                window.close()
                wait_until(lambda: not window.background_work_running())


if __name__ == "__main__":
    unittest.main()

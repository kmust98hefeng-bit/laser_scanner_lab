"""Real target detection, provenance failures, cancellation and desktop handoff."""
import copy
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
from scanner_app.core import calibrate_intrinsics
from scanner_app.dataset_inspection import inspect_dataset
from scanner_app.dataset_inspection_dialog import DatasetInspectionDialog
from scanner_app.services import CameraWorker, StageWorker
from scanner_app.task_control import TaskCancelled
from scanner_app.image_import import read_image_record


def board(offset=(40, 40)):
    gray = np.full((480, 640), 140, np.uint8)
    x, y = offset
    for row in range(7):
        for col in range(8):
            gray[y + row * 32:y + (row + 1) * 32, x + col * 32:x + (col + 1) * 32] = 20 if (row + col) % 2 else 230
    return gray


def record(root, name, image):
    path = root / (name + '.png')
    path.write_bytes(cv2.imencode('.png', image)[1].tobytes())
    return dict(image_path=str(path), image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source='import', width=image.shape[1], height=image.shape[0])


class DatasetInspectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.records = [record(self.root, 'fit', board()), record(self.root, 'hold', board((360, 240))),
                        record(self.root, 'blank', np.full((480, 640), 42, np.uint8))]
        self.holdout = {self.records[1]['image_sha256']}

    def tearDown(self):
        self.temp.cleanup()

    def inspect(self, **kwargs):
        return inspect_dataset(self.records, 7, 6, holdout_hashes=self.holdout, **kwargs)

    def test_real_checkerboard_detection_preserves_inputs_and_separates_holdout(self):
        before = copy.deepcopy(self.records)
        hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()}
        with patch('cv2.calibrateCamera', side_effect=AssertionError('inspection must not solve')):
            result = self.inspect()
        self.assertEqual([r['status'] for r in result['items']], ['detected', 'detected', 'not_detected'])
        self.assertEqual(result['groups']['fit']['detected_unique'], 1)
        self.assertEqual(result['groups']['holdout']['detected_unique'], 1)
        self.assertEqual(result['groups']['fit']['center_regions'][0][0], 1)
        self.assertEqual(result['groups']['holdout']['center_regions'][2][2], 1)
        self.assertEqual(result['groups']['fit']['feature_regions'], [[1, 1, 0], [1, 1, 0], [0, 0, 0]])
        self.assertEqual(result['groups']['holdout']['feature_regions'], [[0, 0, 0], [0, 1, 1], [0, 1, 1]])
        self.assertEqual(result['items'][2]['statistics']['mean'], 42)
        self.assertEqual(self.records, before)
        self.assertEqual(hashes, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()})

    def test_errors_do_not_hide_other_rows_or_change_roles(self):
        missing = dict(self.records[0], image_path=str(self.root / 'missing.png'))
        tampered = record(self.root, 'tampered', board((80, 80)))
        Path(tampered['image_path']).write_bytes(b'corrupt')
        self.records.extend([missing, tampered])
        result = self.inspect()
        self.assertEqual([r['status'] for r in result['items'][-2:]], ['error', 'error'])
        self.assertEqual(result['groups']['fit']['errors'], 2)
        self.assertEqual(result['groups']['holdout']['detected_unique'], 1)
        self.assertIn('SHA256', result['items'][-1]['reason'])

    def test_different_exposures_of_one_view_do_not_reach_solver(self):
        image = board()
        self.records = [record(self.root, f'exposure_{index}', image - index) for index in range(9)]
        self.holdout = {self.records[-1]['image_sha256']}
        result = self.inspect()
        self.assertEqual(result['groups']['fit']['detected_unique'], 8)
        self.assertEqual(result['groups']['fit']['usable_views'], 1)
        self.assertEqual(result['groups']['holdout']['usable_views'], 0)
        self.assertEqual(result['items'][-1]['near_duplicate_of'], 1)
        self.assertEqual(result['planar_constraints']['status'], 'insufficient_views')
        self.assertEqual(result['planar_constraints']['evaluated_views'], 1)
        self.assertEqual(result['groups']['fit']['feature_regions'], [[1, 1, 0], [1, 1, 0], [0, 0, 0]])
        self.assertEqual(result['groups']['holdout']['feature_regions'], [[0, 0, 0]] * 3)
        self.assertIsNone(result['groups']['holdout']['footprint_range_pct'])
        dialog = DatasetInspectionDialog(result)
        try:
            self.assertEqual(dialog.coverage_tables['fit'].item(0, 1).text(), '1')
            self.assertEqual(dialog.coverage_tables['fit'].item(0, 2).text(), '0')
            dialog.status.setCurrentIndex(dialog.status.findData('near_duplicate'))
            self.assertEqual(dialog.table.rowCount(), 8)
        finally:
            dialog.close()
        output = self.root / 'results'
        with patch('cv2.calibrateCamera', side_effect=AssertionError('duplicate views reached solver')):
            with self.assertRaisesRegex(ValueError, '仅有 1 个可计入的靶标视图'):
                calibrate_intrinsics(self.records, 7, 6, 10, output, holdout_hashes=self.holdout)
        self.assertFalse(output.exists())

    def test_planar_constraints_distinguish_parallel_and_tilted_projections(self):
        grid = np.zeros((42, 3), dtype=np.float64)
        grid[:, :2] = np.mgrid[0:7, 0:6].T.reshape(-1, 2) * 12
        camera = np.array([[610, 0, 315], [0, 620, 236], [0, 0, 1]], dtype=float)
        files = [record(self.root, f'projection_{i}', board() - i) for i in range(8)]

        def inspect(tilted):
            projected = []
            for i in range(8):
                rotation = np.array([.20 * (i % 3 - 1), .26 * (i // 3 - 1), .1 * i]) if tilted else np.array([0., 0., .1 * i])
                points, _ = cv2.projectPoints(grid, rotation, np.array([-30. + 2 * i, -30., 245. + 4 * i]), camera, None)
                projected.append(dict(found=True, corners=points))
            with patch('scanner_app.dataset_inspection.detect_board', side_effect=projected), patch(
                    'cv2.calibrateCamera', side_effect=AssertionError('geometry check must not solve intrinsics')):
                return inspect_dataset(files, 7, 6)

        parallel, tilted = inspect(False), inspect(True)
        for result in (parallel, tilted):
            self.assertEqual(result['groups']['fit']['usable_views'], 8)
            self.assertEqual(result['planar_constraints']['evaluated_views'], 8)
        self.assertEqual(parallel['planar_constraints']['status'], 'weak')
        self.assertLess(parallel['planar_constraints']['fifth_relative_strength'], 1e-6)
        self.assertEqual(tilted['planar_constraints']['status'], 'evaluated')
        self.assertGreater(tilted['planar_constraints']['fifth_relative_strength'], .005)
        dialog = DatasetInspectionDialog(parallel)
        try:
            self.assertIn('约束偏弱', dialog.summary.text())
        finally:
            dialog.close()

    def bind_capture(self, settings):
        row = self.records[0]
        metadata = dict(row, source='hardware', serial='CAMERA', pixel_format='Mono8',
                        settings_readback=settings, exposure_us=999000, gain_db=40)
        sidecar = Path(row['image_path']).with_suffix('.json')
        sidecar.write_text(json.dumps(metadata), encoding='utf-8')
        return read_image_record(row['image_path']), sidecar

    def test_historical_readback_is_bound_to_verified_metadata_not_current_or_requested(self):
        row, sidecar = self.bind_capture(dict(ExposureTime=30000, Gain=0))
        before = sidecar.read_bytes()
        result = inspect_dataset([row], 7, 6)
        settings = result['items'][0]['capture_settings']
        self.assertEqual(settings['exposure_us'], 30000)
        self.assertEqual(settings['gain_db'], 0)
        self.assertEqual(settings['source'], 'verified_capture_metadata')
        dialog = DatasetInspectionDialog(result)
        try:
            self.assertEqual(dialog.table.item(0, 3).text(), '30 ms')
            self.assertEqual(dialog.table.item(0, 4).text(), '0 dB')
            dialog.table.selectRow(0)
            self.assertIn(str(sidecar), dialog.details.toPlainText())
            dialog.copy.click()
            self.assertEqual(json.loads(self.app.clipboard().text()), result)
        finally: dialog.close()
        self.assertEqual(sidecar.read_bytes(), before)
        sidecar.write_text(before.decode().replace('30000', '50000'), encoding='utf-8')
        failed = inspect_dataset([row], 7, 6)['items'][0]
        self.assertEqual(failed['status'], 'error')
        self.assertNotIn('capture_settings', failed)

    def test_missing_or_invalid_optional_readback_does_not_invent_values(self):
        for settings in ({}, dict(ExposureTime=True, Gain='0'), dict(ExposureTime=-1, Gain=float('nan'))):
            row, _ = self.bind_capture(settings)
            result = inspect_dataset([row], 7, 6)
            item = result['items'][0]
            self.assertEqual(item['status'], 'detected')
            self.assertIsNone(item['capture_settings']['exposure_us'])
            self.assertIsNone(item['capture_settings']['gain_db'])
            json.dumps(result, allow_nan=False)
        row = self.records[1]
        row['settings_readback'] = dict(ExposureTime=60000, Gain=12)
        item = inspect_dataset([row], 7, 6)['items'][0]
        self.assertEqual(item['capture_settings']['source'], 'unbound')
        self.assertIsNone(item['capture_settings']['exposure_us'])

    def test_metadata_and_window_mismatches_are_reported_without_detection(self):
        self.records[0]['capture_metadata'] = dict(path=str(self.root / 'absent.json'), sha256='0' * 64)
        self.records[1]['width'] = 639
        with patch('scanner_app.dataset_inspection.detect_board', wraps=lambda *args: dict(found=False, corners=[])) as detector:
            result = self.inspect()
        self.assertEqual([row['status'] for row in result['items']], ['error', 'error', 'not_detected'])
        self.assertEqual(detector.call_count, 1)

    def test_cancellation_during_detection_discards_result(self):
        cancelled = threading.Event()
        def detect(*args):
            cancelled.set()
            return dict(found=False, corners=[])
        with patch('scanner_app.dataset_inspection.detect_board', side_effect=detect):
            with self.assertRaises(TaskCancelled): self.inspect(cancel_event=cancelled)
        cancelled.clear()
        def progress(done, total, message):
            if done == 1: cancelled.set()
        with self.assertRaises(TaskCancelled): self.inspect(cancel_event=cancelled, on_progress=progress)

    def test_real_circle_grid_and_invalid_detector_output(self):
        image = np.full((480, 640), 220, np.uint8)
        for row in range(7):
            for col in range(7): cv2.circle(image, (140 + col * 50, 80 + row * 50), 12, 20, -1, cv2.LINE_AA)
        rows = [record(self.root, 'circles', image)]
        result = inspect_dataset(rows, 7, 7, target_type='symmetric_circle_grid')
        self.assertEqual(result['items'][0]['feature_count'], 49)
        with patch('scanner_app.dataset_inspection.detect_board', return_value=dict(found=True, corners=[[float('nan'), 1]])):
            result = self.inspect()
        self.assertTrue(all(row['status'] == 'error' for row in result['items']))

    def test_dialog_pagination_filter_copy_and_raw_handoff(self):
        result = self.inspect()
        result['items'] = result['items'] * 140
        dialog = DatasetInspectionDialog(result, stale=True)
        opened = []
        dialog.open_record.connect(opened.append)
        try:
            self.assertEqual(dialog.table.rowCount(), 200)
            dialog.page.setValue(3)
            self.assertEqual(dialog.table.rowCount(), 20)
            dialog.role.setCurrentIndex(dialog.role.findData('holdout'))
            self.assertEqual(dialog.table.rowCount(), 140)
            dialog.table.selectRow(0)
            dialog.copy_result()
            self.assertEqual(json.loads(self.app.clipboard().text()), result)
            dialog.preview.click()
            self.assertEqual(opened, [self.records[1]])
            self.assertEqual(len(result['items']), 420)
        finally: dialog.close()

    def make_window(self):
        from scanner_app.window import Workbench
        with patch.object(CameraWorker, 'start'), patch.object(StageWorker, 'start'):
            window = Workbench(False, persist_work=False, recovery_root=self.root / 'recovery')
        window.board_columns.setValue(7); window.board_rows.setValue(6)
        window.change_dataset(self.records, self.holdout, 'test input')
        return window

    def finish(self, window):
        deadline = time.monotonic() + 10
        while window.analysis is not None and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.005)
        self.assertIsNone(window.analysis)

    def test_real_button_runs_inspection_without_solving_and_marks_stale_settings(self):
        window = self.make_window()
        try:
            self.assertTrue(window.dataset_check_button.isEnabled())
            with patch('cv2.calibrateCamera', side_effect=AssertionError('no solve')):
                window.dataset_check_button.click()
                self.assertFalse(window.board_columns.isEnabled())
                self.finish(window)
            self.assertEqual(window.dataset_inspection_result['groups']['fit']['detected_unique'], 1)
            self.assertIn('至少还需 7 个', window.dataset_check_status.text())
            self.assertIsNone(window.last_calibration)
            self.assertEqual(window.calibration_records, self.records)
            window.board_columns.setValue(8)
            self.assertIn('设置已变', window.dataset_check_review.text())
            window.board_columns.setValue(7)
            self.assertNotIn('设置已变', window.dataset_check_review.text())
            window.change_dataset(self.records[:1], set(), 'remove')
            self.assertIn('设置已变', window.dataset_check_review.text())
        finally:
            if window.analysis: window.analysis.cancel_event.set(); self.finish(window)
            window.close(); window.deleteLater(); self.app.processEvents()

    def test_late_cancel_keeps_previous_inspection_and_result(self):
        window = self.make_window()
        old = self.inspect()
        window.dataset_inspection_result = old
        def late(**kwargs):
            kwargs['cancel_event'].set()
            return dict(old, checked_utc='should not be published')
        try:
            with patch('scanner_app.dataset_inspection.inspect_dataset', side_effect=late):
                window.dataset_check_button.click(); self.finish(window)
            self.assertIs(window.dataset_inspection_result, old)
            self.assertIn('取消', window.dataset_check_status.text())
        finally:
            window.close(); window.deleteLater(); self.app.processEvents()


if __name__ == '__main__': unittest.main()

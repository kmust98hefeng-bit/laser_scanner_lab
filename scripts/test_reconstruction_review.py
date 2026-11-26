"""Inspect real saved reconstruction fixtures; no device connections."""
from copy import deepcopy
import json
import os
from pathlib import Path
from threading import Event
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
import cv2
from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

import test_scanner_reconstruction as reconstruction_fixture
from scanner_app.reconstruction import extract_stripe
from scanner_app.reconstruction_review import inspect_frame, review_frames
from scanner_app.reconstruction_review_dialog import ReconstructionReviewDialog
from scanner_app.reconstruction_page import ReconstructionPage
from scanner_app.task_control import TaskCancelled


class ReviewFixture(unittest.TestCase):
    def setUp(self):
        self.fixture = reconstruction_fixture.ReconstructionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.report = self.fixture.reconstruct()
        self.key = self.report['frames'][0]['frame_id']


class ReviewTests(ReviewFixture):
    def test_saved_vertex_mapping_must_match_cloud_count_and_legacy_has_no_mapping(self):
        from scanner_app.cloud_io import read_result_report
        from scanner_app.reconstruction_review import frame_vertex_boundaries
        path = Path(self.report['result_path'])
        report = read_result_report(path)
        self.assertEqual(frame_vertex_boundaries(report), [33, 66])
        report['frames'][0]['vertex_count'] += 1
        path.write_text(json.dumps(report), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '逐帧顶点总数与点云不符'):
            read_result_report(path)
        report.pop('vertex_order')
        path.write_text(json.dumps(report), encoding='utf-8')
        self.assertIsNone(frame_vertex_boundaries(read_result_report(path)))

    def test_classification_explains_every_row_and_column_without_changing_algorithm(self):
        image = np.full((5, 12), 10, np.uint8)
        image[0, 3:8] = [20, 60, 130, 60, 20]
        image[2, 5], image[3, 0] = 255, 150
        image[4, 3], image[4, 9] = 180, 170
        for axis, gray in (('rows', image), ('columns', image.T)):
            profile = dict(scan_axis=axis, roi=[0, 0, gray.shape[1], gray.shape[0]], min_contrast=20)
            pixels, counts, details = extract_stripe(gray, profile, return_details=True)
            original_pixels, original_counts = extract_stripe(gray, profile)
            self.assertEqual([item['status'] for item in details],
                             ['accepted', 'low_contrast', 'saturated', 'at_roi_edge', 'ambiguous'])
            self.assertEqual(counts, original_counts)
            np.testing.assert_array_equal(pixels, original_pixels)
            np.testing.assert_array_equal(pixels[0], [5, 0] if axis == 'rows' else [0, 5])

    def test_bound_image_replay_matches_and_reports_all_reasons(self):
        payload = inspect_frame(self.report, self.key)
        self.assertTrue(payload['replay_matches'])
        self.assertEqual(payload['counts']['stripe_points'], 33)
        self.assertEqual(payload['counts']['low_contrast'], 21)
        self.assertEqual(len(payload['details']), 54)
        np.testing.assert_array_equal(payload['gray'], reconstruction_fixture.projected_stripe(0)[0])

    def test_vertex_replay_skips_rejected_rays_and_checks_the_geometry_hash(self):
        self.fixture.parameters['laser_plane']['coefficients'] = [0, 1, 0, -10]
        report = self.fixture.reconstruct()
        frame = report['frames'][0]
        self.assertEqual(frame['invalid_intersections'], 15)
        self.assertEqual(frame['vertex_count'], 18)
        vertices = np.loadtxt(report['ply_path'], skiprows=8)
        matrix = reconstruction_fixture.MATRIX
        distortion = reconstruction_fixture.DISTORTION
        transform = np.asarray(self.fixture.parameters['poses'][0]['reference_from_camera'])
        for vertex in (0, 17):
            payload = inspect_frame(report, self.key, vertex=vertex)
            pixel = payload['vertex_pixel']
            self.assertEqual(pixel[1], 35 + vertex)
            self.assertEqual(pixel, tuple(payload['pixels'][15 + vertex]))
            camera_point = (vertices[vertex] - transform[:3, 3]) @ transform[:3, :3]
            projected = cv2.projectPoints(camera_point.reshape(1, 3), np.zeros(3), np.zeros(3),
                                          matrix, distortion)[0].reshape(2)
            np.testing.assert_allclose(pixel, projected, atol=1e-6)
        self.fixture.geometry.write_bytes(self.fixture.geometry.read_bytes() + b'\n')
        payload = inspect_frame(report, self.key, vertex=0)
        self.assertTrue(payload['replay_matches'])
        self.assertNotIn('vertex_pixel', payload)
        self.assertIn('SHA256', payload['vertex_error'])

    def test_wrong_manifest_or_changed_image_cannot_be_displayed_as_original(self):
        original = self.fixture.manifest.read_bytes()
        self.fixture.manifest.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            inspect_frame(self.report, self.key)
        self.fixture.manifest.write_bytes(original)
        Path(self.fixture.records[0]['image_path']).write_bytes(b'altered')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            inspect_frame(self.report, self.key)

    def test_moved_session_requires_matching_manifest_then_uses_relative_raw(self):
        old = self.fixture.manifest.parent
        moved = old.parent / 'moved_session'
        self.assertEqual(old.parent, moved.parent)
        old.rename(moved)
        with self.assertRaisesRegex(FileNotFoundError, '重新定位'):
            inspect_frame(self.report, self.key)
        payload = inspect_frame(self.report, self.key, moved / 'manifest.jsonl')
        self.assertTrue(payload['replay_matches'])

    def test_invalid_report_counters_refused_and_algorithm_disagreement_is_explicit(self):
        bad = deepcopy(self.report)
        bad['frames'][0]['profiles'] += 1
        with self.assertRaisesRegex(ValueError, '计数'):
            review_frames(bad)
        historic = deepcopy(self.report)
        historic['frames'][0]['stripe_points'] += 1
        historic['frames'][0]['invalid_intersections'] += 1
        historic['frames'][0]['low_contrast'] -= 1
        payload = inspect_frame(historic, self.key)
        self.assertFalse(payload['replay_matches'])
        self.assertEqual(payload['differences']['stripe_points'], dict(report=34, replay=33))

    def test_cancellation_and_manifest_frame_identity_are_enforced(self):
        cancel = Event()
        cancel.set()
        with self.assertRaises(TaskCancelled):
            inspect_frame(self.report, self.key, cancel_event=cancel)
        bad = deepcopy(self.report)
        bad['frames'][0]['image_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, '身份'):
            inspect_frame(bad, self.key)


class ReviewUiTests(ReviewFixture):

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait_for(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            QTest.qWait(10)
        self.assertTrue(predicate())

    def close_dialog(self, dialog):
        dialog.reject()
        self.wait_for(lambda: dialog.worker is None)
        dialog.deleteLater()
        self.app.processEvents()

    def test_click_inspects_raw_profile_filter_and_overlay_without_mutating_pixels(self):
        dialog = ReconstructionReviewDialog(self.report)
        try:
            dialog.show()
            self.wait_for(lambda: dialog.worker is None)
            self.assertTrue(dialog.payload['replay_matches'])
            original = dialog.payload['gray'].copy()
            dialog.view.actual_size()
            point = dialog.view.mapFromScene(QPointF(54., 10.))
            QTest.mouseClick(dialog.view.viewport(), Qt.LeftButton, pos=point)
            self.assertIn('(54, 10)', dialog.profile_info.text())
            self.assertIsNotNone(dialog.plot.values)
            dialog.overlay.setChecked(False)
            self.assertTrue(all(not item.isVisible() for item in dialog.view.paths))
            np.testing.assert_array_equal(dialog.payload['gray'], original)
            dialog.filter.setCurrentIndex(1)
            self.assertIsNone(dialog.payload)
            self.assertIn('没有符合', dialog.status.text())
            dialog.filter.setCurrentIndex(0)
            self.wait_for(lambda: dialog.worker is None)
            self.assertIsNotNone(dialog.payload)
        finally:
            self.close_dialog(dialog)

    def test_quick_selection_cancels_obsolete_read_and_close_waits_for_worker(self):
        started = Event()
        key = self.key

        def slow(report, frame_id, manifest, *, cancel_event):
            if frame_id == key:
                started.set()
                cancel_event.wait(2)
                raise TaskCancelled()
            return inspect_frame(report, frame_id, manifest, cancel_event=cancel_event)

        with patch('scanner_app.reconstruction_review_dialog.inspect_frame', side_effect=slow):
            dialog = ReconstructionReviewDialog(self.report)
            try:
                dialog.show()
                self.wait_for(started.is_set)
                dialog.table.selectRow(1)
                self.wait_for(lambda: dialog.worker is None)
                self.assertEqual(dialog.payload['frame_id'], self.report['frames'][1]['frame_id'])
                started.clear()
                dialog.table.selectRow(0)
                self.wait_for(started.is_set)
                dialog.reject()
                self.wait_for(lambda: dialog.worker is None)
                self.assertFalse(dialog.isVisible())
            finally:
                self.close_dialog(dialog)

    def test_rerun_error_and_cancellation_keep_last_cloud_and_measurements(self):
        page = ReconstructionPage()
        try:
            page.show_result(self.report, np.array([[0., 0., 0.], [3., 4., 12.]]))
            page.preview.selection = [0, 1]
            previous_points = page.preview.points.copy()
            previous_summary = page.output_summary.text()
            for name, path in (('manifest_path', self.fixture.manifest), ('intrinsics_path', self.fixture.intrinsics),
                               ('geometry_path', self.fixture.geometry)):
                page.inputs[name].setText(str(path))
            for failure in (ValueError('invalid new inputs'), TaskCancelled()):
                with patch('scanner_app.reconstruction.run_reconstruction', side_effect=failure):
                    page.run_button.click()
                    self.wait_for(lambda: not page.is_running())
                self.assertIs(page.result, self.report)
                self.assertEqual(page.output_summary.text(), previous_summary)
                self.assertEqual(page.preview.selection, [0, 1])
                np.testing.assert_array_equal(page.preview.points, previous_points)
                self.assertIn('保留上一次结果', page.status.text())
                self.assertTrue(page.review_frames_button.isEnabled())
        finally:
            page.set_closing()
            self.wait_for(lambda: not page.is_running())
            page.close()


if __name__ == '__main__':
    unittest.main()

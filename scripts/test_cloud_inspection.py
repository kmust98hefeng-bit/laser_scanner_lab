"""Numerical and desktop checks for point-cloud inspection; no device access."""
import json
import os
from pathlib import Path
from threading import Event
import tempfile
import time
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PyQt5.QtGui import QMouseEvent, QWheelEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from scanner_app.cloud_io import hash_file, load_result, read_cloud
from scanner_app.cloud_view import CloudPreview, view_rotation
from scanner_app.reconstruction import _write_cloud
from scanner_app.reconstruction_page import ReconstructionPage
from scanner_app.task_control import TaskCancelled


class CloudIOTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def result(self, points):
        directory = self.root / 'result'
        directory.mkdir()
        cloud = directory / 'cloud.ply'
        _write_cloud(cloud, np.asarray(points, dtype=float))
        report = dict(schema_version=1, units='mm', source='hardware', status='completed',
                      coordinate_frame='pose-defined fixed reference frame', vertex_count=len(points),
                      accepted_frames=1, rejected_frames=0, ply_path=str(cloud), ply_relative_path='cloud.ply',
                      ply_sha256=hash_file(cloud), result_path=str(directory / 'report.json'))
        path = directory / 'report.json'
        path.write_text(json.dumps(report), encoding='utf-8')
        return path, cloud, report

    def test_bounded_preview_full_bounds_and_stable_vertex_ids(self):
        points = np.arange(60, dtype=float).reshape(-1, 3)
        points[19] = [-1000, 2000, 3000]
        _, cloud, report = self.result(points)
        result = read_cloud(cloud, 20, limit=3, expected_sha256=report['ply_sha256'])
        self.assertEqual(result['indices'].tolist(), [0, 7, 14])
        np.testing.assert_array_equal(result['points'], points[[0, 7, 14]])
        np.testing.assert_array_equal(result['bounds_mm'], [points.min(axis=0), points.max(axis=0)])

    def test_moved_result_uses_relative_cloud_and_verifies_hash(self):
        path, _, _ = self.result([[0, 0, 0], [3, 4, 12]])
        moved = self.root / 'moved'
        path.parent.rename(moved)
        report, preview = load_result(moved / 'report.json')
        self.assertEqual(report['ply_path'], str(moved / 'cloud.ply'))
        self.assertEqual(report['viewer_integrity'], 'verified')
        self.assertEqual(len(preview['points']), 2)
        cloud = moved / 'cloud.ply'
        cloud.write_bytes(cloud.read_bytes().replace(b'3 4 12', b'3 4 13'))
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            load_result(moved / 'report.json')

    def test_truncated_extra_nonfinite_and_count_mismatch_are_rejected(self):
        _, cloud, _ = self.result([[0, 0, 0], [3, 4, 12]])
        original = cloud.read_bytes()
        for payload in (original.rsplit(b'3 4 12', 1)[0], original + b'1 2 3\n',
                        original.replace(b'3 4 12', b'nan 4 12'),
                        original.replace(b'element vertex 2', b'element vertex 3')):
            cloud.write_bytes(payload)
            with self.assertRaises(ValueError):
                read_cloud(cloud, 2)

    def test_legacy_result_is_explicit_and_cancel_interrupts_reading(self):
        path, _, report = self.result([[0, 0, 0], [3, 4, 12]])
        del report['ply_sha256']
        path.write_text(json.dumps(report), encoding='utf-8')
        loaded, _ = load_result(path)
        self.assertEqual(loaded['viewer_integrity'], 'legacy_without_hash')
        cancel = Event()
        cancel.set()
        with self.assertRaises(TaskCancelled):
            load_result(path, cancel_event=cancel)

    def test_report_units_and_path_escape_are_rejected(self):
        path, _, report = self.result([[0, 0, 0]])
        report['units'] = 'm'
        path.write_text(json.dumps(report), encoding='utf-8')
        with self.assertRaises(ValueError):
            load_result(path)
        report['units'] = 'mm'
        report['ply_relative_path'] = '../outside.ply'
        path.write_text(json.dumps(report), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '超出'):
            load_result(path)


class CloudViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.view = CloudPreview()
        self.view.resize(800, 500)
        self.view.show()
        self.app.processEvents()

    def tearDown(self):
        self.view.close()

    def test_mouse_selection_measures_3d_distance_and_preserves_indices_across_views(self):
        values = []
        self.view.measurement_changed.connect(values.append)
        self.view.set_cloud([[0, 0, 0], [3, 4, 12]], [4, 99])
        self.view.set_view(1)
        self.view.set_measure_enabled(True)
        for point in self.view.projection()[0]:
            QTest.mouseClick(self.view, Qt.LeftButton, pos=QPoint(round(point[0]), round(point[1])))
        self.assertEqual(values[-1]['indices'], [4, 99])
        self.assertAlmostEqual(values[-1]['distance_mm'], 13.)
        for index in range(4):
            self.view.set_view(index)
            np.testing.assert_allclose(self.view.rotation @ self.view.rotation.T, np.eye(3), atol=1e-14)
        self.assertEqual(self.view.selection, [0, 1])
        self.assertEqual(values[-1]['distance_mm'], 13.)
        self.view.points = [[1, 1, 1]]
        self.assertEqual(self.view.selection, [])
        self.assertIsNone(values[-1])

    def test_pick_uses_front_surface_and_misses_do_not_select(self):
        self.view.points = [[0, 0, 1], [0, 0, 9]]
        self.view.set_view(1)
        self.assertEqual(self.view.pick(400, 250), 1)
        self.assertIsNone(self.view.pick(5, 5))

    def test_drag_pan_zoom_and_fit_leave_coordinates_unchanged(self):
        points = np.array([[0, 0, 0], [3, 4, 12.]])
        self.view.points = points
        initial = self.view.rotation.copy()
        QTest.mousePress(self.view, Qt.LeftButton, pos=QPoint(100, 100))
        self.app.sendEvent(self.view, QMouseEvent(QEvent.MouseMove, QPointF(160, 140), Qt.NoButton,
                                                Qt.LeftButton, Qt.NoModifier))
        QTest.mouseRelease(self.view, Qt.LeftButton, pos=QPoint(160, 140))
        self.assertFalse(np.allclose(initial, self.view.rotation))
        np.testing.assert_allclose(self.view.rotation @ self.view.rotation.T, np.eye(3), atol=1e-14)
        QTest.mousePress(self.view, Qt.RightButton, pos=QPoint(100, 100))
        self.app.sendEvent(self.view, QMouseEvent(QEvent.MouseMove, QPointF(140, 120), Qt.NoButton,
                                                Qt.RightButton, Qt.NoModifier))
        QTest.mouseRelease(self.view, Qt.RightButton, pos=QPoint(140, 120))
        np.testing.assert_array_equal(self.view.pan, [40, 20])
        self.app.sendEvent(self.view, QWheelEvent(QPointF(400, 250), QPointF(400, 250), QPoint(), QPoint(0, 120),
                                                Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False))
        self.assertGreater(self.view.zoom, 1)
        self.view.fit_view()
        self.assertEqual(self.view.zoom, 1)
        np.testing.assert_array_equal(self.view.pan, [0, 0])
        np.testing.assert_array_equal(self.view.points, points)

    def test_page_reopens_async_and_keeps_previous_result_when_next_load_fails(self):
        fixture = CloudIOTests()
        fixture.setUp()
        page = ReconstructionPage()
        try:
            path, cloud, _ = fixture.result([[0, 0, 0], [3, 4, 12]])
            self.assertTrue(page.load_report_path(path))
            self.wait_for_page(page)
            self.assertIsNotNone(page.result, page.status.text())
            self.assertEqual(page.result['viewer_integrity'], 'verified')
            page.preview.set_view(1)
            for point in page.preview.projection()[0]:
                page.preview.select_point(*point)
            page.copy_measure_button.click()
            copied = json.loads(self.app.clipboard().text())
            self.assertAlmostEqual(copied['distance_mm'], 13.)
            self.assertEqual(copied['ply_sha256'], hash_file(cloud))
            QTimer.singleShot(0, lambda: self.app.activeModalWidget().accept())
            page.expand_button.click()
            self.assertIs(page.preview_panel.parentWidget(), page.output)
            self.assertEqual(page.preview.selection, [0, 1])
            self.assertTrue(page.expand_button.isEnabled())
            previous = page.result
            cloud.write_bytes(b'broken')
            self.assertTrue(page.load_report_path(path))
            self.wait_for_page(page)
            self.assertIs(page.result, previous)
            self.assertIn('未载入', page.status.text())
        finally:
            page.set_closing()
            if page.worker:
                page.worker.wait(5000)
            page.close()
            fixture.tearDown()

    def wait_for_page(self, page):
        deadline = time.monotonic() + 5
        while page.is_running() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertFalse(page.is_running(), 'point-cloud worker did not finish')


if __name__ == '__main__':
    unittest.main()

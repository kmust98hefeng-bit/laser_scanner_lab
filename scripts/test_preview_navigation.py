"""Raw-pixel navigation and ROI mapping, independent of camera/servo devices."""
import os
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QMouseEvent, QWheelEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication
from scanner_app.widgets import PreviewCanvas, PreviewControls


class PreviewNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.canvas = PreviewCanvas(); self.canvas.resize(640, 480)
        self.gray = np.arange(640 * 480, dtype=np.uint8).reshape(480, 640)
        self.canvas.set_frame(self.gray); self.canvas.show(); self.app.processEvents()
        self.addCleanup(self.canvas.close)

    def move(self, point, buttons=Qt.NoButton):
        self.app.sendEvent(self.canvas, QMouseEvent(QEvent.MouseMove, QPointF(point), Qt.NoButton, buttons, Qt.NoModifier))

    def screen(self, x, y):
        self.canvas.update_geometry(); rect = self.canvas.image_rect
        return QPoint(round(rect.left() + x * rect.width() / self.gray.shape[1]),
                      round(rect.top() + y * rect.height() / self.gray.shape[0]))

    def test_wheel_keeps_anchor_and_native_accounts_for_display_density(self):
        anchor = QPointF(140, 180); before = self.canvas.to_pixel(anchor)
        self.app.sendEvent(self.canvas, QWheelEvent(anchor, anchor, QPoint(), QPoint(0, 120),
            Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False))
        after = self.canvas.to_pixel(anchor)
        self.assertAlmostEqual(before.x(), after.x()); self.assertAlmostEqual(before.y(), after.y())
        self.assertAlmostEqual(self.canvas.view_scale, 1.25)
        with patch.object(self.canvas, 'devicePixelRatioF', return_value=2.):
            self.canvas.native_view(); self.assertEqual(self.canvas.view_scale, .5)
        self.canvas.fit_view(); self.assertIsNone(self.canvas.view_scale); self.assertEqual(self.canvas.pan, QPointF())

    def test_pixel_value_is_original_snapshot_and_not_overlay_or_later_input_mutation(self):
        values = []; self.canvas.pixel_changed.connect(values.append)
        self.canvas.crosshair = self.canvas.grid = True
        expected = int(self.gray[100, 120]); self.gray[:] = 0
        self.canvas.zoom_at(2., QPointF(320, 240)); self.move(self.screen(120.5, 100.5))
        self.assertEqual(values[-1], dict(x=120, y=100, value=expected))
        self.app.sendEvent(self.canvas, QEvent(QEvent.Leave)); self.assertIsNone(values[-1])

    def test_pan_and_roi_use_original_coordinates_and_do_not_change_pixels(self):
        original = self.canvas.gray.copy(); self.canvas.zoom_at(2., QPointF(320, 240))
        QTest.mousePress(self.canvas, Qt.RightButton, pos=QPoint(300, 200))
        self.move(QPoint(340, 220), Qt.RightButton)
        QTest.mouseRelease(self.canvas, Qt.RightButton, pos=QPoint(340, 220))
        self.assertEqual(self.canvas.pan, QPointF(40, 20))
        self.canvas.roi_mode = True
        start, end = self.screen(200, 150), self.screen(250, 190)
        QTest.mousePress(self.canvas, Qt.LeftButton, pos=start); self.move(end, Qt.LeftButton)
        QTest.mouseRelease(self.canvas, Qt.LeftButton, pos=end)
        self.assertEqual(self.canvas.roi, [200, 150, 50, 40])
        self.canvas.fit_view(); self.assertEqual(self.canvas.roi, [200, 150, 50, 40])
        np.testing.assert_array_equal(self.canvas.gray, original)
        np.testing.assert_array_equal(self.gray, original)

    def test_edge_drag_clamps_and_escape_discards_only_pending_roi(self):
        self.canvas.roi_mode = True
        QTest.mousePress(self.canvas, Qt.LeftButton, pos=QPoint(600, 440))
        self.move(QPoint(900, 700), Qt.LeftButton)
        QTest.mouseRelease(self.canvas, Qt.LeftButton, pos=QPoint(900, 700))
        self.assertEqual(self.canvas.roi, [600, 440, 40, 40])
        QTest.mousePress(self.canvas, Qt.LeftButton, pos=QPoint(200, 150)); self.move(QPoint(300, 200), Qt.LeftButton)
        QTest.keyClick(self.canvas, Qt.Key_Escape)
        QTest.mouseRelease(self.canvas, Qt.LeftButton, pos=QPoint(300, 200))
        self.assertEqual(self.canvas.roi, [600, 440, 40, 40])

    def test_same_size_frames_preserve_view_and_new_size_clears_invalid_roi(self):
        self.canvas.zoom_at(3., QPointF(320, 240)); self.canvas.roi = [10, 20, 30, 40]
        changes = []; self.canvas.roi_changed.connect(changes.append)
        self.canvas.set_frame(self.gray.copy()); self.assertEqual(self.canvas.view_scale, 3.)
        self.assertEqual(self.canvas.roi, [10, 20, 30, 40])
        self.canvas.set_frame(np.zeros((100, 120), np.uint8))
        self.assertIsNone(self.canvas.view_scale); self.assertIsNone(self.canvas.roi)
        self.assertEqual(changes, [None])
        controls = PreviewControls(self.canvas)
        self.canvas.notify_view(); self.assertTrue(controls.native_button.isEnabled())
        self.canvas.clear_frame(); self.assertFalse(controls.native_button.isEnabled())
        controls.close(); controls.deleteLater()

    def test_invalid_input_is_rejected_without_replacing_existing_frame(self):
        previous = self.canvas.gray
        for invalid in (np.zeros((5, 5, 3), np.uint8), np.zeros((5, 5), np.uint16), np.zeros((0, 5), np.uint8)):
            with self.assertRaises(ValueError): self.canvas.set_frame(invalid)
            self.assertIs(self.canvas.gray, previous)

    def test_workbench_view_controls_do_not_submit_camera_or_motion_commands(self):
        import test_work_document as fixture
        fx = fixture.WorkDocumentTests(); fx.setUpClass(); fx.setUp()
        try:
            w = fx.w
            w.resize(1100, 760); w.show(); self.app.processEvents()
            w.canvas.set_frame(self.gray); w.calibration_canvas.set_frame(self.gray)
            self.app.processEvents()
            self.assertLess(w.canvas.geometry().bottom(), w.preview_controls.geometry().top())
            self.assertGreater(w.frame_label.width(), 0)
            fx.mocks[2].reset_mock(); fx.mocks[3].reset_mock()
            for canvas, controls in ((w.canvas, w.preview_controls), (w.calibration_canvas, w.calibration_view_controls)):
                controls.native_button.click(); self.assertIsNotNone(canvas.view_scale)
                controls.fit_button.click(); self.assertIsNone(canvas.view_scale)
            fx.mocks[2].assert_not_called(); fx.mocks[3].assert_not_called()
        finally:
            fx.tearDown()


if __name__ == '__main__': unittest.main()

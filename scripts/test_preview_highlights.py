"""Pixel highlights are display-only, use exact thresholds, and track the current raw frame."""
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import cv2
import numpy as np
from PyQt5.QtCore import QPointF
from PyQt5.QtWidgets import QApplication
from scanner_app.core import SessionStore,image_statistics
from scanner_app.widgets import PreviewCanvas,PreviewControls


class PreviewHighlightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.canvas=PreviewCanvas();self.canvas.resize(640,480);self.canvas.show()
        self.controls=PreviewControls(self.canvas)
        self.addCleanup(self.controls.close);self.addCleanup(self.canvas.close)

    def test_exact_threshold_palette_original_values_and_disabled_allocation(self):
        gray=np.tile(np.arange(256,dtype=np.uint8),(8,1))
        self.canvas.set_frame(gray);self.assertIsNone(self.canvas.highlight_image)
        for mode,expected in ((1,{255}),(2,set(range(5))),(3,set(range(5))|{255})):
            self.controls.highlight_selector.setCurrentIndex(mode)
            image=self.canvas.highlight_image
            actual={i for i in range(256) if image.pixelColor(i,0).alpha()}
            self.assertEqual(actual,expected)
            self.assertEqual(self.canvas.highlight_mode,mode)
            self.assertTrue(all(self.canvas.image.pixelColor(i,0).red()==i for i in range(256)))
            np.testing.assert_array_equal(self.canvas.gray,gray)
        self.canvas.set_highlight_mode(0);self.assertEqual(self.controls.highlight_selector.currentIndex(),0)
        self.assertIsNone(self.canvas.highlight_image)
        self.canvas.set_frame(gray);self.assertIsNone(self.canvas.highlight_image)

    def test_painted_overlay_tracks_zoom_pan_and_original_pixel_readout(self):
        gray=np.full((480,640),100,np.uint8);gray[200:280,220:300]=255;gray[200:280,340:420]=4
        self.canvas.set_frame(gray);self.canvas.set_highlight_mode(3)
        self.canvas.zoom_at(1.5,QPointF(320,240));self.canvas.pan=QPointF(11,7);self.canvas.update_geometry()
        image=self.canvas.grab().toImage()
        values=[];self.canvas.pixel_changed.connect(values.append)
        for x,y,raw in ((260,240,255),(380,240,4),(320,240,100)):
            point=QPointF(self.canvas.image_rect.left()+(x+.5)*1.5,self.canvas.image_rect.top()+(y+.5)*1.5)
            self.canvas.hover_pos=point;self.canvas.update_pixel()
            self.assertEqual(values[-1],dict(x=x,y=y,value=raw))
            color=image.pixelColor(round(point.x()),round(point.y()))
            if raw==255:self.assertGreater(color.red(),color.blue()+60)
            elif raw==4:self.assertGreater(color.blue(),color.red()+60)
            else:self.assertEqual(color.red(),100);self.assertEqual(color.blue(),100)
        self.canvas.roi=[10,10,20,20]
        self.assertGreater(self.canvas.highlight_image.pixelColor(260,240).alpha(),0)
        self.assertEqual(image_statistics(self.canvas.gray,self.canvas.roi),image_statistics(gray,self.canvas.roi))

    def test_new_frames_clear_stale_highlights_and_empty_frame_retains_user_mode(self):
        gray=np.array([[0,4,5,254,255]],np.uint8)
        self.canvas.set_highlight_mode(3);self.assertIsNone(self.canvas.highlight_image)
        self.canvas.set_frame(gray);gray[:]=100
        self.assertGreater(self.canvas.highlight_image.pixelColor(0,0).alpha(),0)
        self.canvas.set_frame(gray)
        self.assertTrue(all(self.canvas.highlight_image.pixelColor(i,0).alpha()==0 for i in range(5)))
        self.canvas.clear_frame();self.assertIsNone(self.canvas.highlight_image);self.assertEqual(self.canvas.highlight_mode,3)
        self.canvas.set_frame(np.full((20,30),255,np.uint8));self.assertEqual(self.canvas.highlight_image.width(),30)
        self.assertGreater(self.canvas.highlight_image.pixelColor(29,19).alpha(),0)
        previous=self.canvas.highlight_image
        with self.assertRaises(ValueError):self.canvas.set_frame(np.zeros((10,10),np.uint16))
        self.assertIs(self.canvas.highlight_image,previous)
        for mode in (-1,4,True,'3'):
            with self.assertRaises(ValueError):self.canvas.set_highlight_mode(mode)

    def test_highlighted_original_saves_identical_mono8_and_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            gray=np.tile(np.arange(256,dtype=np.uint8),(120,1));raw=gray.copy()
            self.canvas.set_frame(gray);self.canvas.set_highlight_mode(3)
            self.canvas.roi=[0,0,50,100]
            record=SessionStore(Path(directory)).save(gray,dict(source='demo',serial='TEST',pixel_format='Mono8',width=256,height=120),{},roi=self.canvas.roi)
            saved=cv2.imread(record['image_path'],cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(saved,raw);np.testing.assert_array_equal(self.canvas.gray,raw)
            self.assertEqual(record['image_statistics'],image_statistics(raw,self.canvas.roi))

    def test_workbench_controls_independent_no_hardware_commands_and_narrow_layout(self):
        import test_work_document as fixture
        fx=fixture.WorkDocumentTests();fx.setUpClass();fx.setUp()
        try:
            w=fx.w;w.resize(1100,760);w.show();self.app.processEvents()
            gray=np.full((480,640),255,np.uint8)
            w.canvas.set_frame(gray);w.calibration_canvas.set_frame(gray)
            fx.mocks[2].reset_mock();fx.mocks[3].reset_mock()
            w.preview_controls.highlight_selector.setCurrentIndex(3)
            self.assertEqual(w.canvas.highlight_mode,3);self.assertEqual(w.calibration_canvas.highlight_mode,0)
            w.calibration_view_controls.highlight_selector.setCurrentIndex(2)
            self.app.processEvents();self.app.processEvents()
            self.assertEqual(w.calibration_canvas.highlight_mode,2)
            self.assertLess(w.canvas.geometry().bottom(),w.preview_controls.geometry().top())
            w.switch_page(1);w.calibration_tabs.setCurrentIndex(0);self.app.processEvents();self.app.processEvents()
            self.assertLess(w.calibration_canvas.geometry().bottom(),w.calibration_view_controls.geometry().top())
            fx.mocks[2].assert_not_called();fx.mocks[3].assert_not_called()
        finally:fx.tearDown()


if __name__=='__main__':unittest.main()

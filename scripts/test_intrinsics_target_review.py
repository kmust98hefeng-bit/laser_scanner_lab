"""Fresh feature inspection cannot replace frozen report statistics or wrong-image overlays."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import cv2
import numpy as np
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication,QDialog
from scanner_app.intrinsics_review import load_intrinsics_review,read_review_image
from scanner_app.intrinsics_review_dialog import IntrinsicsReviewDialog
from scanner_app.intrinsics_target_review import inspect_target,target_spec


def target_image(kind):
    gray=np.full((480,640),220,np.uint8)
    if kind=='checkerboard':
        for row in range(7):
            for col in range(10):
                gray[80+row*40:80+(row+1)*40,100+col*40:100+(col+1)*40]=20 if (row+col)%2==0 else 220
    else:
        for row in range(7):
            for col in range(7):cv2.circle(gray,(140+col*50,80+row*50),12,20,-1,cv2.LINE_AA)
    return gray


def write_fixture(root,kind='checkerboard'):
    images=[]
    for index in range(3):
        gray=target_image(kind) if index<2 else np.full((480,640),220,np.uint8)
        gray[0,0]=index
        path=root/f'image_{index}.png';path.write_bytes(cv2.imencode('.png',gray)[1].tobytes())
        images.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    board=dict(inner_columns=9,inner_rows=6,square_mm=10) if kind=='checkerboard' else dict(type=kind,columns=7,rows=7,pitch_mm=10)
    report=dict(model='OpenCV pinhole + Brown distortion',image_size=[640,480],
        camera_matrix=[[600,0,320],[0,600,240],[0,0,1]],distortion=[0]*5,source='demo',serial='SYNTHETIC',board=board,
        used_images=images[:2],per_image_rms_px=[.2,.8],holdout=dict(selected=0,evaluated=0,images=[]),
        rejected_images=[dict(images[2],role='fit',reason='target_not_detected')])
    path=root/'intrinsics.json';path.write_text(json.dumps(report),encoding='utf-8')
    return path


class IntrinsicsTargetReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        self.path=write_fixture(self.root);self.review=load_intrinsics_review(self.path)

    def wait(self,predicate):
        deadline=time.monotonic()+5
        while not predicate() and time.monotonic()<deadline:self.app.processEvents();time.sleep(.005)
        self.assertTrue(predicate())

    def close(self,d):
        d.reject();self.wait(lambda:d.worker is None);d.deleteLater();self.app.processEvents()

    def dialog(self):
        d=IntrinsicsReviewDialog(self.review);d.show();self.addCleanup(lambda:self.close(d))
        self.wait(lambda:d.worker is None);return d

    def test_real_checker_and_circle_detectors_preserve_statistics_and_originals(self):
        for kind,count in (('checkerboard',54),('symmetric_circle_grid',49)):
            path=write_fixture(self.root,kind);review=load_intrinsics_review(path)
            before={p:p.read_bytes() for p in self.root.iterdir()}
            value=read_review_image(review,0);result=inspect_target(review,0,value['gray'])
            self.assertTrue(result['found']);self.assertEqual(len(result['points']),count)
            self.assertGreater(result['coverage_pct'],10);self.assertEqual(result['report_sha256'],review['report_sha256'])
            self.assertEqual(review['report']['per_image_rms_px'],[.2,.8])
            rejected=inspect_target(review,2,read_review_image(review,2)['gray'])
            self.assertFalse(rejected['found']);self.assertEqual(rejected['points'],[])
            for path,content in before.items():self.assertEqual(path.read_bytes(),content)

    def test_overlay_uses_half_pixel_and_can_hide_without_changing_raw_image(self):
        d=self.dialog();gray=d.view.gray.copy();d.inspect_button.click();self.wait(lambda:d.worker is None)
        result=d.target_check;self.assertTrue(result['found']);self.assertIn('54',d.target_status.text())
        self.assertIn('报告 RMS 0.800000',d.description.text())
        np.testing.assert_array_equal(d.view.gray,gray)
        first=d.view.paths[0].path().elementAt(0)
        self.assertAlmostEqual(first.x,result['points'][0][0]+.5);self.assertAlmostEqual(first.y,result['points'][0][1]+.5)
        d.resize(900,650);self.app.processEvents();self.app.processEvents()
        self.assertLess(d.view.geometry().bottom(),d.target_status.geometry().top())
        self.assertLess(d.review_scroll.geometry().bottom(),d.inspect_button.geometry().top())
        d.overlay.setChecked(False);self.assertTrue(all(not item.isVisible() for item in d.view.paths))
        d.overlay.setChecked(True);self.assertTrue(all(item.isVisible() for item in d.view.paths))
        d.filter.setCurrentIndex(3);self.wait(lambda:d.worker is None)
        self.assertIsNone(d.target_check);d.inspect_button.click();self.wait(lambda:d.worker is None)
        self.assertFalse(d.target_check['found']);self.assertIn('未检出完整',d.target_status.text())
        self.assertEqual(d.view.paths,[])

    def test_missing_invalid_spec_and_read_limits_do_not_guess_or_decode(self):
        for board in (None,dict(type='unknown'),dict(inner_columns=True,inner_rows=6),dict(inner_columns=50,inner_rows=6)):
            with self.assertRaises(ValueError):target_spec(dict(board=board))
        self.review['report'].pop('board');d=self.dialog()
        self.assertFalse(d.inspect_button.isEnabled());self.assertTrue(d.reload_button.isEnabled())
        with patch('scanner_app.intrinsics_review.MAX_REVIEW_BYTES',1),patch('scanner_app.intrinsics_review.cv2.imdecode') as decode:
            with self.assertRaisesRegex(ValueError,'256 MiB'):read_review_image(self.review,0)
            decode.assert_not_called()
        with patch('scanner_app.intrinsics_review.MAX_REVIEW_PIXELS',1),patch('scanner_app.intrinsics_review.cv2.imdecode') as decode:
            with self.assertRaisesRegex(ValueError,'一亿像素'):read_review_image(self.review,0)
            decode.assert_not_called()

    def test_changed_image_refuses_detection_then_retry_can_recover(self):
        d=self.dialog();path=Path(self.review['rows'][d.selected_index()]['path']);raw=path.read_bytes()
        path.write_bytes(raw+b'changed')
        with patch('scanner_app.intrinsics_review_dialog.inspect_target') as detect:
            d.inspect_button.click();self.wait(lambda:d.worker is None);detect.assert_not_called()
        self.assertIsNone(d.target_check);self.assertIsNone(d.view.gray);self.assertIn('SHA256',d.status.text())
        path.write_bytes(raw);d.inspect_button.click();self.wait(lambda:d.worker is None)
        self.assertTrue(d.target_check['found'])

    def test_slow_detector_cancel_returns_without_publishing_and_ui_keeps_running(self):
        from scanner_app.intrinsics_target_review import detect_board
        d=self.dialog();entered,release=Event(),Event();ticks=[]
        def slow(*args):entered.set();release.wait(4);return detect_board(*args)
        timer=QTimer();timer.setInterval(5);timer.timeout.connect(lambda:ticks.append(1));timer.start()
        with patch('scanner_app.intrinsics_target_review.detect_board',side_effect=slow):
            d.inspect_button.click();self.assertTrue(entered.wait(2));self.wait(lambda:len(ticks)>2)
            d.cancel_button.click();self.assertIsNotNone(d.worker);self.assertFalse(d.inspect_button.isEnabled())
            release.set();self.wait(lambda:d.worker is None)
        timer.stop();self.assertIsNone(d.target_check);self.assertIsNone(d.view.gray);self.assertIn('已取消',d.status.text())
        d.reload_button.click();self.wait(lambda:d.worker is None);self.assertIsNotNone(d.view.gray)

    def test_selection_and_close_during_detection_discard_late_overlay(self):
        from scanner_app.intrinsics_target_review import detect_board
        d=self.dialog()
        for close in (False,True):
            entered,release=Event(),Event()
            def slow(*args):entered.set();release.wait(4);return detect_board(*args)
            with patch('scanner_app.intrinsics_target_review.detect_board',side_effect=slow):
                d.inspect_button.click();self.assertTrue(entered.wait(2))
                if close:
                    d.done(QDialog.Rejected);d.done(QDialog.Accepted)
                    self.assertEqual(d.pending_done,QDialog.Rejected)
                else:d.filter.setCurrentIndex(3)
                release.set();self.wait(lambda:d.worker is None and d.pending is None)
            self.assertIsNone(d.target_check)
            if close:self.assertFalse(d.isVisible())
            else:
                self.assertEqual(d.selected_index(),2);self.assertEqual(int(d.view.gray[0,0]),2)
                d.filter.setCurrentIndex(0);d.table.selectRow(0);self.wait(lambda:d.worker is None)


if __name__=='__main__':unittest.main()

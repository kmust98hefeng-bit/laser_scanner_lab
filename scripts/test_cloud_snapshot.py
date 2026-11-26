"""Shareable view snapshots remain tied to the displayed sample, without device I/O."""
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
import time
import unittest
from unittest.mock import patch
import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication
from scanner_app.cloud_io import load_result
from scanner_app.cloud_snapshot import capture_snapshot,save_snapshot,pixel_hash,METADATA_KEY
from scanner_app.reconstruction_page import ReconstructionPage
from scanner_app.task_control import TaskCancelled
import test_cloud_inspection as fixtures


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.fx=fixtures.CloudIOTests();self.fx.setUp();self.root=self.fx.root
        path,self.cloud,report=self.fx.result([[0,0,0],[3,4,12],[8,-2,3]])
        report['source']='demo';path.write_text(json.dumps(report),encoding='utf-8')
        self.report,self.preview=load_result(path)
        self.page=ReconstructionPage();self.page.show_result(self.report,self.preview);self.page.show()
        self.app.processEvents();self.page.preview.resize(800,500)
        self.page.preview.selection=[0,1]
        self.before={str(p):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}

    def wait(self,predicate):
        end=time.monotonic()+5
        while not predicate() and time.monotonic()<end:self.app.processEvents();time.sleep(.005)
        self.assertTrue(predicate())

    def tearDown(self):
        self.page.set_closing();self.wait(lambda:self.page.worker is None)
        self.page.close();self.page.deleteLater();self.app.processEvents();self.fx.tearDown()

    def capture(self):return capture_snapshot(self.page.preview,self.report,'斜视图')

    def test_png_roundtrip_has_exact_pixels_bound_hashes_and_3d_measurement(self):
        image,meta=self.capture();destination=self.root/'view.png'
        result=save_snapshot(image,destination)
        loaded=QImage(str(destination));saved=json.loads(loaded.text(METADATA_KEY))
        self.assertEqual(saved,meta);self.assertEqual(pixel_hash(loaded),meta['rgba_sha256'])
        self.assertEqual(meta['measurement']['distance_mm'],13)
        self.assertEqual(meta['measurement']['indices'],[0,1])
        self.assertEqual(meta['report_sha256'],self.report['viewer_report_sha256'])
        self.assertEqual(meta['ply_sha256'],self.report['viewer_ply_sha256'])
        self.assertIn('演示数据',meta['caption']['header']);self.assertIn('13 mm',meta['caption']['footer'])
        self.assertFalse(meta['source_files_rechecked']);self.assertEqual(result['path'],str(destination))
        for path,raw in self.before.items():self.assertEqual(Path(path).read_bytes(),raw)

    def test_view_state_and_canvas_pixels_are_frozen_independently_of_later_interaction(self):
        view=self.page.preview;view.set_view(2);view.zoom=1.7;view.pan=np.array([12.,-6.])
        image,meta=self.capture();x,y,w,h=meta['viewport_image_rect']
        self.assertEqual(pixel_hash(image.copy(x,y,w,h)),pixel_hash(view.grab().toImage()))
        view.set_view(1);view.clear_measurement();view.pan[:]=100
        save_snapshot(image,self.root/'frozen.png')
        saved=json.loads(QImage(str(self.root/'frozen.png')).text(METADATA_KEY))
        self.assertEqual(saved['view']['zoom'],1.7);self.assertEqual(saved['view']['pan_logical_px'],[12.,-6.])
        self.assertEqual(saved['measurement']['distance_mm'],13)

    def test_legacy_source_single_selection_and_no_selection_are_explicit(self):
        self.report['viewer_source_integrity']='legacy_without_hash'
        for selection in ([],[0]):
            self.page.preview.selection=selection
            _,meta=self.capture()
            self.assertNotIn('distance_mm',meta['measurement'])
            self.assertIn('旧来源',meta['caption']['footer'])
            self.assertIn('未选择' if not selection else '仅选择 A',meta['caption']['footer'])

    def test_cancel_each_stage_and_write_failure_leave_old_file_and_no_temporary_files(self):
        image,_=self.capture();destination=self.root/'existing.png';destination.write_bytes(b'previous')
        for phase in range(3):
            event=Event()
            def progress(done,total,message):
                if done==phase:event.set()
            with self.assertRaises(TaskCancelled):save_snapshot(image,destination,overwrite=True,cancel_event=event,on_progress=progress)
            self.assertEqual(destination.read_bytes(),b'previous');self.assertEqual(list(self.root.glob('.luma_view_*')),[])
        with patch('scanner_app.cloud_snapshot.os.fsync',side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError,'disk full'):save_snapshot(image,destination,overwrite=True)
        self.assertEqual(destination.read_bytes(),b'previous');self.assertEqual(list(self.root.glob('.luma_view_*')),[])

    def test_no_clobber_destination_races_and_readback_corruption_are_rejected(self):
        image,_=self.capture();destination=self.root/'race.png';destination.write_bytes(b'old')
        with self.assertRaises(FileExistsError):save_snapshot(image,destination)
        def race(done,total,message):
            if done==2:destination.write_bytes(b'external change')
        with self.assertRaisesRegex(OSError,'发生变化'):save_snapshot(image,destination,overwrite=True,on_progress=race)
        self.assertEqual(destination.read_bytes(),b'external change')
        def corrupt(done,total,message):
            if done==1:
                for temporary in self.root.glob('.luma_view_*'):temporary.write_bytes(b'broken PNG')
        with self.assertRaisesRegex(OSError,'回读'):save_snapshot(image,self.root/'broken.png',on_progress=corrupt)
        self.assertFalse((self.root/'broken.png').exists());self.assertEqual(list(self.root.glob('.luma_view_*')),[])

    def test_actual_save_button_and_extension_collision_preserve_result_and_selection(self):
        destination=self.root/'selected.png';old=self.page.result
        with patch('scanner_app.reconstruction_page.QFileDialog.getSaveFileName',return_value=(str(destination),'PNG')):
            self.page.snapshot_button.click();self.wait(lambda:self.page.worker is None)
        self.assertIs(self.page.result,old);self.assertEqual(self.page.preview.selection,[0,1])
        self.assertEqual(self.page.snapshot_path.text(),str(destination));raw=destination.read_bytes()
        with patch('scanner_app.reconstruction_page.QFileDialog.getSaveFileName',return_value=(str(destination.with_suffix('')),'PNG')):
            self.page.snapshot_button.click();self.app.processEvents()
        self.assertIn('追加',self.page.status.text());self.assertEqual(destination.read_bytes(),raw)
        self.assertTrue(self.page.save_snapshot_to(self.root/'wrong.jpg'))  # worker reports invalid suffix
        self.wait(lambda:self.page.worker is None);self.assertIn('.png',self.page.status.text())

    def test_slow_save_allows_interaction_and_existing_close_cancellation(self):
        release=Event();started=Event();original=save_snapshot
        def slow(*args,**kwargs):started.set();release.wait(5);return original(*args,**kwargs)
        destination=self.root/'cancelled.png'
        try:
            with patch('scanner_app.cloud_snapshot.save_snapshot',side_effect=slow):
                self.assertTrue(self.page.save_snapshot_to(destination));self.wait(started.is_set)
                self.assertFalse(self.page.snapshot_button.isEnabled())
                ticks=[];QTimer.singleShot(0,lambda:ticks.append(1));self.wait(lambda:bool(ticks))
                self.page.preview.set_view(1);self.page.set_closing();self.assertTrue(self.page.is_running())
                release.set();self.wait(lambda:self.page.worker is None)
                self.assertFalse(destination.exists());self.assertIs(self.page.result,self.report)
        finally:release.set()

    def test_high_dpi_snapshot_preserves_full_resolution_and_embedded_viewport(self):
        code='''from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication
QApplication.setAttribute(Qt.AA_EnableHighDpiScaling,True)
from scanner_app.cloud_view import CloudPreview
from scanner_app.cloud_snapshot import capture_snapshot,pixel_hash
app=QApplication([]);v=CloudPreview();v.resize(600,400);v.set_cloud([[0,0,0],[3,4,12]]);v.show();app.processEvents()
r=dict(units='mm',source='demo',vertex_count=2,result_path='report.json')
image,m=capture_snapshot(v,r,'XY');x,y,w,h=m['viewport_image_rect']
assert m['view']['device_pixel_ratio']==2
assert w==1200 and h==800
assert pixel_hash(image.copy(x,y,w,h))==pixel_hash(v.grab().toImage())
v.close()
'''
        env={**os.environ,'QT_SCALE_FACTOR':'2','PYTHONPATH':str(Path(__file__).resolve().parent)}
        result=subprocess.run([sys.executable,'-X','utf8','-c',code],env=env,capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_export_from_expanded_view_does_not_enable_nested_expansion(self):
        errors=[]
        def exercise():
            dialog=QApplication.activeModalWidget()
            try:
                self.assertIs(dialog,self.page.expanded_dialog)
                self.assertTrue(self.page.save_snapshot_to(self.root/'expanded.png'))
                self.wait(lambda:self.page.worker is None)
                self.assertFalse(self.page.expand_button.isEnabled())
                self.page.expand_preview()
                self.assertIs(QApplication.activeModalWidget(),dialog)
            except Exception as exc:errors.append(exc)
            finally:dialog.reject()
        QTimer.singleShot(0,exercise);self.page.expand_preview()
        self.assertEqual(errors,[])
        self.assertIsNone(self.page.expanded_dialog);self.assertTrue(self.page.expand_button.isEnabled())
        self.assertTrue((self.root/'expanded.png').is_file())

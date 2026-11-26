"""Offline scan library navigation always delegates to fresh task verification."""
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import Mock,patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication,QDialog
from scanner_app.scan_job import ScanJob,ScanPlan,run_scan
from scanner_app.scan_catalog import list_scan_jobs
from scanner_app.scan_catalog_dialog import ScanCatalogDialog
from scanner_app.scan_page import ScanPage
from scanner_app.task_control import TaskCancelled
import test_scan_job as fixtures


class ScanCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.plan=ScanPlan('demo','CAM-DEMO',(16,12),(0.,15.),2000.,0.,settle_s=.1)
        self.job=ScanJob.create(self.plan,self.root);self.path=self.job.directory/'scan_job.json'
        self.dialogs=[]

    def wait(self,predicate):
        end=time.monotonic()+5
        while not predicate() and time.monotonic()<end:self.app.processEvents();time.sleep(.005)
        self.assertTrue(predicate())

    def tearDown(self):
        for d in self.dialogs:d.reject();self.wait(lambda:d.worker is None);d.deleteLater()
        self.app.processEvents();self.temp.cleanup()

    def dialog(self,root=None,source='demo'):
        d=ScanCatalogDialog(root or self.root,source);self.dialogs.append(d);d.show();self.wait(lambda:d.worker is None);return d

    def test_read_only_mixed_catalog_keeps_corruption_visible_without_reading_raw(self):
        hardware=ScanJob.create(replace(self.plan,source='hardware',camera_serial='CAM-HW'),self.root)
        bad=self.root/'broken';bad.mkdir();(bad/'scan_job.json').write_bytes(b'broken')
        before={str(p):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with patch.object(ScanJob,'committed',side_effect=AssertionError('catalog must not read captures')):
            result=list_scan_jobs(self.root)
        self.assertEqual(len(result['rows']),3)
        self.assertEqual({r['source'] for r in result['rows']},{'demo','hardware','unknown'})
        broken=next(r for r in result['rows'] if not r['valid']);self.assertTrue(broken['error'])
        self.assertEqual({str(p):p.read_bytes() for p in self.root.rglob('*') if p.is_file()},before)
        (hardware.directory/'session.json').write_bytes(b' '*2_000_001)
        with self.assertRaisesRegex(ValueError,'过大'):ScanJob.load(hardware.directory/'scan_job.json')

    def test_empty_missing_root_cancel_limit_and_link_skip_do_not_create_files(self):
        missing=self.root/'missing';self.assertEqual(list_scan_jobs(missing)['rows'],[]);self.assertFalse(missing.exists())
        cancel=Event();cancel.set()
        with self.assertRaises(TaskCancelled):list_scan_jobs(self.root,cancel_event=cancel)
        with patch('scanner_app.scan_catalog.MAX_ENTRIES',0):
            with self.assertRaisesRegex(ValueError,'10,000'):list_scan_jobs(self.root)
        with patch.object(Path,'is_symlink',return_value=True):
            result=list_scan_jobs(self.root)
        self.assertEqual(result['rows'],[]);self.assertEqual(result['skipped_links'],1)

    def test_header_change_during_listing_is_rejected_and_time_sort_uses_actual_offsets(self):
        original=ScanJob.describe
        def mutate(path):
            result=original(path);Path(path).write_bytes(Path(path).read_bytes()+b' ');return result
        with patch.object(ScanJob,'describe',side_effect=mutate):result=list_scan_jobs(self.root)
        self.assertFalse(result['rows'][0]['valid']);self.assertIn('变化',result['rows'][0]['error'])
        second=ScanJob.create(self.plan,self.root)
        for path,created in ((self.path,'2026-11-13T09:00:00+00:00'),(second.directory/'scan_job.json','2026-11-13T16:00:00+08:00')):
            value=json.loads(path.read_bytes());value['created_utc']=created;path.write_text(json.dumps(value),encoding='utf-8')
        self.assertEqual(list_scan_jobs(self.root)['rows'][0]['job_id'],self.job.job_id)

    def test_pagination_filters_source_gate_and_copy_do_not_claim_verified_captures(self):
        base=list_scan_jobs(self.root);item=base['rows'][0]
        base['rows']=[dict(item,title=f'Task {i}',job_id=f'{i:032x}',path=str(self.root/f'task_{i}/scan_job.json')) for i in range(405)]
        base['rows'][404]['source']='hardware'
        with patch('scanner_app.scan_catalog_dialog.list_scan_jobs',return_value=base):d=self.dialog()
        self.assertEqual(d.table.rowCount(),200);self.assertEqual(d.page.maximum(),3)
        d.filter.setCurrentIndex(1);d.page.setValue(3);self.assertEqual(d.table.rowCount(),5)
        d.table.selectRow(4);self.assertFalse(d.open_button.isEnabled());self.assertIn('来源与当前窗口不同',d.details.toPlainText())
        d.copy_button.click();copied=json.loads(self.app.clipboard().text())
        self.assertFalse(copied['source_files_verified']);self.assertEqual(copied['task']['job_id'],f'{404:032x}')
        d.search.setText('Task 404');self.assertEqual(d.table.rowCount(),1)
        d.search.setText('not present');self.assertIsNone(d.selected());self.assertFalse(d.open_button.isEnabled())

    def test_failed_refresh_and_late_cancel_preserve_old_snapshot_then_shrinking_refresh_works(self):
        second=ScanJob.create(self.plan,self.root);d=self.dialog();d.table.selectRow(1)
        snapshot=d.snapshot
        with patch('scanner_app.scan_catalog_dialog.list_scan_jobs',side_effect=OSError('unavailable')):
            d.refresh_button.click();self.wait(lambda:d.worker is None)
        self.assertIs(d.snapshot,snapshot);self.assertIn('保留',d.status.text())
        d.refresh();worker=d.worker;self.assertTrue(worker.wait(5000));worker.cancel_event.set();self.app.processEvents()
        self.assertIs(d.snapshot,snapshot);self.assertIn('取消',d.status.text())
        smaller=dict(snapshot,rows=[snapshot['rows'][0]])
        with patch('scanner_app.scan_catalog_dialog.list_scan_jobs',return_value=smaller):
            d.refresh();self.wait(lambda:d.worker is None)
        self.assertEqual(d.table.rowCount(),1);self.assertIsNotNone(d.selected())

    def test_close_waits_for_reader_keeps_first_intent_and_ui_remains_responsive(self):
        release=Event();started=Event();value=list_scan_jobs(self.root)
        def slow(*args,**kwargs):started.set();release.wait(5);return value
        with patch('scanner_app.scan_catalog_dialog.list_scan_jobs',side_effect=slow):
            d=ScanCatalogDialog(self.root,'demo');self.dialogs.append(d);d.show()
            try:
                self.wait(started.is_set);ticks=[];QTimer.singleShot(0,lambda:ticks.append(1));self.wait(lambda:bool(ticks))
                d.accept();d.reject();self.assertTrue(d.isVisible());self.assertEqual(d.pending_done,QDialog.Accepted)
                self.assertFalse(d.open_button.isEnabled());release.set();self.wait(lambda:d.worker is None)
                self.assertIsNone(d.snapshot);self.assertEqual(d.result(),QDialog.Accepted);self.assertFalse(d.isVisible())
            finally:release.set()

    def test_actual_library_button_opens_and_verifies_saved_stations_without_device_commands(self):
        run_scan(self.job,fixtures.Stage(),fixtures.Camera(),Event())
        camera=Mock();page=ScanPage(camera,demo=True,root=self.root);errors=[]
        def choose():
            d=QApplication.activeModalWidget()
            try:self.wait(lambda:d.worker is None);d.open_button.click()
            except Exception as exc:errors.append(exc);d.reject()
        try:
            QTimer.singleShot(0,choose);page.catalog_button.click();self.wait(lambda:page.worker is None)
            self.assertEqual(errors,[]);self.assertEqual(page.job.job_id,self.job.job_id)
            self.assertEqual(len(page.records),2);self.assertTrue(page.records_current);self.assertFalse(camera.mock_calls)
        finally:page.set_closing();self.wait(lambda:page.worker is None);page.close();page.deleteLater()

    def test_replaced_task_identity_is_not_opened_as_old_catalog_selection(self):
        row=list_scan_jobs(self.root)['rows'][0]
        value=json.loads(self.path.read_bytes());value['job_id']='0'*32;self.path.write_text(json.dumps(value),encoding='utf-8')
        camera=Mock();page=ScanPage(camera,demo=True,root=self.root)
        try:
            page.open_job(row['path'],expected_identity=(row['job_id'],row['plan_sha256']));self.wait(lambda:page.worker is None)
            self.assertIsNone(page.job);self.assertIn('目录列表',page.status.text());self.assertFalse(camera.mock_calls)
        finally:page.close();page.deleteLater()

    def test_valid_catalog_header_cannot_bypass_corrupt_raw_image_checks(self):
        run_scan(self.job,fixtures.Stage(),fixtures.Camera(),Event());records=self.job.committed()
        raw=self.job.directory/records[0]['image_relative_path'];raw.write_bytes(b'changed')
        row=list_scan_jobs(self.root)['rows'][0];self.assertTrue(row['valid'])
        camera=Mock();page=ScanPage(camera,demo=True,root=self.root)
        try:
            page.loaded(self.job,records);previous=page.job
            page.open_job(row['path'],expected_identity=(row['job_id'],row['plan_sha256']));self.wait(lambda:page.worker is None)
            self.assertIs(page.job,previous);self.assertFalse(page.records_current);self.assertIn('哈希不符',page.status.text())
            self.assertFalse(camera.mock_calls)
        finally:page.close();page.deleteLater()

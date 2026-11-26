"""Committed reports are recoverable without recomputation or trusting changed content."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
from scanner_app.axis_calibration_page import AxisCalibrationPage, AxisWorker
from scanner_app.laser_calibration_page import LaserCalibrationPage, LaserCalibrationWorker
from scanner_app.saved_result import SavedResultNotice, bind_intrinsics_result
from scanner_app.services import AnalysisWorker
from scanner_app.task_progress import TaskProgress
import test_calibration_report as report_fixtures
from test_intrinsics_context import sample_report
import test_work_document as work_fixtures


class SavedCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        report_fixtures.CalibrationReportTests.setUpClass()
        cls.app=report_fixtures.CalibrationReportTests.app;cls.reports=report_fixtures.CalibrationReportTests.reports

    @classmethod
    def tearDownClass(cls): report_fixtures.CalibrationReportTests.tearDownClass()

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def wait(self,predicate):
        end=time.monotonic()+5
        while not predicate() and time.monotonic()<end:self.app.processEvents();time.sleep(.005)
        self.assertTrue(predicate())

    def copy(self,kind):
        result=deepcopy(self.reports[kind]);p=self.root/(kind+'.json')
        p.write_bytes(Path(result['result_path']).read_bytes());result['result_path']=str(p)
        return result,p

    def test_all_solvers_distinguish_before_commit_failure_from_after_commit_read_failure(self):
        _,intrinsics=sample_report(self.root)
        for kind,worker_type,module,result in (
            ('axis',AxisWorker,'scanner_app.axis_calibration.run_axis_calibration',self.copy('axis')[0]),
            ('laser',LaserCalibrationWorker,'scanner_app.laser_calibration.run_laser_calibration',self.copy('laser')[0]),
            ('intrinsics',AnalysisWorker,'scanner_app.services.calibrate_intrinsics',intrinsics)):
            for committed in (False,True):
                worker=worker_type('calibrate',{}) if kind=='intrinsics' else worker_type({},None)
                pending=[];failed=[];completed=[]
                worker.saved_unverified.connect(lambda r,e:pending.append((r,e)))
                (worker.error if kind=='intrinsics' else worker.failed).connect(failed.append)
                (worker.result if kind=='intrinsics' else worker.completed).connect(completed.append)
                loader='scanner_app.saved_result.bind_intrinsics_result' if kind=='intrinsics' else 'scanner_app.calibration_report.bind_saved_report'
                with (patch(module,return_value=result,side_effect=None if committed else OSError('solver failed')),
                      patch(loader,side_effect=OSError('report temporarily unavailable'))):
                    worker.start();self.wait(lambda:not worker.isRunning());self.app.processEvents()
                self.assertEqual(completed,[])
                self.assertEqual(bool(pending),committed);self.assertEqual(bool(failed),not committed)
                if committed:self.assertEqual(pending[0][0]['result_path'],result['result_path'])
                worker.deleteLater()

    def test_axis_and_laser_buttons_recover_without_solver_and_keep_previous_until_verified(self):
        for kind,page_type in (('axis',AxisCalibrationPage),('laser',LaserCalibrationPage)):
            page=page_type();old=deepcopy(self.reports[kind]);page.show_result(old)
            new,path=self.copy(kind);raw=path.read_bytes();path.write_bytes(b'incomplete')
            try:
                page.show_saved_unverified(new,'read failed')
                (page.refresh if kind=='axis' else page.refresh_actions)()
                page.saved_notice.retry_button.click();self.wait(lambda:page.worker is None)
                self.assertIs(page.result,old);self.assertIsNotNone(page.saved_notice.pending)
                self.assertIn('尚未通过',page.saved_notice.message.text())
                path.write_bytes(raw)
                with patch(f'scanner_app.{kind}_calibration.run_{kind}_calibration',side_effect=AssertionError('must not solve')):
                    page.saved_notice.retry_button.click();self.wait(lambda:page.worker is None)
                self.assertEqual(page.result['result_path'],str(path));self.assertTrue(page.saved_notice.isHidden())
                self.assertIn('未重新求解',page.status.text());self.assertEqual(path.read_bytes(),raw)
                self.assertIn('viewer_report_sha256',page.result)
            finally:page.set_closing();self.wait(lambda:page.worker is None);page.close();page.deleteLater()

    def test_changed_valid_reports_cannot_replace_original_computation_on_retry(self):
        for kind in ('axis','laser'):
            result,path=self.copy(kind);raw=path.read_bytes();changed=json.loads(raw)
            if kind=='axis':changed['reference_deg']+=1
            else:changed['laser_plane']['coefficients'][3]+=1
            path.write_text(json.dumps(changed),encoding='utf-8')
            notice=SavedResultNotice();progress=TaskProgress();received=[];notice.recovered.connect(received.append)
            notice.offer(result,'unverified');worker=notice.make_worker(kind,progress)
            worker.start();self.wait(lambda:not worker.isRunning());self.app.processEvents()
            self.assertEqual(received,[]);self.assertIn('写出后内容发生变化',notice.message.text())
            self.assertIsNotNone(notice.pending);notice.close();progress.finish()

    def test_intrinsics_real_ui_retry_retains_draft_and_report_and_does_not_recompute(self):
        fx=work_fixtures.WorkDocumentTests();fx.setUpClass();fx.setUp()
        try:
            _,old=sample_report(fx.root);fx.w.analysis_result('calibrate',old)
            new=deepcopy(old);path=fx.root/'new_intrinsics.json';path.write_bytes(Path(old['result_path']).read_bytes())
            new['result_path']=str(path)
            with patch('scanner_app.services.calibrate_intrinsics',return_value=new),patch('scanner_app.saved_result.bind_intrinsics_result',side_effect=OSError('read failed')):
                fx.w.start_analysis('calibrate',{});self.wait(lambda:fx.w.analysis is None)
            self.assertIs(fx.w.last_calibration,old);fx.w.board_square.setValue(12.345)
            with patch('scanner_app.services.calibrate_intrinsics',side_effect=AssertionError('no recompute')):
                fx.w.saved_intrinsics.retry_button.click();self.wait(lambda:fx.w.analysis is None)
            self.assertEqual(fx.w.last_calibration['result_path'],str(path))
            self.assertEqual(fx.w.board_square.value(),12.345);self.assertTrue(fx.w.saved_intrinsics.isHidden())
            self.assertIn('未重新求解',fx.w.intrinsics_task_status.text())
        finally:fx.tearDown()

    def test_intrinsics_mismatch_and_missing_file_are_retryable_without_accepting_new_values(self):
        _,report=sample_report(self.root);path=Path(report['result_path']);raw=path.read_bytes()
        changed=json.loads(raw);changed['camera_matrix'][0][0]+=1
        path.write_text(json.dumps(changed),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'写出后内容发生变化'):bind_intrinsics_result(report)
        path.unlink()
        with self.assertRaises(OSError):bind_intrinsics_result(report)
        path.write_bytes(raw);self.assertEqual(bind_intrinsics_result(report)['camera_matrix'],report['camera_matrix'])

    def test_late_cancel_after_read_completes_does_not_publish_result(self):
        report,_=self.copy('axis');notice=SavedResultNotice();notice.offer(report,'failed')
        progress=TaskProgress();received=[];notice.recovered.connect(received.append)
        worker=notice.make_worker('axis',progress);worker.start();self.assertTrue(worker.wait(5000))
        self.assertIsNotNone(worker.loaded);worker.cancel_event.set();self.app.processEvents()
        self.assertEqual(received,[]);self.assertIsNotNone(notice.pending);self.assertIn('取消',notice.message.text())
        progress.finish();notice.close()

    def test_slow_recovery_uses_existing_close_wait_and_keeps_ui_responsive(self):
        page=AxisCalibrationPage();page.show();report,_=self.copy('axis');page.show_saved_unverified(report,'failed');page.refresh()
        release=Event();started=Event()
        from scanner_app.calibration_report import bind_saved_report
        def slow(*args):started.set();release.wait(5);return bind_saved_report(*args)
        try:
            with patch('scanner_app.calibration_report.bind_saved_report',side_effect=slow):
                page.saved_notice.retry_button.click();self.wait(started.is_set)
                ticks=[];QTimer.singleShot(0,lambda:ticks.append(1));self.wait(lambda:bool(ticks))
                page.set_closing();self.assertTrue(page.is_running())
                self.assertFalse(page.saved_notice.retry_button.isEnabled())
                release.set();self.wait(lambda:page.worker is None)
                self.assertIsNone(page.result);self.assertIsNotNone(page.saved_notice.pending)
        finally:release.set();page.close();page.deleteLater()

    def test_pending_snapshot_is_independent_and_unrelated_success_does_not_hide_it(self):
        result,_=self.copy('axis');notice=SavedResultNotice();notice.offer(result,'failed')
        expected=notice.pending['axis_camera'][:];result['axis_camera'][0]+=1
        self.assertEqual(notice.pending['axis_camera'],expected)
        notice.clear_matching(self.reports['axis']);self.assertIsNotNone(notice.pending)
        notice.clear_matching(notice.pending);self.assertIsNone(notice.pending)

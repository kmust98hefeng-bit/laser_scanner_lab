"""Qt workflow and GUI device lease checks. Never opens hardware."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication
from scanner_app.calibration_workflow_page import CalibrationWorkflowPage, DeviceLeaseCoordinator, MotionRequestDialog
from scanner_app.calibration_workflow import WorkflowService
from scanner_app.services import CameraWorker, StageWorker


class WorkflowUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.service = WorkflowService(Path(self.temp.name), hardware_allowed=False)
        self.page = CalibrationWorkflowPage(self.service)
        self.wait(lambda: bool(self.page.steps) and self.page.worker is None)

    def tearDown(self):
        self.wait(lambda: self.page.worker is None)
        self.page.poll_timer.stop()
        self.page.close()
        self.service.close()
        self.temp.cleanup()

    def wait(self, predicate, seconds=4):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():return
            time.sleep(.005)
        self.fail('Qt background action did not complete')

    def create(self):
        self.page.create_button.click()
        self.wait(lambda: self.page.plan is not None and self.page.worker is None)

    def select(self, ident):
        row = next(i for i,s in enumerate(self.page.steps) if s['id']==ident)
        self.page.step_table.selectRow(row)
        self.app.processEvents()

    def test_create_plan_and_invalid_inputs_cannot_execute(self):
        self.create()
        self.assertIn('intrinsics', self.page.plan['steps'])
        self.select('intrinsics')
        self.page.fields['station_reports'][0].setPlainText('["missing.json"]')
        self.page.validate_button.click()
        self.wait(lambda: self.page.worker is None)
        self.assertFalse(self.page.start_button.isEnabled())
        self.assertIn('missing.json', self.page.log.toPlainText())

    def test_run_and_cancel_uses_shared_service_job(self):
        self.create(); self.select('profile_quality')
        valid = {'valid':True,'errors':[]}
        running = {'id':'job_test','status':'running','log_tail':'processing','result_path':None}
        with patch.object(self.service,'validate_step',return_value=valid), \
             patch.object(self.service,'start_step',return_value=running) as start, \
             patch.object(self.service,'cancel_job',return_value={**running,'status':'cancelled'}) as cancel:
            self.page.validate_button.click();self.wait(lambda:self.page.worker is None)
            self.assertTrue(self.page.start_button.isEnabled())
            self.page.start_button.click();self.wait(lambda:self.page.worker is None)
            self.assertEqual(start.call_count,1);self.assertFalse(self.page.start_button.isEnabled())
            self.assertIn('processing',self.page.log.toPlainText())
            self.page.cancel_button.click();self.wait(lambda:self.page.worker is None and self.page.job['status']=='cancelled')
            cancel.assert_called_once_with('job_test')

    def test_scene_confirmation_is_never_prechecked_and_unavailable_cannot_start(self):
        self.create();self.select('board_probe')
        self.assertFalse(self.page.fields['operator_confirmed'][0].isChecked())
        self.page.validate_button.click();self.wait(lambda:self.page.worker is None)
        self.assertFalse(self.page.start_button.isEnabled())
        self.assertIn('operator_confirmed',self.page.log.toPlainText())

    def test_real_report_attachment_survives_refresh_and_shows_unreviewed(self):
        self.create();self.select('profile_quality')
        path=Path(self.temp.name)/'evidence.json';path.write_text('{"status":"completed"}',encoding='utf-8')
        with patch('scanner_app.calibration_workflow_page.QFileDialog.getOpenFileName',return_value=(str(path),'JSON')):
            self.page.attach_button.click();self.wait(lambda:self.page.worker is None)
        self.page.refresh_button.click()
        self.wait(lambda:self.page.worker is None and self.page.output_path==str(path))
        self.assertIn('待核验',self.page.job_status.text())
        self.assertTrue(self.page.open_button.isEnabled())
        self.assertEqual(json.loads(path.read_text())['status'],'completed')

    def test_plan_change_invalidates_validation(self):
        self.create();self.select('profile_quality')
        with patch.object(self.service,'validate_step',return_value={'valid':True,'errors':[]}):
            self.page.validate_button.click();self.wait(lambda:self.page.worker is None)
        self.assertTrue(self.page.start_button.isEnabled())
        self.page.plan_choice.setCurrentIndex(0)
        self.assertFalse(self.page.start_button.isEnabled())

    def test_cancel_during_start_is_delivered_after_job_id_returns(self):
        self.create();self.select('profile_quality')
        running={'id':'pending_start','status':'running','kind':'camera','log_tail':'','result_path':None}
        def delayed_start(*args):time.sleep(.04);return running
        with patch.object(self.service,'validate_step',return_value={'valid':True,'errors':[]}), \
             patch.object(self.service,'start_step',side_effect=delayed_start), \
             patch.object(self.service,'cancel_job',return_value={**running,'status':'cancelled'}) as cancel:
            self.page.validate_button.click();self.wait(lambda:self.page.worker is None)
            self.page.start_button.click();self.page.request_cancel()
            self.wait(lambda:self.page.worker is None and self.page.job and self.page.job['status']=='cancelled')
            cancel.assert_called_once_with('pending_start')

    def test_input_edit_invalidates_previous_validation(self):
        self.create();self.select('intrinsics')
        with patch.object(self.service,'validate_step',return_value={'valid':True,'errors':[]}):
            self.page.fields['station_reports'][0].setPlainText('["first.json"]')
            self.page.validate_button.click();self.wait(lambda:self.page.worker is None)
        self.assertTrue(self.page.start_button.isEnabled())
        self.page.fields['station_reports'][0].setPlainText('["different.json"]')
        self.assertFalse(self.page.start_button.isEnabled())

    def test_demo_disables_mutations(self):
        self.page.demo=True;self.page.refresh_controls()
        self.assertFalse(self.page.create_button.isEnabled())
        self.assertFalse(self.page.start_button.isEnabled())
        self.assertFalse(self.page.attach_button.isEnabled())

    def test_motion_form_preserves_missing_confirmation_and_resets_on_change(self):
        dialog=MotionRequestDialog(Path(self.temp.name))
        dialog.save_request();self.assertIsNone(dialog.request_path)
        dialog.lasers.setCurrentIndex(1)
        for field in dialog.site.values():field.setChecked(True)
        dialog.direction.setCurrentIndex(1)
        self.assertFalse(any(field.isChecked() for field in dialog.site.values()))
        dialog.save_request();self.assertIsNone(dialog.request_path)
        dialog.close()

    def test_motion_form_saves_single_use_request_without_execution(self):
        dialog=MotionRequestDialog(Path(self.temp.name));dialog.mode.setCurrentIndex(1);dialog.lasers.setCurrentIndex(2)
        for field in dialog.site.values():field.setChecked(True)
        dialog.statement.setPlainText('Offline UI test of request recording only; no hardware execution.')
        with patch('capture_calibration_workflow.execute_request') as execute:
            dialog.save_request();execute.assert_not_called()
        request=json.loads(dialog.request_path.read_text(encoding='utf-8'))
        self.assertEqual(request['mode'],'laser');self.assertEqual(request['laser_state'],'both_on')
        from capture_calibration_workflow import validate_request
        self.assertEqual(validate_request(request)['request_id'],request['request_id'])


class LeaseTests(unittest.TestCase):
    def test_gui_lease_is_shared_until_last_device_disconnects(self):
        service=Mock();lease=DeviceLeaseCoordinator(service)
        lease.acquire('camera');lease.acquire('stage');lease.acquire('camera')
        service.claim_devices.assert_called_once_with(lease.owner)
        lease.release('camera');service.release_devices.assert_not_called()
        lease.release('stage');lease.release('stage')
        service.release_devices.assert_called_once_with(lease.owner)

    def test_denied_lease_prevents_hardware_connection(self):
        lease=Mock();lease.acquire.side_effect=ValueError('busy hardware')
        camera=CameraWorker(Mock(),lambda:{},False);camera.device_lease=lease
        stage=StageWorker(False);stage.device_lease=lease
        with patch.object(camera,'_connect_camera_claimed') as sdk, patch.object(stage,'_connect_stage_claimed') as serial:
            with self.assertRaisesRegex(ValueError,'busy hardware'):camera.connect_camera('test',1000,0)
            with self.assertRaisesRegex(ValueError,'busy hardware'):stage.connect_stage('COM3')
            sdk.assert_not_called();serial.assert_not_called()

    def test_failed_connection_releases_claim(self):
        service=Mock();lease=DeviceLeaseCoordinator(service)
        camera=CameraWorker(Mock(),lambda:{},False);camera.device_lease=lease
        with patch.object(camera,'_connect_camera_claimed',side_effect=RuntimeError('SDK unavailable')):
            with self.assertRaisesRegex(RuntimeError,'SDK unavailable'):camera.connect_camera('test',1000,0)
        service.claim_devices.assert_called_once();service.release_devices.assert_called_once()


if __name__=='__main__':unittest.main()

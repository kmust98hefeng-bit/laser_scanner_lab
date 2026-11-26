"""SDK-shaped range reads, non-writing refresh and independent editable requests."""
import os
import time
import unittest
from unittest.mock import Mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtCore import QThread
from scanner_app.camera_ranges import valid_bounds, range_error
from scanner_app.services import CameraWorker
import test_camera_workbench_reliability as backend
import test_camera_settings as ui


class DeviceRangeTests(unittest.TestCase):
    def setUp(self):
        self.fx = backend.CameraWorkerTests(); self.fx.setUp()
        self.worker, self.camera = self.fx.worker, self.fx.camera
        self.limits = dict(ExposureTime=(20., 5000.), Gain=(0., 6.))
        original = self.camera.MV_CC_GetFloatValue
        def read(key, value):
            code = original(key, value)
            value.fMin, value.fMax = self.limits[key]
            return code
        self.camera.MV_CC_GetFloatValue = read

    def test_fresh_limits_reject_before_any_write_and_preserve_actual_readback(self):
        self.worker.refresh_camera_parameters()
        self.assertEqual(self.fx.states[-1]['parameter_ranges']['ExposureTime']['maximum'], 5000.)
        self.limits['ExposureTime'] = (20., 2500.)
        with self.assertRaisesRegex(ValueError, '未写入参数'):
            self.worker.set_camera_parameters(3000., 2.)
        self.assertEqual(self.camera.writes, [])
        self.assertEqual((self.worker.exposure, self.worker.gain), (2200., 1.))
        self.assertEqual(self.worker.parameter_ranges['ExposureTime']['maximum'], 2500.)
        self.assertTrue(self.worker.connected)
        self.worker.set_camera_parameters(2400., 2.)
        self.assertEqual(self.camera.writes, [('ExposureTime', 2400.), ('Gain', 2.)])

    def test_read_only_refresh_updates_metadata_and_failure_releases_stale_ranges(self):
        self.worker.execute('read_parameters', {})
        self.assertEqual(self.camera.writes, [])
        self.assertEqual(self.camera.settings, self.camera.current)
        self.assertIsNotNone(self.fx.states[-1]['parameters_read_utc'])
        self.camera.MV_CC_GetFloatValue = Mock(return_value=1)
        with self.assertRaisesRegex(RuntimeError, '无法读回当前'):
            self.worker.refresh_camera_parameters()
        self.assertFalse(self.worker.connected)
        self.assertEqual(self.worker.parameter_ranges, {})
        self.assertIsNone(self.worker.parameters_read_utc)
        self.camera.close.assert_called_once()

    def test_unknown_bounds_do_not_become_invented_device_limits_and_scan_owner_blocks_read(self):
        for low, high, current in ((None, 5, 1), (0, float('nan'), 1), (5, 1, 2), (0, 1, 2)):
            self.assertIsNone(valid_bounds(low, high, current))
        self.assertEqual(valid_bounds(0., 0., 0.), dict(minimum=0., maximum=0.))
        self.assertEqual(range_error({}, 10, 3), '')
        self.worker.scan_owner = 'occupied'
        with self.assertRaisesRegex(RuntimeError, '扫描任务使用'):
            self.worker.execute('read_parameters', {})
        self.assertEqual(self.camera.writes, [])


class CameraRangeUITests(unittest.TestCase):
    def setUp(self):
        self.fx = ui.CameraSettingsTests(); self.fx.setUpClass(); self.fx.setUp()
        self.w, self.control, self.app = self.fx.window, self.fx.control, self.fx.app
        self.state = dict(connected=True, live=False, error=None, serial='DEMO-MONO-001',
            exposure_us=2000., gain_db=1., frame_available=True, parameters_read_utc='2026-11-13T08:00:00+00:00',
            parameter_ranges=dict(ExposureTime=dict(minimum=20., maximum=5000.), Gain=dict(minimum=0., maximum=6.)))
        self.w.on_camera_state(self.state)

    def tearDown(self):
        self.fx.tearDown(); self.fx.doCleanups()

    def test_invalid_input_stays_editable_blocks_submission_and_can_adopt_readback(self):
        self.w.exposure.setValue(9000.)
        self.assertEqual(self.control.values()[0], 9000.)
        self.assertFalse(self.w.camera_parameters_button.isEnabled())
        self.assertIn('超出当前设备范围', self.w.camera_settings_label.text())
        self.assertFalse(self.control.request('parameters')); self.w.camera.submit.assert_not_called()
        self.w.camera_use_readback_button.click()
        self.assertEqual(self.control.values(), (2000., 1.)); self.assertFalse(self.control.dirty)
        self.assertTrue(self.w.camera_parameters_button.isEnabled())
        self.w.camera.submit.assert_not_called()
        self.w.on_camera_state(dict(self.state, connected=False))
        self.assertFalse(self.w.camera_read_parameters_button.isEnabled())
        self.assertIn('连接后读取', self.w.camera_ranges_label.text())

    def test_read_success_preserves_unchanged_old_input_across_later_states(self):
        self.assertTrue(self.control.request('read_parameters'))
        token = self.control.pending['request_id']
        new = dict(self.state, exposure_us=2400.)
        self.w.on_camera_state(new)
        self.control.completed(dict(request_id=token, success=True, connected=True, exposure_us=2400., gain_db=1.))
        self.assertEqual(self.control.values(), (2000., 1.)); self.assertTrue(self.control.dirty)
        self.w.on_camera_state(new)
        self.assertEqual(self.control.values(), (2000., 1.))
        self.assertIn('输入保持不变', self.w.camera_settings_label.text())
        self.w.camera_use_readback_button.click(); self.assertEqual(self.control.values(), (2400., 1.))

    def test_actual_worker_read_ack_keeps_new_edit_and_never_writes(self):
        device = backend.CameraWorkerTests(); device.setUp()
        worker = self.w.camera; worker.demo = False
        worker.connected = True; worker.serial = 'DEMO-MONO-001'; worker.live = False
        worker.camera, worker.sdk = device.camera, device.worker.sdk
        worker.submit = CameraWorker.submit.__get__(worker, CameraWorker)
        self.w.exposure.setValue(3500.)
        self.control.request('read_parameters')
        self.w.exposure.setValue(4500.)
        QThread.start(worker)
        try:
            deadline = time.monotonic() + 3
            while self.control.pending is not None and time.monotonic() < deadline:
                self.app.processEvents(); time.sleep(.01)
            self.assertIsNone(self.control.pending)
            self.assertEqual(self.control.values()[0], 4500.)
            self.assertEqual(self.w.camera_state['exposure_us'], 2200.)
            self.assertEqual(device.camera.writes, [])
            self.assertIn('未提供有效范围', self.w.camera_ranges_label.text())
        finally:
            worker.shutdown(); self.assertTrue(worker.wait(3000)); self.app.processEvents()

    def test_read_failure_keeps_draft_and_scan_disables_read_and_adopt(self):
        self.w.gain.setValue(2.)
        self.control.request('read_parameters'); token = self.control.pending['request_id']
        self.control.completed(dict(request_id='old', success=False, connected=False))
        self.assertIsNotNone(self.control.pending)
        self.control.completed(dict(request_id=token, success=False, connected=False, error='read failed'))
        self.assertEqual(self.control.values(), (2000., 2.))
        self.assertIn('读取未完成', self.w.camera_settings_label.text())
        self.w.scan_page.worker = Mock(); self.w.refresh_controls()
        self.assertFalse(self.w.camera_read_parameters_button.isEnabled())
        self.assertFalse(self.w.camera_use_readback_button.isEnabled())
        self.assertFalse(self.control.request('read_parameters'))
        self.w.scan_page.worker = None

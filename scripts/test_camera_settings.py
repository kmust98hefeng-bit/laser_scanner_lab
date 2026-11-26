"""Offline camera drafts, device-bound presets and asynchronous parameter acknowledgments."""
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication, QDialog, QPlainTextEdit
from PyQt5.QtCore import QThread
from scanner_app.camera_settings import load_preset, make_preset, save_preset
from scanner_app.services import CameraWorker
from scanner_app.window import Workbench
import test_camera_workbench_reliability as camera_fixtures


class PresetTests(unittest.TestCase):
    def test_roundtrip_rejects_bad_units_values_identity_and_failed_replacement_preserves_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'camera.json'
            value = make_preset('hardware', 'SERIAL1', 1234.125, 1.375)
            save_preset(path, value)
            self.assertEqual(load_preset(path), value)
            original = path.read_bytes()
            for change in (dict(schema_version=True), dict(source='external'), dict(serial=''),
                           dict(intent='verified'), dict(exposure_us=float('nan')), dict(gain_db=True),
                           dict(gain_db=49), dict(exposure_us=0)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    save_preset(path, {**value, **change})
                self.assertEqual(path.read_bytes(), original)
            with patch('scanner_app.camera_settings.os.replace', side_effect=OSError('disk full')):
                with self.assertRaises(OSError): save_preset(path, value)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(directory).glob('.camera_preset_*')), [])
            path.write_bytes(b' ' * 65537)
            with self.assertRaises(ValueError): load_preset(path)


class CameraSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = tempfile.TemporaryDirectory(); self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.patches = [patch('scanner_app.window.CameraWorker.start'),
                        patch('scanner_app.window.StageWorker.start'), patch.object(Workbench, 'start_demo')]
        self.start_worker = CameraWorker.start
        for item in self.patches: item.start(); self.addCleanup(item.stop)
        self.window = Workbench(True)
        self.control = self.window.camera_settings
        self.window.camera.submit = Mock()

    def tearDown(self):
        deadline = time.monotonic() + 5
        while self.window.session_catalog.worker is not None and time.monotonic() < deadline:
            self.app.processEvents(); time.sleep(.01)
        self.window.close(); self.app.processEvents()

    def connected(self):
        self.window.on_camera_state(dict(connected=True, live=True, error=None, serial='DEMO-MONO-001',
            exposure_us=2000.125, gain_db=1.375, frame_available=True))

    def test_draft_survives_preview_and_disconnect_and_readback_has_fractional_precision(self):
        self.connected()
        self.assertEqual(self.control.values(), (2000.125, 1.375))
        self.window.exposure.setValue(4000.5)
        self.window.on_camera_state(dict(connected=True, live=False, exposure_us=2000.125, gain_db=1.375))
        self.assertEqual(self.control.values(), (4000.5, 1.375))
        self.assertIn('2000.125', self.window.camera_settings_label.text())
        self.window.on_camera_state(dict(connected=False, live=False, exposure_us=2000.125, gain_db=1.375))
        self.assertEqual(self.control.values(), (4000.5, 1.375))
        self.assertIn('未连接', self.window.camera_settings_label.text())

    def test_pending_response_never_overwrites_new_edit_and_failure_retains_requested_values(self):
        self.connected(); self.window.exposure.setValue(3000)
        self.window.apply_camera_parameters()
        token = self.control.pending['request_id']
        self.assertFalse(self.window.camera_parameters_button.isEnabled())
        self.window.exposure.setValue(4500)
        self.window.on_camera_state(dict(connected=True, exposure_us=3000, gain_db=1.375))
        self.control.completed(dict(request_id=token, success=True, connected=True, exposure_us=3000, gain_db=1.375))
        self.assertEqual(self.control.values()[0], 4500)
        self.assertTrue(self.control.dirty)
        self.assertIn('当前新输入仍未应用', self.window.camera_settings_label.text())
        self.window.apply_camera_parameters(); token = self.control.pending['request_id']
        self.control.completed(dict(request_id=token, success=False, connected=True, error='已恢复原值'))
        self.assertEqual(self.control.values()[0], 4500)
        self.assertIn('应用未完成', self.window.camera_settings_label.text())

    def test_success_adopts_readback_only_for_matching_request(self):
        self.connected(); self.window.exposure.setValue(3000.1)
        self.window.apply_camera_parameters(); token = self.control.pending['request_id']
        self.control.completed(dict(request_id='old', success=False, connected=False))
        self.assertIsNotNone(self.control.pending)
        self.control.completed(dict(request_id=token, success=True, connected=True, exposure_us=3000.125, gain_db=1.375))
        self.assertFalse(self.control.dirty)
        self.assertEqual(self.control.values(), (3000.125, 1.375))

    def test_live_qthread_ack_keeps_new_draft_while_old_request_finishes(self):
        worker = self.window.camera
        worker.submit = CameraWorker.submit.__get__(worker, CameraWorker)
        worker.connected = True; worker.serial = 'DEMO-MONO-001'; worker.live = False
        entered, release = Event(), Event()
        original = worker.execute
        def held(action, values):
            if action == 'parameters':
                entered.set()
                if not release.wait(3): raise RuntimeError('test release timed out')
            return original(action, values)
        worker.execute = held
        self.connected()
        self.window.exposure.setValue(3500.5)
        QThread.start(worker)
        try:
            self.window.apply_camera_parameters()
            self.assertTrue(entered.wait(2))
            self.window.exposure.setValue(4800.125)
            release.set()
            deadline = time.monotonic() + 3
            while self.control.pending is not None and time.monotonic() < deadline:
                self.app.processEvents(); time.sleep(.01)
            self.assertIsNone(self.control.pending)
            self.assertEqual(self.window.camera_state['exposure_us'], 3500.5)
            self.assertEqual(self.control.values()[0], 4800.125)
            self.assertTrue(self.control.dirty)
        finally:
            release.set(); worker.shutdown(); worker.wait(4000)
            self.app.processEvents()

    def test_loading_offline_selects_identity_without_device_io_and_mismatches_are_blocked(self):
        path = self.root / 'preset.json'
        save_preset(path, make_preset('demo', 'DEMO-MONO-001', 5000.125, 2.375))
        self.window.camera.submit.reset_mock()
        self.assertTrue(self.control.load(path))
        self.window.camera.submit.assert_not_called()
        self.assertEqual(self.window.camera_combo.currentData(), 'DEMO-MONO-001')
        self.assertEqual(self.control.values(), (5000.125, 2.375))
        self.window.camera_combo.addItem('Other camera', 'OTHER')
        self.window.camera_combo.setCurrentIndex(self.window.camera_combo.count()-1)
        self.assertFalse(self.window.camera_connect_button.isEnabled())
        self.assertFalse(self.control.request('connect', serial='OTHER'))
        self.control.defaults()
        self.assertTrue(self.window.camera_connect_button.isEnabled())
        self.assertEqual(self.control.values(), (2000., 0.))
        self.window.camera.submit.assert_not_called()

    def test_search_empty_failure_and_retry_gate_connection(self):
        window = self.window
        self.assertFalse(window.camera_connect_button.isEnabled())
        window.camera_search_button.click()
        self.assertTrue(window.camera_search_pending)
        self.assertFalse(window.camera_search_button.isEnabled())
        self.assertFalse(window.camera_connect_button.isEnabled())
        window.camera.discovery_completed.emit(dict(devices=[], error=None))
        self.assertIn('网口指示灯', window.camera_discovery_label.text())
        self.assertFalse(window.camera_connect_button.isEnabled())
        window.camera_search_button.click()
        window.camera.discovery_completed.emit(dict(devices=None, error='SDK 初始化失败'))
        self.assertIn('SDK 初始化失败', window.camera_discovery_label.text())
        self.assertTrue(window.camera_search_button.isEnabled())
        window.camera_search_button.click()
        window.camera.discovery_completed.emit(dict(devices=[dict(model='Mono8', serial='CAM1')], error=None))
        self.assertTrue(window.camera_connect_button.isEnabled())
        self.assertEqual(window.camera_combo.currentData(), 'CAM1')

    def test_search_details_and_diagnostic_export_preserve_network_context(self):
        window = self.window
        interfaces = [dict(name='以太网', operational=False, ipv4=[]),
                      dict(name='VMware VMnet8', operational=True,
                           ipv4=[dict(address='192.168.226.1', prefix_length=24)])]
        result = dict(devices=[], error=None, source='hardware', completed_utc='2026-11-13T07:00:00+00:00',
                      sdk_path='D:/MVS/MvImport', ethernet_interfaces=interfaces)
        window.camera.discovery_completed.emit(result)
        self.assertEqual(window.diagnostics()['last_camera_discovery'], result)

        def inspect_dialog(dialog):
            content = dialog.findChild(QPlainTextEdit).toPlainText()
            self.assertIn('已发现 0 台相机', content)
            self.assertIn('以太网 · 未运行 · 无 IPv4 地址', content)
            self.assertIn('VMware VMnet8 · 运行中 · 192.168.226.1/24', content)
            self.assertIn('可能包含虚拟网卡', content)
            self.assertIn('D:/MVS/MvImport', content)
            return QDialog.Rejected

        with patch.object(QDialog, 'exec_', inspect_dialog):
            window.camera_discovery_button.click()
        window.camera_search_button.click()
        self.assertFalse(window.camera_discovery_button.isEnabled())

    def test_hardware_search_still_completes_if_host_network_snapshot_fails(self):
        worker = CameraWorker(Mock(), lambda: {})
        outcomes = []
        worker.discovery_completed.connect(outcomes.append)
        with patch.object(worker, 'enumerate', return_value=[]), patch(
                'scanner_app.camera_discovery.ethernet_interfaces', side_effect=OSError('interface status unavailable')):
            worker.submit('enumerate', sdk_path='D:/MVS/MvImport')
            self.start_worker(worker)
            try:
                deadline = time.monotonic() + 3
                while not outcomes and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(.01)
                self.assertEqual(len(outcomes), 1)
                self.assertEqual(outcomes[0]['devices'], [])
                self.assertIsNone(outcomes[0]['error'])
                self.assertEqual(outcomes[0]['network_error'], 'interface status unavailable')
            finally:
                worker.shutdown()
                self.assertTrue(worker.wait(3000))

    def test_save_captures_draft_and_load_failures_keep_existing_values(self):
        self.connected(); self.window.gain.setValue(3.125)
        path = self.root / 'preset.json'
        self.assertTrue(self.control.save(path))
        self.assertEqual(load_preset(path)['gain_db'], 3.125)
        for value in (make_preset('hardware', 'DEMO-MONO-001', 5000, 4),
                      make_preset('demo', 'OTHER', 5000, 4)):
            save_preset(path, value)
            self.assertFalse(self.control.load(path))
            self.assertEqual(self.control.values(), (2000.125, 3.125))
        self.window.scan_page.worker = Mock()
        self.window.refresh_controls()
        self.assertFalse(self.window.camera_preset_load_button.isEnabled())
        self.assertFalse(self.control.request('parameters'))
        self.window.scan_page.worker = None


class WorkerAcknowledgmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def test_real_worker_reports_success_and_rollback_failure_with_matching_request_ids(self):
        # Uses the SDK-shaped camera double; no enumeration or device handle is opened.
        fixture = camera_fixtures.CameraWorkerTests(); fixture.setUp()
        worker = fixture.worker
        worker.serial = 'TEST'
        fixture.camera.rejected.add(('Gain', 8.))
        replies = []
        worker.settings_completed.connect(replies.append)
        worker.submit('parameters', exposure=3000, gain=2, _settings_request='first')
        worker.submit('parameters', exposure=3500, gain=8, _settings_request='second')
        # Stop in the worker thread after the second operation, before any preview.
        original = worker.execute
        def execute(action, values):
            try: return original(action, values)
            finally:
                if values.get('gain') == 8: worker.shutdown()
        worker.execute = execute
        worker.run()
        self.assertEqual([item['request_id'] for item in replies], ['first', 'second'])
        self.assertTrue(replies[0]['success']); self.assertFalse(replies[1]['success'])
        self.assertEqual((replies[1]['exposure_us'], replies[1]['gain_db']), (3000., 2.))
        self.assertIn('已恢复', replies[1]['error'])

    def test_shutdown_resolves_queued_settings_instead_of_leaving_pending_ui(self):
        worker = CameraWorker(Mock(), lambda: {}, True)
        replies = []; worker.settings_completed.connect(replies.append)
        worker.submit('parameters', exposure=3000, gain=1, _settings_request='queued')
        worker.shutdown(); worker.run()
        self.assertEqual(replies[0]['request_id'], 'queued')
        self.assertFalse(replies[0]['success'])


if __name__ == '__main__': unittest.main()

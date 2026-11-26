"""Offline image, cancellation and desktop integration checks; no hardware I/O."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch, Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFontDatabase

from scanner_app.core import SessionStore, image_statistics, detect_board, calibrate_intrinsics
from scanner_app.services import CameraWorker, StageWorker
import p100s_jog as jog
from test_p100s_jog import Drive, Log, Clock


class CoreTests(unittest.TestCase):
    def test_motion_guard_blocks_worker_before_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'configs').mkdir()
            (root/'configs'/'turntable_motion_guard.json').write_text('{"locked":true,"reason":"acceptance incomplete"}',encoding='utf-8')
            worker=StageWorker(False);worker.connected=True;worker.drive=Mock()
            with patch('scanner_app.services.ROOT',root):
                for action in ('execute','qualify'):
                    with self.assertRaisesRegex(RuntimeError,'acceptance incomplete'):worker.operation(action)
            worker.drive.write.assert_not_called()

    def test_short_pr_gui_path_does_not_dispatch_retired_profile(self):
        worker = StageWorker(False)
        worker.connected = True
        with patch('scanner_app.servo_pr.reverse_pr_step') as step:
            with self.assertRaisesRegex(RuntimeError, '旧限值'):
                worker.operation('short_pr')
        step.assert_not_called()

    def test_short_pr_backend_retains_protection_and_restores_after_lag(self):
        from scanner_app import servo_pr
        pr = servo_pr.pr
        log, drive, setup = Log(), Mock(), Mock()
        log.error = None
        drive.read.side_effect = lambda address, count=1: {23: [6], 34: [14, 65522],
                                                           19: [1000] if drive.write.call_count else [100],
                                                           100: [0], 101: [0, 100]}[address]
        stopped = {'pa': {9: 40, 6: 300, 5: 300, 8: 100, 40: 100}, 'pr': [1, 1, 0, 0, 4], 'monitor': {'mode': 0}}
        callback = Mock()

        def restart(drive, log, report, target_mode=0):
            report['status'] = 'position_mode_verified_after_soft_restart' if not target_mode else 'speed_mode_verified_after_soft_restart'

        def lag(drive, log, report, direction, **options):
            options['on_sample']({'raw': [0] * 21}, 'pr_moving')
            report.update(lag_stop={'elapsed_s': 1.34}, after={'monitor': {'outputs': 18}})
            raise RuntimeError('sustained lag')

        with patch.object(servo_pr, 'short_pr_records', return_value={'site': 'test'}), \
                patch.object(pr, 'StageDrive', return_value=setup), patch.object(pr, 'FinitePrDrive', return_value=drive), \
                patch.object(pr, 'apply_profile') as profile, patch.object(pr, 'soft_restart', side_effect=restart), \
                patch.object(pr, 'inspect', return_value=stopped), patch.object(pr, 'require_configuration'), \
                patch.object(pr, 'check_finite_step', side_effect=lag) as finite:
            result = servo_pr.reverse_pr_step(Mock(), log, threading.Event(), callback)
        self.assertEqual(result['status'], 'pr_lag_stop')
        args, kwargs = finite.call_args
        self.assertEqual(args[3], -1)
        self.assertEqual(kwargs['small_step_pulses'], 192)
        self.assertEqual(kwargs['torque_limits'], {34: 14, 35: 65522})
        self.assertTrue(kwargs['compare_position_filter'])
        callback.assert_called_once()
        profile.assert_called_with(setup, log, result['restore'], restoring=True)
        self.assertEqual([call.args for call in drive.write.call_args_list],
                         [(9, 40), (6, 300), (19, 1000), (19, 100), (6, 150), (9, 80)])

    def test_short_pr_restores_reverse_torque_and_pr_speed_after_write_ack_loss(self):
        from scanner_app import servo_pr
        pr = servo_pr.pr
        log, drive, setup = Log(), Mock(), Mock()
        log.error = None
        registers = {5: 300, 6: 150, 8: 100, 9: 80, 19: 100, 23: 6, 40: 100, 100: 0, 101: 0, 102: 100,
                     pr.PR_SPEED: 4, **pr.SHORT_TORQUE_LIMITS}
        drive.read.side_effect = lambda address, count=1: [registers[address + i] for i in range(count)]
        drive.monitor.return_value = {'encoder_words': [1234, 0]}

        def write(address, value):
            registers[address] = value
            if (address, value) == (35, pr.REVERSE_TORQUE_COMPARISON[35]):
                raise RuntimeError('Injected limit ACK loss')

        def restart(drive, log, report, target_mode=0):
            mode = 'position' if target_mode == 0 else 'speed'
            report['status'] = f'{mode}_mode_verified_after_soft_restart'

        drive.write.side_effect = write
        def inspect(drive):
            return {'pa': registers, 'pr': [1, 1, 0, 0, registers[pr.PR_SPEED]], 'monitor': {'mode': 0}}

        with patch.object(servo_pr, 'short_pr_records', return_value={'site': 'test'}), \
                patch.object(pr, 'StageDrive', return_value=setup), patch.object(pr, 'FinitePrDrive', return_value=drive), \
                patch.object(pr, 'apply_profile'), patch.object(pr, 'soft_restart', side_effect=restart), \
                patch.object(pr, 'inspect', side_effect=inspect), patch.object(pr, 'require_configuration'), \
                patch.object(pr, 'check_finite_step') as finite:
            result = servo_pr.reverse_pr_step(Mock(), log, threading.Event(), Mock(), expected_origin=1234,
                                              speed_integral_ms=150, reverse_torque_comparison=True, pr_speed=3)
        finite.assert_not_called()
        self.assertEqual(result['error'], 'Injected limit ACK loss')
        self.assertTrue(result['reverse_torque_restored'])
        self.assertEqual(registers[35], pr.SHORT_TORQUE_LIMITS[35])
        self.assertEqual(registers[pr.PR_SPEED], 4)

    def test_short_pr_restores_position_feedforward_after_write_ack_loss(self):
        from scanner_app import servo_pr
        pr = servo_pr.pr
        log, drive, setup = Log(), Mock(), Mock()
        log.error = None
        registers = {5: 300, 6: 150, 8: 100, 9: 80, 19: 100, 23: 6, 40: 100, 100: 0, 101: 0, 102: 100,
                     **pr.SHORT_TORQUE_LIMITS}
        drive.read.side_effect = lambda address, count=1: [registers[address + i] for i in range(count)]
        drive.monitor.return_value = {'encoder_words': [1234, 0]}

        def write(address, value):
            registers[address] = value
            if (address, value) == (pr.POSITION_FEEDFORWARD, pr.TEST_FEEDFORWARD_GAIN):
                raise RuntimeError('Injected feedforward ACK loss')

        def restart(drive, log, report, target_mode=0):
            mode = 'position' if target_mode == 0 else 'speed'
            report['status'] = f'{mode}_mode_verified_after_soft_restart'

        drive.write.side_effect = write
        stopped = {'pa': registers, 'pr': [1, 1, 0, 0, 4], 'monitor': {'mode': 0}}
        with patch.object(servo_pr, 'short_pr_records', return_value={'site': 'test'}), \
                patch.object(pr, 'StageDrive', return_value=setup), patch.object(pr, 'FinitePrDrive', return_value=drive), \
                patch.object(pr, 'apply_profile'), patch.object(pr, 'soft_restart', side_effect=restart), \
                patch.object(pr, 'inspect', return_value=stopped), patch.object(pr, 'require_configuration'), \
                patch.object(pr, 'check_finite_step') as finite:
            result = servo_pr.reverse_pr_step(Mock(), log, threading.Event(), Mock(), expected_origin=1234,
                                              speed_integral_ms=150, feedforward_gain=pr.TEST_FEEDFORWARD_GAIN)
        finite.assert_not_called()
        self.assertEqual(result['error'], 'Injected feedforward ACK loss')
        self.assertTrue(result['feedforward_restored'])
        self.assertEqual(registers[pr.POSITION_FEEDFORWARD], 0)

    def test_gui_worker_uses_internal_speed_reverse_and_zero_reference_stop(self):
        import p100s_internal_speed as internal
        from test_p100s_internal_speed import FactoryDrive
        with tempfile.TemporaryDirectory() as directory:
            guard = Path(directory) / 'configs' / 'turntable_motion_guard.json'
            guard.parent.mkdir()
            guard.write_text('{"locked": false}', encoding='utf-8')
            d=FactoryDrive();worker=StageWorker(False);results=[];completed_states=[]
            worker.completed.connect(lambda result:(results.append(result),completed_states.append(worker.snapshot())))
            with patch('scanner_app.services.ROOT',Path(directory)), \
                 patch('serial.Serial',return_value=Mock()), \
                 patch('p100s_internal_speed.InternalDrive',return_value=d), \
                 patch.object(internal,'time',Clock()):
                worker.connect_stage('TEST')
                try:
                    worker.operation('qualify')
                    worker.operation('stop')
                    worker.operation('execute',rpm=-100,seconds=.5)
                finally:
                    worker.disconnect_stage()
            self.assertEqual([r['status'] for r in results],[
                'zero_reference_enable_and_stop_verified','stopped_in_motor_feedback','motor_motion_and_stop_verified'])
            self.assertIn((24,-100),d.writes)
            self.assertNotIn((0x111,32),d.writes)
            self.assertFalse(any(address in (23, 34, 35) for address, _ in d.writes))
            self.assertTrue(all(state['software_enable']==0 for state in completed_states))
            self.assertTrue(all(Path(r['report_path']).exists() for r in results))

    def test_failed_stage_handshake_releases_port_without_control_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            port = Mock()
            drive = Mock()
            drive.read.side_effect = RuntimeError("No complete CRC-valid reply")
            worker = StageWorker(False)
            with patch("scanner_app.services.ROOT", Path(directory)), \
                 patch("serial.Serial", return_value=port), \
                 patch("p100s_internal_speed.InternalDrive", return_value=drive), \
                 patch("p100s_internal_speed.stop") as stop:
                with self.assertRaisesRegex(RuntimeError, "CRC-valid"):
                    worker.connect_stage("TEST")
                port.close.assert_called_once()
                drive.write.assert_not_called()
                stop.assert_not_called()
                self.assertFalse(worker.connected)
                self.assertIsNone(worker.port)
                self.assertIsNone(worker.journal)

    def test_confirmed_verified_button_uses_bounded_route_under_legacy_lock(self):
        import p100s_internal_speed as internal
        from test_p100s_internal_speed import FactoryDrive
        worker = StageWorker(False)
        drive = FactoryDrive()
        drive.reg.update({22: 3, 24: 100, 42: 0})
        profile = {'serial': {'port': 'COM3'}, 'panel_registers': dict(drive.reg)}
        results = []
        worker.completed.connect(results.append)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'configs').mkdir()
            (root / 'configs' / 'turntable_motion_guard.json').write_text(
                '{"locked":true,"reason":"legacy locked"}', encoding='utf-8')
            with (
                patch('scanner_app.services.ROOT', root),
                patch('serial.Serial', return_value=Mock()),
                patch('p100s_internal_speed.InternalDrive', return_value=drive),
                patch('p100s_factory_timed_trial.load_verified_trial', return_value=profile),
                patch('p100s_factory_timed_trial.run_verified_trial',
                      return_value={'status': 'motor_motion_and_stop_verified'}) as timed,
                patch.object(internal, 'time', Clock()),
            ):
                worker.connect_stage('COM3')
                try:
                    self.assertTrue(worker.snapshot()['verified_trial_ready'])
                    drive.reg.update({4: 0, 22: 0, 24: 0})
                    worker.poll()
                    self.assertFalse(worker.snapshot()['verified_trial_ready'])
                    self.assertIn('PA4=0（应为 1）', worker.snapshot()['verified_trial_reason'])
                    self.assertIn('PA22=0（应为 3）', worker.snapshot()['verified_trial_reason'])
                    drive.reg.update({4: 1, 22: 3, 24: 100})
                    worker.poll()
                    with self.assertRaisesRegex(RuntimeError, '确认'):
                        worker.operation('verified_jog', direction=-1, seconds=5)
                    with self.assertRaisesRegex(RuntimeError, 'legacy locked'):
                        worker.operation('execute')
                    with self.assertRaises(ValueError):
                        worker.operation('verified_jog', direction=-1, seconds=5.1, site_confirmed=True)
                    self.assertEqual(drive.writes, [])
                    worker.operation('verified_jog', direction=-1, seconds=5, site_confirmed=True)
                    self.assertEqual(timed.call_args.kwargs['direction'], -1)
                    self.assertEqual(timed.call_args.kwargs['seconds'], 5)
                    self.assertFalse(timed.call_args.kwargs['check_only'])
                    self.assertTrue(Path(results[-1]['report_path']).is_file())
                    worker.operation('stop')
                    self.assertEqual(drive.reg[24], 100)
                    self.assertTrue(worker.snapshot()['verified_trial_ready'])
                finally:
                    worker.disconnect_stage()
                self.assertNotIn((24, 0), drive.writes)

    def test_uncertain_mode_change_requires_readback_before_controls_resume(self):
        import p100s_control_mode as control
        from p100s_factory_timed_trial import load_verified_trial
        from test_p100s_control_mode import Drive as ModeDrive

        worker = StageWorker(False)
        profile = load_verified_trial(Path(__file__).resolve().parents[1] / 'configs' / 'turntable_motion_guard.json')
        worker.connected = True
        worker.port_name = 'COM3'
        worker.drive = ModeDrive(profile['panel_registers'])
        worker.journal = Log()
        with tempfile.TemporaryDirectory() as directory, patch.object(control, 'time', Clock()):
            worker.session_directory = Path(directory)
            worker.poll()
            self.assertTrue(worker.snapshot()['mode_switch_ready'])
            with self.assertRaisesRegex(RuntimeError, '确认'):
                worker.operation('switch_control_mode', target_mode=0)
            worker.drive.faulty_readback_at = 22  # Last write took effect, but its reply failed.
            worker.operation('switch_control_mode', target_mode=0, site_confirmed=True)
            state = worker.snapshot()
            self.assertEqual(state['active_control_mode'], 0)
            self.assertEqual(state['control_recovery_required'], 'control_mode_configuration_unverified')
            writes = list(worker.drive.writes)
            with self.assertRaisesRegex(RuntimeError, '复核'):
                worker.operation('switch_control_mode', target_mode=1, site_confirmed=True)
            worker.operation('inspect')
            self.assertIsNone(worker.snapshot()['control_recovery_required'])
            self.assertEqual(worker.drive.writes, writes)
            worker.drive.faulty_readback_at = None
            worker.operation('switch_control_mode', target_mode=1, site_confirmed=True)
            self.assertTrue(worker.snapshot()['verified_trial_ready'])
            self.assertFalse(any(address == 53 for address, _ in worker.drive.writes))

    def test_read_only_servo_monitor_decodes_signed_feedback_and_never_stops_on_disconnect(self):
        worker = StageWorker(False)
        samples, parameters = [], []
        worker.telemetry.connect(samples.append)
        worker.parameter_snapshot.connect(parameters.append)
        port, drive = Mock(), Mock()
        drive.read.side_effect = lambda address, count=1: [1, 96, 0] if address == 71 else [0] * count
        drive.monitor.return_value = {'speed_rpm': -2, 'alarm': 0, 'mode': 0,
                                      'raw': [65534, 65535, 65535, 2, 1, 65533, 65535, 65522]}
        with tempfile.TemporaryDirectory() as directory, patch('scanner_app.services.ROOT', Path(directory)), \
                patch('serial.Serial', return_value=port), \
                patch('p100s_fault_snapshot.ReadOnlyDrive', return_value=drive), \
                patch('p100s_internal_speed.stop') as stop:
            worker.connect_stage('TEST', read_only=True)
            worker.read_parameters()
            worker.operation('inspect')
            with self.assertRaisesRegex(RuntimeError, '只读'):
                worker.operation('verified_jog', direction=-1, site_confirmed=True)
            worker.disconnect_stage()
        self.assertEqual({k: samples[0][k] for k in ('position', 'command', 'following_error', 'speed', 'torque')},
                         {'position': -1, 'command': 65538, 'following_error': -3, 'speed': -2, 'torque': -14})
        self.assertIn(100, parameters[0]['values'])
        stop.assert_not_called()
        drive.write.assert_not_called()
        port.close.assert_called_once()

    def test_roi_and_saturation(self):
        gray = np.array([[0, 255], [50, 100]], np.uint8)
        result = image_statistics(gray, (0, 0, 2, 1))
        self.assertEqual(result["saturated_pct"], 50)
        self.assertEqual(result["mean"], 127.5)
        with self.assertRaises(ValueError):
            image_statistics(gray, (1, 1, 2, 2))

    def test_raw_roundtrip_and_source_separation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SessionStore(directory)
            gray = np.arange(120, dtype=np.uint8).reshape(10, 12)
            first = store.save(gray, {"source": "demo"}, {"speed_rpm": 0}, (1, 1, 3, 3))
            path = Path(first["image_path"])
            self.assertTrue(np.array_equal(cv2.imread(str(path), 0), gray))
            self.assertEqual(first["image_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertIsNone(first["stage_measured_output_deg"])
            second = store.save(gray, {"source": "hardware"}, {})
            self.assertNotEqual(first["session_id"], second["session_id"])
            self.assertEqual(len(store.sessions()), 2)

    def test_real_corner_detector_on_demo_board(self):
        worker = CameraWorker(SessionStore(), lambda: {}, True)
        result = detect_board(worker.demo_frame(), 9, 6)
        self.assertTrue(result["found"])
        self.assertEqual(len(result["corners"]), 54)

    def test_calibration_rejects_duplicate_and_mixed_sources(self):
        with self.assertRaises(ValueError):
            calibrate_intrinsics([{"image_sha256": "same"}] * 8, 9, 6, 10)
        records = [{"image_sha256": str(i), "source": "demo" if i else "hardware"} for i in range(8)]
        with self.assertRaises(ValueError):
            calibrate_intrinsics(records, 9, 6, 10)

    def test_intrinsic_solver_with_known_projected_geometry(self):
        # Exercise the solver independently of corner extraction. Known poses and
        # intrinsics provide a numerical reference; this is not hardware validation.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            obj = np.zeros((54, 3), np.float32)
            obj[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 10
            matrix = np.array([[900., 0, 640], [0, 910, 480], [0, 0, 1]])
            records, boards = [], []
            for i in range(10):
                gray = np.full((960, 1280), i, np.uint8)
                path = root / f"view_{i}.png"
                cv2.imwrite(str(path), gray)
                points, _ = cv2.projectPoints(obj, np.array([.04*i-.2, .09*(i%4)-.1, .02*i]),
                    np.array([-45.+i*3, -20.+i, 280.+i*12]), matrix, np.zeros(5))
                boards.append({"found": True, "image_size": [1280, 960], "corners": points.reshape(-1, 2).tolist()})
                records.append({"image_path": str(path), "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "source": "synthetic"})
            # Different file, same projection with reversed detector order and subpixel noise.
            repeated = root / 'repeated_holdout.png'
            cv2.imwrite(str(repeated), np.full((960, 1280), 25, np.uint8))
            records.append(dict(image_path=str(repeated), image_sha256=hashlib.sha256(repeated.read_bytes()).hexdigest(),
                                source='synthetic'))
            boards.append({**boards[0], 'corners': (np.asarray(boards[0]['corners'])[::-1] + .1).tolist()})
            with patch("scanner_app.core.detect_board", side_effect=boards):
                result = calibrate_intrinsics(records, 9, 6, 10, root / "results",
                                              holdout_hashes={record['image_sha256'] for record in records[-3:]})
            self.assertLess(result["rms_reprojection_px"], .001)
            self.assertAlmostEqual(result["camera_matrix"][0][0], 900, delta=.1)
            self.assertTrue(Path(result["result_path"]).exists())
            self.assertEqual(result["source"], "synthetic")
            from scanner_app.task_control import TaskCancelled
            cancel = threading.Event()
            existing = list((root / 'results').iterdir())
            def progress(done, total, message):
                if message == '保存相机内参':
                    cancel.set()
            with patch('scanner_app.core.detect_board', side_effect=boards), self.assertRaises(TaskCancelled):
                calibrate_intrinsics(records, 9, 6, 10, root / 'results',
                                     cancel_event=cancel, on_progress=progress)
            self.assertEqual(list((root / 'results').iterdir()), existing)
            self.assertEqual(len(result["used_images"]), 8)
            self.assertEqual(result["holdout"]["evaluated"], 2)
            self.assertEqual(result['holdout']['selected'], 3)
            self.assertEqual(result['rejected_images'][0]['reason'], 'near_duplicate_view')
            self.assertEqual(result['rejected_images'][0]['matched_image_sha256'], records[0]['image_sha256'])
            self.assertLess(result["holdout"]["rms_reprojection_px"], .001)
            self.assertFalse({row['sha256'] for row in result['used_images']}
                             & {row['sha256'] for row in result['holdout']['images']})

    def test_cancel_before_enable_never_sends_motion(self):
        drive = Drive()
        drive.reg.update({4: 1, 21: 10, 22: 5, 23: 10, 53: 0})
        event = threading.Event()
        event.set()
        result = jog.execute_qualified(drive, Log(), 10, .5, cancel_event=event)
        self.assertFalse(result["motion_trigger_attempted"])
        self.assertNotIn((53, 1), drive.writes)

    def test_cancel_after_enable_still_disables(self):
        event = threading.Event()
        class CancelDrive(Drive):
            def write(self, address, value):
                super().write(address, value)
                if address == 53 and value == 1:
                    event.set()
        drive = CancelDrive()
        drive.reg.update({4: 1, 21: 10, 22: 5, 23: 10, 53: 0})
        with patch.object(jog, "time", Clock()):
            result = jog.execute_qualified(drive, Log(), 10, .5, cancel_event=event)
        self.assertFalse(result["motion_trigger_attempted"])
        self.assertEqual(drive.reg[53], 0)
        self.assertNotIn((jog.P3_FORCE_JOG, 32), drive.writes)

    def test_stop_discards_pending_motion(self):
        stage = StageWorker(True)
        stage.submit("execute", rpm=10, seconds=1)
        stage.request_stop()
        stage.submit("verified_jog", direction=-1, seconds=.5, site_confirmed=True)
        stage.request_stop()
        self.assertTrue(stage.cancel.is_set())
        self.assertEqual(stage.commands.qsize(), 1)
        self.assertEqual(stage.commands.get()[2], "stop")


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        if not QFontDatabase().families():
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")

    def wait_for(self, predicate, seconds=6):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.processEvents()
            if predicate(): return
            time.sleep(.015)
        self.fail("Timed out waiting for GUI worker result")

    def test_demo_acquisition_motion_stop_and_navigation(self):
        from scanner_app.window import Workbench
        with tempfile.TemporaryDirectory() as directory, patch("serial.Serial", side_effect=AssertionError("No hardware")):
            window = Workbench(True)
            window.sessions.root = Path(directory)
            window.show()
            try:
                self.wait_for(lambda: window.current_gray is not None and window.stage_state.get("connected"))
                self.assertEqual(window.stage_state["parameters"],
                                 {4: 0, 21: 100, 22: 0, 23: 5000, 24: 100, 34: 70, 35: 65236, 42: 0, 53: 0})
                # Appearance switching must preserve acquisition and device state.
                before = window.current_gray.copy()
                with patch.object(window, "save_preferences") as save:
                    for index, theme in [(1, "dark"), (0, "light")]:
                        window.theme_buttons.button(index).click()
                        self.assertEqual(window.theme_name, theme)
                        self.assertTrue(window.camera_state["connected"])
                        self.assertTrue(window.stage_state["connected"])
                        self.assertTrue(np.array_equal(before, window.current_gray))
                    self.assertEqual(save.call_count, 2)
                window.exposure.setValue(1000)
                window.apply_camera_parameters()
                self.wait_for(lambda: window.camera_state.get("exposure_us") == 1000)
                window.add_to_calibration.setChecked(True)
                window.capture_button.click()
                self.wait_for(lambda: window.sessions.count == 1)
                self.wait_for(lambda: len(window.calibration_records) == 1)
                self.assertTrue(window.sessions.sessions()[0]["source"] == "demo")
                window.device_tabs.setCurrentIndex(1)
                self.assertEqual(window.stage_rpm.value(),100)
                self.assertEqual(window.stage_seconds.maximum(), 5)
                window.stage_seconds.setValue(.5)
                window.stage_move_button.click()
                self.wait_for(lambda: window.stage_state.get("speed_rpm", 0) > 0)
                window.global_stop.click()
                self.wait_for(lambda: not window.stage_state.get("busy") and window.stage_state.get("software_enable") == 0)
                self.assertEqual(window.stage_state['motion_outcome']['measured_range'], [100, 100])
                self.assertTrue(window.stage_state['stop_outcome']['stopped'])
                window.stage_reverse_button.click()
                self.wait_for(lambda: window.stage_state.get("speed_rpm", 0) < 0)
                window.stage_stop_button.click()
                self.wait_for(lambda: not window.stage_state.get("busy") and window.stage_state.get("software_enable") == 0)
                window.on_stage_state({'connected':True,'busy':False,'alarm':1,'speed_rpm':0,'software_enable':0})
                self.assertFalse(window.stage_move_button.isEnabled())
                self.assertTrue(window.stage_stop_button.isEnabled())
                self.assertIn('超速',window.stage_alarm_label.text())
                window.on_stage_state({'connected':True,'busy':False,'alarm':0,'speed_rpm':0,'software_enable':0,
                                       'parameters':{4:1,22:1,23:10,24:0,53:0}})
                self.assertFalse(window.stage_move_button.isEnabled())
                window.stage_state['parameters']={4:1,22:1,23:5000,24:0,34:70,35:65236,42:0,53:0}
                with patch.object(window,'demo',False):
                    window.on_stage_state({'connected':True,'busy':False,'alarm':0,'speed_rpm':0,'software_enable':None})
                    self.assertIn('待刷新',window.stage_note.text())
                for i in range(4):
                    window.nav.button(i).click()
                    self.assertEqual(window.pages.currentIndex(), i)
                window.switch_page(1)
                window.detect_current()
                self.wait_for(lambda: window.analysis is None, 15)
                self.assertTrue(window.calibration_canvas.corners)
                self.assertIsNone(window.diagnostics()["stage"]["error"] if "error" in window.diagnostics()["stage"] else None)
            finally:
                window.close()
                self.wait_for(lambda: not window.camera.isRunning() and not window.stage.isRunning())
                self.app.processEvents()

    def test_servo_page_shows_feedback_during_demo_short_step(self):
        from scanner_app.window import Workbench
        window = Workbench(True)
        try:
            window.nav.button(4).click()
            page = window.servo_monitor
            self.wait_for(page.short_pr_button.isEnabled)
            page.short_pr_button.click()
            self.wait_for(lambda: window.stage_state.get('short_pr_result') == 'demo_short_pr')
            self.assertTrue(any(row.get('speed', 0) < 0 for row in page.curves.samples))
            self.assertIn('短步完成', page.short_pr_status.text())
        finally:
            window.close()
            self.wait_for(lambda: not window.camera.isRunning() and not window.stage.isRunning())

    def test_position_configuration_displays_unverified_trigger_condition(self):
        from scanner_app.servo_monitor import VerifiedMotionControls
        from p100s_position import inspect_position_configuration
        from test_p100s_position import Readback
        worker = Mock()
        controls = VerifiedMotionControls(worker, Mock())
        drive = Readback()
        try:
            for delay, condition in ((0, 'ZSPD'), (1, 'CMDOK')):
                drive.blocks[0x200][1] = delay
                with patch('p100s_position.time.sleep'):
                    result = inspect_position_configuration(drive)
                controls.set_state(dict(connected=True, read_only=True, active_control_mode=0,
                                        position_inspection=result))
                self.assertIn(condition, controls.position_check_summary.text())
                self.assertIn('未验证触发就绪', controls.position_check_summary.text())
                self.assertFalse(controls.forward_button.isEnabled())
                self.assertTrue(controls.position_check_button.isEnabled())
            controls.position_check_button.click()
            worker.submit.assert_called_once_with('position_inspect')
            drive.write.assert_not_called()
        finally:
            controls.close()

    def test_verified_controls_require_confirmation_and_share_stop(self):
        from scanner_app.servo_monitor import VerifiedMotionControls
        worker, stop = Mock(), Mock()
        controls = VerifiedMotionControls(worker, stop)
        ready = {'source': 'hardware', 'connected': True, 'read_only': False, 'port': 'COM3',
                 'verified_trial_ready': True, 'speed_rpm': 0, 'software_enable': 0, 'alarm': 0}
        try:
            controls.set_state(ready)
            controls.seconds.setValue(5)
            self.assertTrue(controls.forward_button.isEnabled())
            with patch.object(controls, 'confirm_site', return_value=False):
                controls.reverse_button.click()
                worker.submit.assert_not_called()
            with patch.object(controls, 'confirm_site', return_value=True) as confirm:
                controls.reverse_button.click()
                confirm.assert_called_once_with(-1, 5.0, False)
                worker.submit.assert_called_once_with(
                    'verified_jog', direction=-1, seconds=5.0, site_confirmed=True)
            controls.set_state({**ready, 'busy': True})
            self.assertFalse(controls.forward_button.isEnabled())
            self.assertFalse(controls.reverse_button.isEnabled())
            self.assertTrue(controls.seconds.isEnabled())
            controls.seconds.lineEdit().selectAll()
            QTest.keyClicks(controls.seconds.lineEdit(), '2.7')
            QTest.keyClick(controls.seconds.lineEdit(), Qt.Key_Return)
            self.assertEqual(controls.seconds.value(), 2.7)
            controls.stop_button.click()
            stop.assert_called_once()
            controls.set_state(ready)
            with patch.object(controls, 'confirm_site', return_value=True):
                controls.forward_button.click()
            self.assertEqual(worker.submit.call_args.kwargs['seconds'], 2.7)
            controls.set_state({**ready, 'read_only': True})
            self.assertFalse(controls.qualify_button.isEnabled())
            self.assertFalse(controls.stop_button.isEnabled())
        finally:
            controls.close()

    def test_switching_demo_control_mode_updates_both_pages_without_motion(self):
        from scanner_app.window import Workbench
        with patch("serial.Serial", side_effect=AssertionError("No hardware")):
            window = Workbench(True)
            try:
                self.wait_for(lambda: window.stage_state.get('active_control_mode') == 1)
                main = window.stage_controls
                monitor = window.servo_monitor.motion_controls
                monitor.seconds.setValue(1.8)
                self.assertEqual(main.seconds.value(), 1.8)
                main.mode_selector.setCurrentIndex(main.mode_selector.findData(0))
                main.mode_apply_button.click()
                self.wait_for(lambda: window.stage_state.get('active_control_mode') == 0
                              and not window.stage_state.get('busy'))
                self.assertFalse(main.forward_button.isEnabled())
                self.assertFalse(monitor.reverse_button.isEnabled())
                self.assertTrue(main.stop_button.isEnabled())
                self.assertIn('位置模式', monitor.mode_status.text())
                self.assertIn('反馈', main.position_status.text())
                self.assertEqual(window.stage_state['speed_rpm'], 0)
                self.assertEqual(window.stage_state['software_enable'], 0)
                monitor.mode_selector.setCurrentIndex(monitor.mode_selector.findData(1))
                monitor.mode_apply_button.click()
                self.wait_for(main.forward_button.isEnabled)
            finally:
                window.close()
                self.wait_for(lambda: not window.camera.isRunning() and not window.stage.isRunning())


if __name__ == "__main__":
    unittest.main()

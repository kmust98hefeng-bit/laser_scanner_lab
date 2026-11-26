"""Offline workflow dispatch/cancellation tests; no hardware is opened."""
from copy import deepcopy
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import capture_calibration_workflow as adapter
import capture_turntable_calibration_trial as capture
import p100s_factory_timed_trial as trial
import p100s_internal_speed as speed
from test_p100s_factory_timed_trial import Drive, GUARD
from test_p100s_jog import Clock, Log


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 11, 15, 8, 0, tzinfo=timezone.utc)
        self.request = dict(schema_version=1, request_id='offline_test_123', mode='laser', direction='reverse',
                            stations=3, laser_state='both_on', confirmed_utc=self.now.isoformat(),
                            confirmation_text='Offline test fixture only; not live authorization',
                            site={k: True for k in adapter.REQUIRED_SITE_FIELDS})

    def test_request_binds_laser_mode_direction_and_envelope(self):
        actual = adapter.validate_request(self.request, self.now)
        args = adapter.capture_arguments(actual, Path('cancel.request'))
        self.assertIn('--laser-aware-stability', args)
        self.assertEqual(args[args.index('--stations') + 1], '3')
        self.assertEqual(args[args.index('--direction') + 1], 'reverse')
        self.assertFalse(any(v in args for v in ('--resume', '--observe-forward-zero', '--seconds', '--rpm')))
        for mode in ('intrinsics', 'axis'):
            r = dict(self.request, mode=mode, laser_state='off')
            self.assertEqual(adapter.validate_request(r, self.now)['mode'], mode)
            self.assertNotIn('--laser-aware-stability', adapter.capture_arguments(r))

    def test_rejects_missing_site_wrong_laser_and_expanded_request(self):
        changes = [dict(stations=12), dict(stations=True), dict(mode='trial'), dict(direction='both'),
                   dict(laser_state='off'), dict(schema_version=True), dict(serial='COM4'),
                   dict(site={k: False for k in adapter.REQUIRED_SITE_FIELDS})]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                adapter.validate_request(dict(self.request, **change), self.now)

    def test_confirmation_does_not_expire_but_rejects_future_or_naive_time(self):
        old = dict(self.request, confirmed_utc=(self.now - timedelta(days=30)).isoformat())
        self.assertEqual(adapter.validate_request(old, self.now), old)
        for stamp in (self.now + timedelta(seconds=1), self.now.replace(tzinfo=None)):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                adapter.validate_request(dict(self.request, confirmed_utc=stamp.isoformat()), self.now)

    def test_dispatch_claims_once_passes_same_event_and_preserves_guard(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);path = root/'request.json';path.write_text(json.dumps(self.request))
            event = Event();runner = Mock(return_value=0);progress = Mock()
            guard = Mock(return_value=dict(planned_seconds_per_direction=5., max_travel_motor_revolutions=9, host_stop_motor_rpm=120))
            self.assertEqual(adapter.execute_request(path, root/'cancel.request', root=root, capture_main=runner,
                                                    load_guard=guard, now=self.now, cancel_event=event, on_progress=progress), 0)
            self.assertIs(runner.call_args.kwargs['cancel_event'], event)
            self.assertIs(runner.call_args.kwargs['on_progress'], progress)
            self.assertEqual(runner.call_args.kwargs['workflow_context']['request'], self.request)
            with self.assertRaises(FileExistsError):
                adapter.execute_request(path, root=root, capture_main=runner, load_guard=guard, now=self.now)
            self.assertEqual(runner.call_count, 1)

    def test_cancelled_request_never_initializes_hardware_or_guard(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);path = root/'request.json';path.write_text(json.dumps(self.request))
            event = Event();event.set();runner = Mock();guard = Mock()
            with self.assertRaises(InterruptedError):
                adapter.execute_request(path, root=root, capture_main=runner, load_guard=guard, now=self.now, cancel_event=event)
            runner.assert_not_called();guard.assert_not_called()

    def test_invalid_guard_or_outside_path_never_dispatches(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);path = root/'request.json';path.write_text(json.dumps(self.request));runner = Mock()
            guard = Mock(return_value=dict(planned_seconds_per_direction=10., max_travel_motor_revolutions=18, host_stop_motor_rpm=120))
            with self.assertRaises(ValueError):
                adapter.execute_request(path, root=root, capture_main=runner, load_guard=guard, now=self.now)
            with self.assertRaises(ValueError):
                adapter.workspace_path(root.parent/'outside.json', root, must_exist=False)
            runner.assert_not_called()


class CancellationTests(unittest.TestCase):
    def test_cancel_during_frame_does_not_mask_encoder_fault(self):
        event = Event();clock = Clock();profile = trial.load_verified_trial(GUARD)
        sample = Drive(clock, profile).monitor()
        after = deepcopy(sample);after['encoder_words'][0] += 500
        drive = Mock();drive.monitor.side_effect = [sample, after]
        def image(**kwargs):
            event.set()
            return b'\0', {'width':1, 'height':1, 'trigger_sent_utc':'offline', 'image_sha256':'offline'}
        camera = Mock();camera.capture.side_effect = image
        with patch.object(capture, 'save_frame') as save:
            with self.assertRaisesRegex(RuntimeError, 'encoder changed'):
                capture.stationary_frames(camera, {}, drive, Mock(), Path('.'), 'offline',
                                          {'groups':{}, 'laser_state':'off'}, event)
        save.assert_called_once()

    def test_cancel_then_camera_cleanup_failure_is_not_cancelled_success(self):
        for mode, restore_failure, close_errors in [('axis', True, []), ('laser', False, ['close failed'])]:
            with self.subTest(mode=mode), TemporaryDirectory() as directory, ExitStack() as stack:
                camera = Mock();camera.opened = True
                camera.__enter__ = Mock(return_value=camera)
                camera.acquisition_window = {'offset_px':[0,0], 'size_px':[1,1], 'max_size_px':[1,1]}
                camera.settings = {'ExposureTime':20000 if mode == 'axis' else 8000, 'Gain':0}
                camera.close.return_value = close_errors
                if restore_failure:
                    camera.cam.MV_CC_SetFloatValue.side_effect = RuntimeError('restore failed')
                sdk = SimpleNamespace(MvCamera=SimpleNamespace())
                for name, value in [('ROOT',Path(directory)), ('run_id',Mock(return_value='offline')),
                                    ('load_verified_trial',Mock(return_value={})), ('load_sdk',Mock(return_value=sdk)),
                                    ('enumerate_devices',Mock(return_value=([],[{'serial':'DB3020797','index':0}]))),
                                    ('TriggerCamera',Mock(return_value=camera)), ('InternalDrive',Mock()),
                                    ('collect_stations',Mock(side_effect=InterruptedError('cancel after verified motion')))]:
                    stack.enter_context(patch.object(capture,name,value))
                stack.enter_context(patch.object(capture.serial, 'Serial'))
                self.assertEqual(capture.main(['--mode',mode,'--site-confirmation','offline']),1)
                capture.collect_stations.assert_called_once()
                result = json.loads(next(Path(directory).glob('results/calibration/*/report.json')).read_text(encoding='utf-8'))
                self.assertEqual(result['status'], 'failed' if restore_failure else 'camera_release_unverified')

    def test_file_cancel_latches_and_external_event_merges(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'cancel';external = Event();event = capture.FileCancelEvent(path, external)
            self.assertFalse(event.is_set());path.touch();self.assertTrue(event.is_set());path.unlink();self.assertTrue(event.is_set())
            other = capture.FileCancelEvent(external_event=external);external.set();self.assertTrue(other.is_set())

    def test_cleanup_failure_is_not_reported_as_successful_cancel(self):
        for result in [dict(status='stop_unverified_use_physical_emergency_stop'),
                       dict(status='cancelled_and_stop_verified', cleanup_stop={'confirmed': False}, restored_parameters={})]:
            with self.assertRaises(RuntimeError):capture.require_motion_completed(result)
        with self.assertRaises(InterruptedError):
            capture.require_motion_completed(dict(status='cancelled_and_stop_verified', cleanup_stop={'confirmed': True}, restored_parameters={22:3}))

    def test_cancel_in_motion_uses_existing_disable_stop_restore(self):
        profile = trial.load_verified_trial(GUARD);clock = Clock();drive = Drive(clock, profile);external = Event()
        event = capture.FileCancelEvent(external_event=external)
        def progress(sample, phase):
            if phase == 'moving':external.set()
        with patch.object(trial,'time',clock), patch.object(speed,'time',clock):
            result = trial.run_verified_trial(drive,Log(),profile,direction=-1,seconds=2.,cancel_event=event,on_sample=progress)
        self.assertEqual(result['status'],'cancelled_and_stop_verified')
        self.assertTrue(result['motion_trigger_attempted']);self.assertTrue(result['cleanup_stop']['confirmed'])
        self.assertEqual(result['restored_parameters'],profile['panel_registers'])
        self.assertEqual(drive.registers[53],0);self.assertEqual(drive.registers[22],3);self.assertEqual(drive.registers[24],100)
        self.assertFalse(any(address in (23,34,35) for address,_ in drive.writes))

    def test_motion_cancel_with_stop_failure_cannot_be_successful_cancel(self):
        profile = trial.load_verified_trial(GUARD);clock = Clock();drive = Drive(clock, profile);event = Event()
        def progress(sample, phase):
            if phase == 'moving':
                drive.fail_stop = True;event.set()
        with patch.object(trial,'time',clock), patch.object(speed,'time',clock):
            result = trial.run_verified_trial(drive,Log(),profile,direction=-1,seconds=2.,cancel_event=event,on_sample=progress)
        self.assertNotEqual(result['status'],'cancelled_and_stop_verified')
        with self.assertRaises(RuntimeError):capture.require_motion_completed(result)

    def test_cancelled_segment_cannot_capture_next_station(self):
        event = Event();grid = np.mgrid[:8,:11].transpose(1,2,0).astype(float)
        report={'motions':[],'stations':[],'groups':{},'direction':'reverse','acceptance':{'post_restore_settle_s':.6},'planned_stations':3,'time_at_reference_s':2.}
        camera=SimpleNamespace(acquisition_window={'size_px':[2448,2048]});journal=Mock()
        def still(*args,**kwargs):return grid
        def move(*args,**kwargs):
            self.assertIs(kwargs['cancel_event'],event)
            return dict(status='cancelled_and_stop_verified',cleanup_stop={'confirmed':True},restored_parameters={22:3})
        with patch.object(capture,'stationary_frames',side_effect=still) as snapshots, patch.object(capture,'run_verified_trial',side_effect=move), patch.object(capture,'TargetViewIndex') as views:
            views.return_value.match_or_add.return_value=None
            with self.assertRaises(InterruptedError):
                capture.collect_stations(camera,{},Mock(),journal,{},Path('.'),report,'laser',cancel_event=event)
        self.assertEqual(snapshots.call_count,1);self.assertEqual(len(report['stations']),1);self.assertEqual(len(report['motions']),1)


if __name__=='__main__':unittest.main()

from types import SimpleNamespace
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

import check_turntable_short_start as optical_start
import p100s_reduced_load_speed_step as step


class ZeroStabilityTests(unittest.TestCase):
    def observe(self, readings, optics):
        clock = 0
        samples = iter(readings)
        report = {'enable_request_monotonic_ns': 0, 'zero_samples': []}

        def monitor():
            nonlocal clock
            clock += 95_000_000
            torque, offset = next(samples)
            raw = [0] * 8
            raw[7] = torque & 65535
            return {'outputs': 26, 'mode': 1, 'speed_command_raw': 0, 'speed_rpm': 0, 'alarm': 0,
                    'inputs': 0, 'encoder_words': [100 + offset, 0], 'raw': raw}

        camera = SimpleNamespace(check=lambda: None, stationary_between=lambda *_: optics)
        with patch.object(step.time, 'monotonic_ns', lambda: clock):
            try:
                step.wait_for_zero_stability(SimpleNamespace(monitor=monitor), SimpleNamespace(error=None),
                                             report, camera, 100)
            except RuntimeError as error:
                return report, str(error)
        return report, None

    def test_waits_for_three_zeros_after_transient(self):
        report, error = self.observe([(-1, -3), (-1, 1), (0, 1), (0, 0), (0, 1)], {'frame_indices': [1, 2, 3]})
        self.assertIsNone(error)
        self.assertEqual(report['zero_stability']['encoder_offsets_counts'], [1, 0, 1])

    def test_phase_excursion_stops_without_waiting_for_return(self):
        report, error = self.observe([(-1, -9)], {'frame_indices': [1, 2, 3]})
        self.assertIn('guard stopped', error)
        self.assertEqual(len(report['zero_samples']), 1)

    def test_displacement_within_hard_limit_still_needs_stationary_encoder(self):
        report, error = self.observe([(0, offset) for offset in [0, 5, 0] * 3], {'frame_indices': [1, 2, 3]})
        self.assertIn('window expired', error)
        self.assertNotIn('zero_stability', report)

    def test_camera_missing_does_not_release(self):
        report, error = self.observe([(0, 0)] * 9, None)
        self.assertIn('window expired', error)
        self.assertNotIn('zero_stability', report)


class ReverseStartTests(unittest.TestCase):
    def test_reverse_zero_cut_retains_the_signed_displacement_guard(self):
        origin = 1000
        for positions, accepted in (((860, 859, 859), True), ((743,), False), ((1033,), False)):
            with self.subTest(positions=positions):
                writes = []
                ticks = iter((0, 50_000_000, 100_000_000, 150_000_000, 200_000_000,
                              250_000_000, 300_000_000, 350_000_000))
                drive = SimpleNamespace(direction=-1, write=lambda *args: writes.append(args),
                                        read=lambda *_: [870, 0, 0, 18])
                samples = iter(positions)
                drive.monitor = lambda: {'encoder_words': [next(samples), 0], 'alarm': 0, 'inputs': 0,
                                         'outputs': 26, 'mode': 1, 'speed_command_raw': 0,
                                         'speed_rpm': 0, 'raw': [0] * 8}
                previous = {'encoder_words': [positions[0], 0], 'sample_monotonic_ns': 0}
                report = {}
                args = (drive, SimpleNamespace(error=None), report, SimpleNamespace(check=lambda: None),
                        origin, previous)
                with patch.object(step.time, 'monotonic_ns', lambda: next(ticks)):
                    if accepted:
                        step.observe_index_zero_cut(*args)
                        self.assertEqual(writes, [(24, 0), (53, 0)])
                        self.assertEqual(report['zero_cut']['first_disabled']['encoder_phase'], 870)
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'zero-cut guard'):
                            step.observe_index_zero_cut(*args)
                        self.assertEqual(writes, [(24, 0)])

    def test_reverse_drive_allows_only_one_nonzero_reference(self):
        drive = step.LoadedReverseStartDrive(None, None)
        with patch.object(step.InternalDrive, 'write') as write:
            for invalid in (4, -3, -5):
                with self.assertRaises(ValueError):
                    drive.write(24, invalid)
            drive.write(24, -4)
            write.assert_called_once_with(24, -4)

    def test_optical_progress_requires_the_commanded_direction(self):
        start = 1_000_000_000
        stop = 1_800_000_000
        frames = []
        offsets = []

        def add(t, amount):
            frames.append({'path': 'image.png', 'sha256': hashlib.sha256(b'frame').hexdigest(),
                           'trigger_monotonic_ns': t, 'received_monotonic_ns': t + 1,
                           'yaw_deg': amount})
            offsets.extend([([0, 0], .99), ([0, 0], .99), ([amount * 10, 0], .99), ([amount * 10, 0], .99)])

        for i in range(12):
            add(i * 50_000_000, 0)
        for group in range(4):
            for offset in (15, 60, 105):
                add(start + (group * 150 + offset) * 1_000_000, (group + 1) * .01)
        for i in range(4):
            add(stop + (i + 1) * 50_000_000, .04)
        motion = {'status': 'bounded_observation_complete', 'end_reason': 'motor_tracking_window_complete',
                  'stop': {'confirmed': True}, 'settled_in_bound': True, 'camera_session': 'capture',
                  'tracking_interval_monotonic_ns': [start, start + 600_000_000],
                  'start_monotonic_ns': start, 'disable_request_monotonic_ns': start + 600_000_000,
                  'stop_verified_monotonic_ns': stop}
        optical = {'status': 'offline_photometric_replay', 'session': 'capture',
                   'sensor_window_xywh': [0, 0, 1, 1], 'frames': frames}
        for reference, expected in ((-4, 'short_tracking_verified'), (4, 'short_tracking_unverified')):
            with (patch.object(optical_start.Path, 'read_bytes', return_value=b'frame'),
                  patch.object(optical_start.cv2, 'imdecode', return_value=np.zeros((1, 1))),
                  patch.object(optical_start, 'patch'),
                  patch.object(optical_start, 'shift', side_effect=offsets)):
                result = optical_start.check({**motion, 'signed_reference_rpm': reference}, optical)
            self.assertEqual(result['status'], expected)


if __name__ == '__main__':
    unittest.main()

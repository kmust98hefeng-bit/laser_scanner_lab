import threading
import unittest
from unittest.mock import patch

import p100s_loaded_speed_ramp as ramp
from test_p100s_jog import Clock, Log
from test_p100s_pr_stage import PositionDrive


class RampTests(unittest.TestCase):
    def run_ramp(self, overspeed, late_tracking=False, slower_integral=False, direct_four=False, torque_cap=14):
        clock = Clock()

        class RampDrive(PositionDrive):
            def __init__(self):
                super().__init__()
                self.reg[34], self.reg[35] = ramp.TORQUE_LIMITS
                self.encoder = 0
                self.first_moving_sample = None

            def monitor(self):
                clock.sleep(.1)
                sample = super().monitor()
                reference = self.reg[24] if self.reg[53] else 0
                speed = 7 if overspeed and reference else reference
                if late_tracking and reference == 2:
                    if self.first_moving_sample is None:
                        self.first_moving_sample = clock.monotonic()
                    if clock.monotonic() - self.first_moving_sample < 2.7:
                        speed = .25
                self.encoder += round(speed * 131072 / 600)
                sample.update(speed_rpm=round(speed), encoder_words=[self.encoder % 65536, self.encoder // 65536])
                return sample

        drive = RampDrive()
        log = Log()
        log.error = None
        report = {}
        with patch.object(ramp, 'time', clock), patch('p100s_internal_speed.time', clock):
            if overspeed:
                with self.assertRaisesRegex(RuntimeError, 'Speed or direction'):
                    ramp.check_loaded_speed_ramp(drive, log, report, 1, threading.Event(),
                                                 slower_integral=slower_integral, direct_four=direct_four,
                                                 torque_cap=torque_cap)
            else:
                ramp.check_loaded_speed_ramp(drive, log, report, 1, threading.Event())
        self.assertEqual(drive.read(53), [0])
        self.assertEqual(drive.read(24), [0])
        self.assertEqual(drive.read(23), [10])
        self.assertEqual(drive.read(6), [150])
        self.assertEqual(drive.read(5), [300])
        self.assertEqual(drive.read(42), [0])
        self.assertEqual(drive.read(34, 2), [14, 65522])
        if slower_integral:
            self.assertIn((6, 300), drive.writes)
            self.assertFalse(any(address == 8 for address, _ in drive.writes))
        self.assertTrue(report['stop']['confirmed'])
        return report

    def test_steps_require_speed_and_encoder_tracking(self):
        report = self.run_ramp(overspeed=False)
        self.assertEqual([row['reference_rpm'] for row in report['commands']], [2, 3, 4])
        self.assertEqual(report['status'], 'speed_ramp_motor_tracking_verified')

    def test_first_speed_spike_does_not_escalate(self):
        report = self.run_ramp(overspeed=True)
        self.assertEqual([row['reference_rpm'] for row in report['commands']], [2])
        self.assertEqual(report['status'], 'failed')

    def test_late_tracking_can_finish_first_hold_without_raising_reference_early(self):
        report = self.run_ramp(overspeed=False, late_tracking=True)
        first, second = report['commands'][:2]
        self.assertGreater(second['monotonic'] - first['monotonic'], 3)
        self.assertLess(second['monotonic'] - first['monotonic'], 4)

    def test_slow_integral_comparison_restores_gain_after_a_spike(self):
        report = self.run_ramp(overspeed=True, slower_integral=True)
        self.assertEqual(report['speed_integral_ms'], 300)
        self.assertEqual([row['reference_rpm'] for row in report['commands']], [2])

    def test_direct_four_restores_comparison_profile_after_a_spike(self):
        report = self.run_ramp(overspeed=True, direct_four=True, torque_cap=15)
        self.assertEqual(report['temporary_settings'], {5: 450, 6: 300, 42: 500, 34: 15, 35: 65521})
        self.assertEqual([row['reference_rpm'] for row in report['commands']], [4])

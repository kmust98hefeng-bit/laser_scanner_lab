"""Position auditing and completion evidence; never issues motion commands."""
import copy
import tempfile
from pathlib import Path
import threading
import unittest
from unittest.mock import patch, Mock

from p100s_jog import factory_pa_defaults
from p100s_position import RelativePositionPlan, PositionCompletion, inspect_position_configuration


def words(value):
    value &= 0xffffffff
    return [value & 0xffff, value >> 16]


def sample(displacement=0, command=None, *, origin=2**31 - 100, phase=130000,
           speed=0, outputs=30, alarm=0):
    command = displacement if command is None else command
    raw = [0] * 21
    raw[1:3] = words(origin + displacement)
    raw[3:5] = words(origin + command)
    raw[5:7] = words(command - displacement)
    return dict(raw=raw, mode=0, alarm=alarm, speed_rpm=speed, inputs=0, outputs=outputs,
                encoder_words=words((phase + displacement) % 131072))


class Readback:
    def __init__(self):
        self.pa = {**factory_pa_defaults(), 12: 1, 13: 1, 14: 0, 15: 0, 16: 130,
                   18: 0, 55: 0, 57: 0}
        self.blocks = {71: [1, 96, 0], 0x200: [0, 1] + [0, 0, 1000] * 8,
                       0x100: [1, 2, 3, 4, 0, 0], 0x10f: [0] * 5,
                       0x11e: [0, 0], 0x114: [18, 3, 5, 8, 18]}
        self.reads = []
        self.write = Mock(side_effect=AssertionError('read-only audit wrote a register'))

    def read(self, address, count=1):
        self.reads.append((address, count))
        return self.blocks[address][:count] if address in self.blocks else [self.pa[address]]

    def monitor(self):
        return sample(outputs=22)


class PositionTests(unittest.TestCase):
    def test_audit_returns_units_and_rejects_old_limits_without_writes(self):
        drive = Readback()
        with patch('p100s_position.time.sleep'):
            report = inspect_position_configuration(drive)
            self.assertTrue(report['baseline_compatible'], report['issues'])
            self.assertEqual(report['pulses_per_motor_turn'], 10000)
            self.assertFalse(report['position_motion_accepted'])
            drive.pa[23], drive.pa[34], drive.pa[35] = 6, 14, 65522
            drive.blocks[0x200][3] = 192
            report = inspect_position_configuration(drive)
        self.assertFalse(report['baseline_compatible'])
        self.assertTrue(any('PA23=6' in issue for issue in report['issues']))
        self.assertTrue(any('非零圈数' in issue for issue in report['issues']))
        drive.write.assert_not_called()

    def test_audit_cancels_and_refuses_changing_configuration(self):
        drive = Readback()
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(InterruptedError):
            inspect_position_configuration(drive, cancel_event=cancelled)
        self.assertEqual(drive.reads, [])
        original = drive.monitor
        def changing():
            drive.pa[11] = 9999
            return original()
        drive.monitor = changing
        with patch('p100s_position.time.sleep'):
            report = inspect_position_configuration(drive)
        self.assertTrue(any('检查期间参数' in issue for issue in report['issues']))

    def test_trigger_condition_explanation_never_asserts_readiness_or_writes(self):
        drive = Readback()
        for delay, condition in ((0, 'ZSPD'), (1, 'CMDOK'), (200, 'CMDOK')):
            drive.blocks[0x200][1] = delay
            with patch('p100s_position.time.sleep'):
                result = inspect_position_configuration(drive)
            note = result['trigger_diagnostics']
            self.assertEqual(note['completion_delay_ms'], delay)
            self.assertEqual(note['reacceptance_condition'], condition)
            self.assertFalse(note['condition_verified'])
            self.assertTrue(result['baseline_compatible'])
        drive.write.assert_not_called()

    def test_quarter_turn_both_directions_handles_signed32_and_encoder_wrap(self):
        for direction in (-1, 1):
            plan = RelativePositionPlan(direction * 2500)
            self.assertEqual(plan.describe()['motor_revolutions'], direction * .25)
            self.assertIsNone(plan.describe()['table_angle_deg'])
            tracker = PositionCompletion(plan, sample(), 10.)
            target = direction * 32768
            first = tracker.observe(sample(direction * 16384, target, speed=direction * 75), 10.1)
            self.assertFalse(first['motor_target_reached'])
            for elapsed in (.2, .3, .4):
                result = tracker.observe(sample(target), 10 + elapsed)
                self.assertFalse(result['motor_target_reached'])
            result = tracker.observe(sample(target), 10.51)
            self.assertTrue(result['motor_target_reached'])
            self.assertEqual(result['command_delta_counts'], target)
            self.assertEqual(result['encoder_delta_counts'], target)
            self.assertIsNone(result['table_target_reached'])

    def test_zero_speed_and_coin_without_target_never_complete(self):
        tracker = PositionCompletion(RelativePositionPlan(2500), sample(), 0.)
        for index in range(1, 20):
            result = tracker.observe(sample(), index * .1)
            self.assertFalse(result['motor_target_reached'])

    def test_sub_tolerance_target_still_requires_observed_motor_progress(self):
        tracker = PositionCompletion(RelativePositionPlan(1), sample(), 0.)
        for index in range(1, 10):
            result = tracker.observe(sample(0, 13), index * .1)
            self.assertFalse(result['motor_target_reached'])

    def test_alarm_speed_direction_gap_and_stale_feedback_stop(self):
        for bad, stamp in ((sample(10, alarm=1), .1), (sample(10, speed=121), .1),
                           (sample(-300), .1), (sample(), .25)):
            tracker = PositionCompletion(RelativePositionPlan(2500), sample(), 0.)
            with self.assertRaises(RuntimeError):
                tracker.observe(bad, stamp)
        tracker = PositionCompletion(RelativePositionPlan(2500), sample(), 0.)
        tracker.observe(sample(16384, 32768, speed=75), .1)
        for index in range(2, 8):
            stale = sample(32768)
            stale['raw'][1:3] = sample()['raw'][1:3]
            self.assertFalse(tracker.observe(stale, index * .1)['motor_target_reached'])

    def test_unsettled_endpoint_resets_window(self):
        tracker = PositionCompletion(RelativePositionPlan(2500), sample(), 0.)
        tracker.observe(sample(16384, 32768, speed=75), .1)
        for index, displacement in enumerate((32768, 32780, 32768, 32780, 32768), 2):
            self.assertFalse(tracker.observe(sample(displacement, 32768), index * .1)['motor_target_reached'])

    def test_worker_check_uses_existing_owner_and_persists_readonly_result(self):
        from scanner_app.services import StageWorker
        worker = StageWorker(False)
        worker.connected = True
        worker.read_only = True
        worker.drive = Readback()
        with tempfile.TemporaryDirectory() as directory, patch('p100s_position.time.sleep'):
            worker.session_directory = Path(directory)
            worker.read_position_configuration()
            result = worker.snapshot()['position_inspection']
            self.assertEqual(result['parameter_writes'], 0)
            self.assertTrue(Path(result['report_path']).is_file())
            worker.drive.write.assert_not_called()


if __name__ == '__main__':
    unittest.main()

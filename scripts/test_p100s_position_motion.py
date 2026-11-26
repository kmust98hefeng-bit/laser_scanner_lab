"""Fault-injected finite position sequencing with a deterministic simulated drive."""
import copy
import threading
import unittest
from unittest.mock import Mock, patch

from p100s_jog import factory_pa_defaults
from p100s_position import RelativePositionPlan, PR_MODE, PR_DELAY, PR_PULSES, PR_SPEED, PR_TRIGGER
from p100s_position_motion import PositionDrive, run_position_action
from test_p100s_position import words


class Clock:
    def __init__(self):
        self.value = 10.
    def now(self):
        return self.value
    def sleep(self, seconds):
        self.value += seconds


class Drive:
    def __init__(self, clock):
        self.clock = clock
        self.pa = {**factory_pa_defaults(), 12: 1, 13: 1, 14: 0, 15: 0, 16: 130,
                   18: 0, 55: 0, 57: 0}
        self.pr = [0, 1] + [0, 0, 1000] * 8
        self.force = [0] * 5
        self.writes = []
        self.edges = []
        self.position = self.command = 0
        self.alarm = 0
        self.on_write = None
        self.on_monitor = None
        self.rollback_on_disable = 0
        self.stop_ignored = False

    def read(self, address, count=1):
        self.clock.sleep(.001)
        blocks = {71: [1, 96, 0], 0x200: self.pr, 0x100: [1, 2, 3, 4, 0, 0],
                  0x10f: self.force, 0x11e: [0, 0], 0x114: [18, 3, 5, 8, 18]}
        if address in blocks:
            return blocks[address][:count]
        if 0x200 <= address < 0x21a:
            return self.pr[address - 0x200:address - 0x200 + count]
        if 0x10f <= address < 0x114:
            return self.force[address - 0x10f:address - 0x10f + count]
        return [self.pa[address]]

    def write(self, address, value):
        self.clock.sleep(.005)
        self.writes.append((address, value))
        if address == 53 and value == 0 and self.stop_ignored:
            raise RuntimeError('disable unavailable')
        if address == 53 and value == 0 and self.pa[53] == 1 and self.command:
            self.position -= self.rollback_on_disable
        if address == PR_TRIGGER and value == 8 and not self.force[3] & 8:
            pulses = self.pr[3]
            pulses = pulses - 65536 if pulses & 32768 else pulses
            self.edges.append(pulses)
            self.command += round(pulses * 131072 / 10000)
        if address >= 0x200:
            self.pr[address - 0x200] = value & 0xffff
        elif address >= 0x10f:
            self.force[address - 0x10f] = value
        else:
            self.pa[address] = value
        if self.on_write:
            self.on_write(address, value)

    def monitor(self):
        self.clock.sleep(.065)
        speed = 0
        if self.pa[53] and self.position != self.command:
            error = self.command - self.position
            delta = min(abs(error), 14000) * (1 if error > 0 else -1)
            self.position += delta
            speed = 100 * (1 if delta > 0 else -1) if self.position != self.command else 0
        raw = [0] * 21
        raw[1:3] = words(self.position)
        raw[3:5] = words(self.command)
        raw[5:7] = words(self.command - self.position)
        result = dict(raw=raw, mode=self.pa[4], speed_rpm=speed, alarm=self.alarm, inputs=0,
                      outputs=18 | (8 if self.pa[53] else 0) | (4 if abs(self.command - self.position) <= 130 else 0),
                      encoder_words=words((130000 + self.position) % 131072))
        if self.on_monitor:
            self.on_monitor(result)
        return result


class PositionMotionTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.drive = Drive(self.clock)
        self.log = Mock()
        self.log.error = None
        self.cancel = threading.Event()
        self.original_pa = copy.deepcopy(self.drive.pa)
        self.original_pr = self.drive.pr[:]

    def run_action(self, pulses=2500, callback=None, **options):
        with patch('p100s_position_motion.time.perf_counter', self.clock.now), \
                patch('p100s_position_motion.time.sleep', self.clock.sleep):
            return run_position_action(self.drive, self.log, RelativePositionPlan(pulses) if pulses else None,
                                       site_confirmed=True, cancel_event=self.cancel, on_sample=callback, **options)

    def test_trigger_delay_comparison_is_explicit_checked_and_restored(self):
        for delay in (0, 1):
            self.setUp()
            result = self.run_action(100, completion_delay_ms=delay)
            self.assertEqual(result['completion_delay_ms'], delay)
            self.assertIn((PR_DELAY, delay), self.drive.writes)
            self.assertEqual(self.drive.edges, [0, 100])
            self.assertEqual(self.drive.pr, self.original_pr)
        for delay in (True, -1, 2, 1.0):
            self.setUp()
            with self.assertRaises(ValueError):
                self.run_action(100, completion_delay_ms=delay)
            self.assertEqual(self.drive.writes, [])

    def assert_stopped(self, report):
        self.assertTrue(report['stop']['confirmed'], report)
        self.assertEqual(self.drive.pa[53], 0)
        self.assertEqual(self.drive.force, [0] * 5)

    def test_zero_check_has_no_nonzero_target_and_restores_configuration(self):
        result = self.run_action(None)
        self.assertEqual(result['status'], 'position_zero_and_stop_verified', result)
        self.assertEqual(self.drive.edges, [0])
        self.assertFalse(result['motion_trigger_attempted'])
        self.assert_stopped(result)
        self.assertEqual(self.drive.pa, self.original_pa)
        self.assertEqual(self.drive.pr, self.original_pr)

    def test_both_directions_reach_and_retain_motor_target_with_factory_limits(self):
        for direction in (-1, 1):
            self.setUp()
            result = self.run_action(direction * 2500)
            self.assertEqual(result['status'], 'position_target_and_stop_verified', result)
            self.assertTrue(result['motor_target_retained_after_disable'])
            self.assertEqual(result['settled_encoder_delta_counts'], direction * 32768)
            self.assertIsNone(result['table_target_reached'])
            self.assertEqual(self.drive.edges, [0, direction * 2500])
            self.assertFalse(any(address in (5, 6, 9, 11, 23, 34, 35, 50, 60) for address, _ in self.drive.writes))
            self.assert_stopped(result)
            self.assertEqual(self.drive.pa, self.original_pa)
            self.assertEqual(self.drive.pr, self.original_pr)

    def test_unconfirmed_site_and_wrong_baseline_never_write(self):
        with self.assertRaises(ValueError):
            run_position_action(self.drive, self.log, RelativePositionPlan(2500))
        self.drive.pa[23] = 6
        result = self.run_action()
        self.assertEqual(result['status'], 'position_failed')
        self.assertEqual(self.drive.writes, [])

    def test_lost_nonzero_trigger_ack_never_retries_and_records_residual_target(self):
        def lose_ack(address, value):
            if address == PR_TRIGGER and value == 8 and self.drive.pr[3]:
                raise RuntimeError('trigger ACK lost after device accepted command')
        self.drive.on_write = lose_ack
        result = self.run_action()
        self.assertEqual(self.drive.edges, [0, 2500])
        self.assertEqual(result['status'], 'position_failed')
        self.assertTrue(result['requires_position_recovery'])
        self.assertEqual(result['execution_diagnostics']['code'], 'feedback_unavailable')
        self.assert_stopped(result)

    def test_acknowledged_but_unexecuted_trigger_retains_timeout_sample(self):
        def ignore_nonzero(address, value):
            if address == PR_TRIGGER and value == 8 and self.drive.pr[3]:
                self.drive.command = 0
        self.drive.on_write = ignore_nonzero
        result = self.run_action(100)
        diagnostics = result['execution_diagnostics']
        self.assertEqual(result['status'], 'position_failed')
        self.assertEqual(diagnostics['code'], 'no_command_progress_observed')
        self.assertEqual(diagnostics['command_delta_range_counts'], [0, 0])
        self.assertEqual(diagnostics['observed_speed_range_motor_rpm'], [0, 0])
        self.assertEqual(diagnostics['observed_alarm_codes'], [0])
        self.assertIn('超时', result['motion_samples'][-1]['observation_error'])
        self.assertGreater(result['motion_samples'][-1]['elapsed_s'], 5.)
        self.assertFalse(diagnostics['automatic_retry_allowed'])
        self.assertEqual(self.drive.edges, [0, 100])
        self.assert_stopped(result)

    def test_failing_alarm_and_speed_frame_is_saved_and_published(self):
        for fault in ('alarm', 'speed_rpm'):
            self.setUp()
            def inject(sample):
                if self.drive.command and self.drive.pa[53]:
                    sample[fault] = 1 if fault == 'alarm' else 121
            self.drive.on_monitor = inject
            published = []
            result = self.run_action(100, lambda sample, phase: published.append((sample, phase)))
            failed = result['motion_samples'][-1]
            self.assertIn('observation_error', failed)
            self.assertEqual(failed[fault], 1 if fault == 'alarm' else 121)
            self.assertIn((failed, 'position_moving'), published)
            self.assertFalse(result['motor_target_reached'])
            self.assertEqual(result['execution_diagnostics']['code'], 'target_not_verified')
            self.assert_stopped(result)

    def test_arrival_summary_does_not_hide_failed_stop(self):
        def break_stop(sample, phase):
            if phase == 'position_moving' and sample.get('motor_target_reached'):
                self.drive.stop_ignored = True
        result = self.run_action(100, break_stop)
        self.assertTrue(result['motor_target_reached'])
        self.assertEqual(result['execution_diagnostics']['code'], 'target_observed')
        self.assertFalse(result['execution_diagnostics']['stop_confirmed'])
        self.assertEqual(result['status'], 'stop_unverified_use_physical_emergency_stop')

    def test_cancel_after_target_preparation_prevents_nonzero_enable_and_trigger(self):
        self.drive.on_write = lambda address, value: self.cancel.set() if address == PR_PULSES and value else None
        result = self.run_action()
        self.assertEqual(result['status'], 'position_cancelled')
        self.assertEqual(self.drive.edges, [0])
        self.assertEqual(self.drive.writes.count((53, 1)), 1)
        self.assert_stopped(result)

    def test_alarm_and_speed_failure_stop_without_clearing_fault(self):
        def alarm_on_move(sample):
            if self.drive.command:
                self.drive.alarm = 1
                sample['alarm'] = 1
        self.drive.on_monitor = alarm_on_move
        result = self.run_action()
        self.assertEqual(result['status'], 'position_stopped_configuration_unverified')
        self.assert_stopped(result)
        self.assertEqual(self.drive.alarm, 1)
        self.assertFalse(any(address in (60, 0x10f) for address, _ in self.drive.writes))

    def test_encoder_rollback_after_disable_invalidates_success(self):
        self.drive.rollback_on_disable = 300
        result = self.run_action()
        self.assertTrue(result['motor_target_reached'])
        self.assertFalse(result['motor_target_retained_after_disable'])
        self.assertEqual(result['status'], 'position_target_lost_after_disable')
        self.assert_stopped(result)

    def test_observer_failure_and_failed_disable_are_reported_separately(self):
        def fail_observer(sample, phase):
            if phase == 'position_moving':
                raise RuntimeError('display queue unavailable')
        result = self.run_action(callback=fail_observer)
        self.assertEqual(result['status'], 'position_failed')
        self.assert_stopped(result)
        self.setUp()
        def break_stop(address, value):
            if address == PR_TRIGGER and value == 8 and self.drive.pr[3]:
                self.drive.stop_ignored = True
        self.drive.on_write = break_stop
        result = self.run_action()
        self.assertEqual(result['status'], 'stop_unverified_use_physical_emergency_stop')
        self.assertFalse(result.get('configuration_restored', False))
        self.assertGreaterEqual(self.drive.writes.count((53, 0)), 3)

    def test_wire_adapter_rejects_limit_tuning_and_motion_configuration_while_enabled(self):
        drive = PositionDrive(Mock(), self.log)
        drive.exchange = Mock()
        for address, value in ((23, 5000), (34, 70), (5, 150), (60, 1), (PR_PULSES, 10001)):
            with self.assertRaises(ValueError):
                drive.write(address, value)
        drive.monitor = Mock(return_value=dict(outputs=30, speed_rpm=0, mode=0, inputs=0, alarm=0))
        drive.read = Mock(return_value=[1])
        with self.assertRaises(RuntimeError):
            drive.write(PR_PULSES, 2500)
        drive.exchange.assert_not_called()

    def test_restore_state_change_causes_another_stop_instead_of_reusing_old_stop(self):
        def changed_during_restore(address, value):
            if address == 14 and value == 0 and self.drive.command:
                self.drive.pa[53] = 1
        self.drive.on_write = changed_during_restore
        result = self.run_action()
        self.assertEqual(result['status'], 'position_stopped_configuration_unverified')
        self.assertTrue(result['recovery_stop']['confirmed'])
        self.assertEqual(self.drive.pa[53], 0)


if __name__ == '__main__':
    unittest.main()

"""Check Pr configuration ordering and failure cleanup with no hardware access."""
import threading
import unittest
from unittest.mock import patch

import p100s_pr_stage as pr
from test_p100s_internal_speed import Drive
from test_p100s_jog import Clock, Log


class PositionDrive(Drive):
    def __init__(self):
        super().__init__()
        self.reg.update(pr.BASELINE)
        self.reg.update({6: 150, 9: 80, 11: 10000, 14: 0, 15: 0, 18: 0, 62: 4})
        self.reg.update({0x200 + i: v for i, v in enumerate([0, 1] + [0, 0, 1000] * 8)})
        self.reg.update({0x114 + i: v for i, v in enumerate([18, 3, 5, 8, 18])})
        self.mode = 1
        self.drop_trigger_ack = False

    def monitor(self):
        return {'speed_rpm': 0, 'mode': self.mode, 'alarm': 0, 'inputs': 0,
                'outputs': 26 if self.reg[53] else 18, 'encoder_words': [65535, 1], 'raw': [0] * 21}

    def write(self, address, value):
        super().write(address, value)
        if (address, value) == (pr.PR_FORCE, 8) and self.drop_trigger_ack:
            raise RuntimeError('Injected trigger ACK loss')


class PositionTests(unittest.TestCase):
    def setUp(self):
        self.drive = PositionDrive()
        self.log = Log()
        self.log.error = None

    def test_short_lag_guard_detects_no_progress_and_allows_catchup(self):
        def row(t, command, encoder):
            error_word = (command - encoder) & 0xffffffff
            raw = [0] * 21
            raw[5:7] = [error_word & 0xffff, error_word >> 16]
            return {'elapsed_s': t, 'command_delta_counts': command, 'encoder_delta': encoder, 'raw': raw}

        advancing = [row(.31, -1100, -15), row(.40, -1900, -18), row(.50, -2400, -20)]
        self.assertIn('nearly stationary', pr.short_pr_lag_stop(advancing, -1, 2516))
        self.assertIsNone(pr.short_pr_lag_stop(advancing[:2], -1, 2516))
        catching_up = [row(.50, -2516, -50), row(1.06, -2516, -410),
                       row(1.16, -2516, -500), row(1.25, -2516, -1700)]
        self.assertIsNone(pr.short_pr_lag_stop(catching_up, -1, 2516))
        still_lagging = [*catching_up[:3], row(1.25, -2516, -800)]
        self.assertIn('command finished', pr.short_pr_lag_stop(still_lagging, -1, 2516))

    def test_stage_prepares_registers_before_mode_and_does_not_trigger(self):
        report = {}
        pr.apply_profile(self.drive, self.log, report)
        self.assertEqual(self.drive.writes, list(pr.PROFILE.items()))
        self.assertEqual(report['after']['monitor']['mode'], 1)
        pr.apply_profile(self.drive, self.log, {}, restoring=True)
        self.assertEqual({a: self.drive.read(a)[0] for a in pr.ORIGINAL}, pr.ORIGINAL)

    def test_position_complete_output_is_allowed_only_while_disabled_in_position_mode(self):
        self.assertTrue(pr.has_disabled_outputs({'mode': 0, 'outputs': 22}))
        self.assertFalse(pr.has_disabled_outputs({'mode': 1, 'outputs': 22}))
        self.assertFalse(pr.has_disabled_outputs({'mode': 0, 'outputs': 30}))

    def test_nonzero_path_is_rejected_before_enable(self):
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg[0x206] = 1
        self.drive.writes.clear()
        with self.assertRaisesRegex(RuntimeError, 'Unexpected Pr'):
            pr.check_zero_trigger(self.drive, self.log, {})
        self.assertEqual(self.drive.writes, [])

    def test_short_step_cleanup_accepts_verified_temporary_integral(self):
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: 300, 9: 40, pr.PR_STEP: (-pr.SHORTER_STEP_PULSES) & 0xffff})
        self.drive.writes.clear()
        with patch.object(pr, 'time', Clock()):
            pr.clear_faulted_target(self.drive, self.log, {})
        self.assertEqual(self.drive.writes, [(pr.PR_STEP, 0)])

    def test_192_pulse_slow_integral_cleans_up_after_trigger_ack_loss(self):
        self.drive.reg.update({21: 4, 23: 6, 34: 14, 35: 65522})
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: 450, 9: 40})
        self.drive.drop_trigger_ack = True
        write = self.drive.write
        self.drive.write = lambda address, value: write(address, value & 0xffff if address == pr.PR_STEP else value)
        report = {}
        with patch.object(pr, 'time', Clock()), self.assertRaisesRegex(RuntimeError, 'Injected trigger ACK loss'):
            pr.check_finite_step(self.drive, self.log, report, -1, torque_limits={34: 14, 35: 65522},
                                 small_step=True, small_step_pulses=192, position_gain=40, speed_integral_ms=450)
        self.assertTrue(report['trigger_sent'])
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])
        self.assertFalse(any(a in (23, 34, 35) for a, _ in self.drive.writes))

    def test_indexed_approach_clears_custom_displacement_after_trigger_ack_loss(self):
        self.drive.reg.update({21: 4, 23: 6, 34: 14, 35: 65522})
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: 300, 9: 40, pr.POSITION_FILTER: pr.TEST_POSITION_FILTER})
        self.drive.drop_trigger_ack = True
        report = {}
        with patch.object(pr, 'time', Clock()), self.assertRaisesRegex(RuntimeError, 'Injected trigger ACK loss'):
            pr.check_finite_step(self.drive, self.log, report, 1, torque_limits={34: 14, 35: 65522},
                                 small_step=True, position_gain=40, speed_integral_ms=300,
                                 compare_position_filter=True, index_target=131071 + 3240)
        self.assertEqual(report['step_pulses'], 247)
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])
        self.assertEqual(self.drive.indexed_step, 0)

    def test_indexed_test_rejects_wrong_origin_before_writing(self):
        self.drive.reg.update({21: 4, 23: 6, 34: 14, 35: 65522})
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: 300, 9: 40, pr.POSITION_FILTER: pr.TEST_POSITION_FILTER})
        self.drive.writes.clear()
        with self.assertRaisesRegex(RuntimeError, 'outside the requested start window'):
            pr.check_finite_step(self.drive, self.log, {}, -1, torque_limits={34: 14, 35: 65522},
                                 small_step=True, small_step_pulses=192, position_gain=40, speed_integral_ms=300,
                                 compare_position_filter=True, expected_origin=131071 - 97)
        self.assertEqual(self.drive.writes, [])

    def test_baseline_filter_forward_index_requires_192_and_cleans_up_lost_trigger(self):
        self.drive.reg.update({21: 4, 23: 6, 34: 14, 35: 65522})
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: 300, 9: 40, pr.POSITION_FILTER: pr.BASE_POSITION_FILTER})
        self.drive.writes.clear()
        options = dict(torque_limits=pr.SHORT_TORQUE_LIMITS, small_step=True, position_gain=40,
                       speed_integral_ms=300, compare_position_filter=True, trace_stop=True,
                       position_filter_word=pr.BASE_POSITION_FILTER)
        with self.assertRaisesRegex(ValueError, 'Intermediate filter'):
            pr.check_finite_step(self.drive, self.log, {}, 1, index_target=131071 + 3355, **options)
        self.assertEqual(self.drive.writes, [])
        self.drive.drop_trigger_ack = True
        report = {}
        with patch.object(pr, 'time', Clock()), self.assertRaisesRegex(RuntimeError, 'Injected trigger ACK loss'):
            pr.check_finite_step(self.drive, self.log, report, 1, index_target=131071 + 2517, **options)
        self.assertEqual(report['step_pulses'], 192)
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])
        self.assertFalse(any(a in (pr.POSITION_FILTER, 23, 34, 35) for a, _ in self.drive.writes))

    def test_baseline_filter_forward_index_stops_when_command_has_already_flattened(self):
        self.drive.reg.update({21: 4, 23: 6, 34: 14, 35: 65522})
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: 300, 9: 40, pr.POSITION_FILTER: pr.BASE_POSITION_FILTER})
        base_monitor, write = self.drive.monitor, self.drive.write
        clock = Clock()
        triggered = False

        def simulate_write(address, value):
            nonlocal triggered
            write(address, value)
            if (address, value) == (pr.PR_FORCE, 8):
                triggered = True

        def simulate_monitor():
            clock.sleep(.10)
            sample = base_monitor()
            if triggered and self.drive.reg[53]:
                sample['raw'][3] = sample['raw'][5] = 1600
            return sample

        self.drive.write, self.drive.monitor = simulate_write, simulate_monitor
        report = {}
        with patch.object(pr, 'time', clock), self.assertRaisesRegex(RuntimeError, 'nearly stationary'):
            pr.check_finite_step(self.drive, self.log, report, 1, torque_limits=pr.SHORT_TORQUE_LIMITS,
                                 small_step=True, position_gain=40, speed_integral_ms=300,
                                 compare_position_filter=True, trace_stop=True, index_target=131071 + 2517,
                                 position_filter_word=pr.BASE_POSITION_FILTER)
        self.assertEqual(len(report['samples']), 3)
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])

    def test_gain_50_reverse_step_clears_target_after_trigger_ack_loss(self):
        self.drive.reg.update({21: 4, 23: 6, 34: 14, 35: 65522})
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: 300, 9: 50, pr.POSITION_FILTER: pr.TEST_POSITION_FILTER})
        self.drive.drop_trigger_ack = True
        write = self.drive.write
        self.drive.write = lambda a, v: write(a, v & 0xffff if a == pr.PR_STEP else v)
        report = {}
        with patch.object(pr, 'time', Clock()), self.assertRaisesRegex(RuntimeError, 'Injected trigger ACK loss'):
            pr.check_finite_step(self.drive, self.log, report, -1, torque_limits={34: 14, 35: 65522},
                                 small_step=True, small_step_pulses=192, position_gain=50, speed_integral_ms=300,
                                 compare_position_filter=True, expected_origin=131071)
        self.assertEqual(report['trigger_origin_count'], 131071)
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])
        self.assertFalse(report['after']['monitor']['outputs'] & 8)

    def test_speed_gain_350_checks_origin_and_clears_target_after_trigger_ack_loss(self):
        self.drive.reg.update({21: 4, 23: 6, 34: 14, 35: 65522})
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({5: 350, 6: 300, 9: 40, pr.POSITION_FILTER: pr.TEST_POSITION_FILTER})
        self.drive.writes.clear()
        options = dict(torque_limits={34: 14, 35: 65522}, small_step=True, small_step_pulses=192,
                       position_gain=40, speed_gain=350, speed_integral_ms=300, compare_position_filter=True)
        with self.assertRaisesRegex(RuntimeError, 'outside the requested start window'):
            pr.check_finite_step(self.drive, self.log, {}, -1, **options, expected_origin=131071 - 211)
        self.assertEqual(self.drive.writes, [])
        self.drive.drop_trigger_ack = True
        write = self.drive.write
        self.drive.write = lambda a, v: write(a, v & 0xffff if a == pr.PR_STEP else v)
        report = {}
        with patch.object(pr, 'time', Clock()), self.assertRaisesRegex(RuntimeError, 'Injected trigger ACK loss'):
            pr.check_finite_step(self.drive, self.log, report, -1, **options, expected_origin=131071)
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])
        self.assertFalse(report['after']['monitor']['outputs'] & 8)

    def test_startup_comparison_stops_at_its_deadline_under_the_normal_guard(self):
        self.drive.reg.update({21: 4, 23: 6, 34: 14, 35: 65522})
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: 150, 9: 40, pr.POSITION_FILTER: pr.TEST_POSITION_FILTER})
        write, monitor = self.drive.write, self.drive.monitor
        self.drive.write = lambda address, value: write(address, value & 0xffff if address == pr.PR_STEP else value)
        clock = Clock()
        frames = iter((-1150, -1920, -2460))
        motion_count = 0

        def read_feedback():
            nonlocal motion_count
            row = monitor()
            if self.drive.reg[53] and (pr.PR_FORCE, 8) in self.drive.writes:
                clock.sleep(.312 if motion_count == 0 else .094)
                motion_count += 1
                row['raw'][3] = next(frames, -2516) & 0xffff
                row['encoder_words'][0] -= 3 * motion_count
            return row

        self.drive.monitor = read_feedback
        report = {}
        with patch.object(pr, 'time', clock):
            pr.check_finite_step(self.drive, self.log, report, -1, torque_limits={34: 14, 35: 65522},
                                 small_step=True, small_step_pulses=192, position_gain=40, speed_integral_ms=150,
                                 compare_position_filter=True, startup_compare=True, expected_origin=131071)
        self.assertEqual(report['status'], 'pr_startup_observation_complete')
        self.assertGreaterEqual(report['diagnostic_end_s'], .95)
        self.assertLess(report['diagnostic_end_s'], 1.05)
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])

    def test_filtered_192_pulse_step_stops_on_unfiltered_command_readback(self):
        self.drive.reg.update({21: 4, 23: 6, 34: 14, 35: 65522})
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: 300, 9: 40, pr.POSITION_FILTER: pr.TEST_POSITION_FILTER})
        clock = Clock()
        write, monitor = self.drive.write, self.drive.monitor
        self.drive.write = lambda address, value: write(address, value & 0xffff if address == pr.PR_STEP else value)

        def read_feedback():
            row = monitor()
            if self.drive.reg[53] and (pr.PR_FORCE, 8) in self.drive.writes:
                clock.sleep(.312)
                row['raw'][3] = (-1619) & 0xffff
            return row

        self.drive.monitor = read_feedback
        report = {}
        with patch.object(pr, 'time', clock), self.assertRaisesRegex(RuntimeError, 'required slower ramp'):
            pr.check_finite_step(self.drive, self.log, report, -1, torque_limits={34: 14, 35: 65522},
                                 small_step=True, small_step_pulses=192, position_gain=40, speed_integral_ms=300,
                                 compare_position_filter=True)
        self.assertEqual(len(report['samples']), 1)
        self.assertEqual(report['short_ramp_readback'], [])
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])

    def test_intermediate_integral_samples_immediately_after_lag_stop(self):
        self.check_integral_stop_feedback(pr.INTERMEDIATE_SHORT_INTEGRAL)

    def test_baseline_integral_samples_immediately_after_lag_stop(self):
        self.check_integral_stop_feedback(150)

    def test_reverse_torque_comparison_retains_lag_guard_and_stop_feedback(self):
        self.check_integral_stop_feedback(150, pr.REVERSE_TORQUE_COMPARISON)

    def test_intermediate_integral_with_reverse_torque_comparison_retains_stop_protection(self):
        self.check_integral_stop_feedback(pr.INTERMEDIATE_SHORT_INTEGRAL, pr.REVERSE_TORQUE_COMPARISON)

    def test_three_rpm_reverse_comparison_retains_lag_guard_and_clears_target(self):
        self.check_integral_stop_feedback(150, pr.REVERSE_TORQUE_COMPARISON, pr_speed=3)

    def test_intermediate_filter_retains_lag_guard_and_stop_feedback(self):
        self.check_integral_stop_feedback(300, position_filter_word=pr.INTERMEDIATE_POSITION_FILTER)

    def test_64_pulse_probe_retains_lag_guard_and_clears_target(self):
        self.check_integral_stop_feedback(150, pulses=pr.PROBE_STEP_PULSES)

    def test_speed_feedback_filter_retains_lag_guard_and_clears_target(self):
        self.check_integral_stop_feedback(150, speed_feedback_filter=pr.TEST_SPEED_FEEDBACK_FILTER)

    def test_position_feedforward_retains_lag_guard_and_clears_target(self):
        self.check_integral_stop_feedback(150, feedforward_gain=pr.TEST_FEEDFORWARD_GAIN)

    def test_exponential_filter_retains_lag_guard_and_clears_target(self):
        self.check_integral_stop_feedback(150, position_filter_type=pr.EXPONENTIAL_POSITION_FILTER)

    def test_acceleration_comparison_retains_lag_guard_and_clears_target(self):
        self.check_integral_stop_feedback(150, acceleration_ms=pr.TEST_ACCELERATION_MS)

    def test_lower_position_gain_retains_lag_guard_and_clears_target(self):
        self.check_integral_stop_feedback(150, position_gain=pr.LOW_FILTERED_POSITION_GAIN)

    def test_fast_stop_encoder_read_retries_disable_before_full_feedback(self):
        self.check_integral_stop_feedback(150, fast_stop_outputs=26)

    def check_integral_stop_feedback(self, integral, torque_limits=None, pr_speed=4,
                                     position_filter_word=pr.TEST_POSITION_FILTER, pulses=192,
                                     speed_feedback_filter=pr.BASE_SPEED_FEEDBACK_FILTER, feedforward_gain=0,
                                     position_filter_type=0, acceleration_ms=pr.BASE_ACCELERATION_MS, fast_stop_outputs=18,
                                     position_gain=40):
        torque_limits = pr.SHORT_TORQUE_LIMITS if torque_limits is None else torque_limits
        self.drive.reg.update({21: 4, 23: 6, **torque_limits})
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: integral, 8: speed_feedback_filter, 9: position_gain, 40: acceleration_ms,
                               pr.POSITION_FILTER: position_filter_word,
                               pr.PR_SPEED: pr_speed, 101: feedforward_gain, 102: pr.BASE_FEEDFORWARD_FILTER,
                               pr.POSITION_FILTER_TYPE: position_filter_type})
        write, monitor, read = self.drive.write, self.drive.monitor, self.drive.read
        self.drive.write = lambda address, value: write(address, value & 0xffff if address == pr.PR_STEP else value)
        clock = Clock()
        ramp_values = (-820, -1380, -1980) if pr_speed == 3 else (-1150, -1920, -2460)
        if position_filter_word == pr.INTERMEDIATE_POSITION_FILTER:
            ramp_values = (-1300, -2090, -2500)
        if pulses == pr.PROBE_STEP_PULSES:
            ramp_values = (-600, -830, -838)
        ramp = iter(ramp_values)
        target = pulses * 131072 // 10000
        motion_count = 0
        early_count = 0

        def read_registers(address, count=1):
            if (address, count) == (0x100d, 4):
                self.assertEqual(self.drive.writes[-1], (53, 0))
                clock.sleep(.055)
                return [65533, 1, 0, fast_stop_outputs]
            return read(address, count)

        self.drive.read = read_registers

        def read_feedback():
            nonlocal motion_count, early_count
            row = monitor()
            if self.drive.reg[53] and (pr.PR_FORCE, 8) in self.drive.writes:
                clock.sleep(.312 if motion_count == 0 else .094)
                motion_count += 1
                command = next(ramp, -target)
                row['raw'][3] = command & 0xffff
                row['encoder_words'][0] -= 5 * motion_count
                error = (command + 5 * motion_count) & 0xffffffff
                row['raw'][5:7] = [error & 0xffff, error >> 16]
            elif self.drive.writes[-1] == (53, 0):
                clock.sleep(.094)
                early_count += 1
                row['encoder_words'][0] -= early_count
            return row

        self.drive.monitor = read_feedback
        report = {}
        phases = []
        with patch.object(pr, 'time', clock), self.assertRaisesRegex(RuntimeError, 'after the command finished'):
            pr.check_finite_step(self.drive, self.log, report, -1, torque_limits=torque_limits,
                                 small_step=True, small_step_pulses=pulses, position_gain=position_gain,
                                 speed_integral_ms=integral, pr_speed=pr_speed, compare_position_filter=True,
                                 expected_origin=131071, settle_hold_s=.6, trace_stop=True,
                                 position_filter_word=position_filter_word,
                                 speed_feedback_filter=speed_feedback_filter,
                                 feedforward_gain=feedforward_gain, position_filter_type=position_filter_type,
                                 acceleration_ms=acceleration_ms,
                                 on_sample=lambda row, phase: phases.append(phase))
        feedback = report['early_stop_feedback']
        self.assertEqual(feedback['encoder_first']['encoder_delta'], -2)
        self.assertAlmostEqual(feedback['encoder_first']['seconds_after_disable_request'], .055)
        rows = feedback['samples']
        if fast_stop_outputs & 8:
            self.assertEqual(rows, [])
            self.assertTrue(feedback['disable_retried'])
            self.assertEqual(self.drive.writes[-4:], [(53, 0), (53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])
            return
        self.assertEqual([row['encoder_delta'] for row in rows], list(range(-1, -8, -1)))
        self.assertAlmostEqual(rows[0]['seconds_after_disable_request'], .149)
        self.assertEqual(phases[-8:], ['pr_stopping'] * 7 + ['pr_stopped'])
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])

    def test_position_filter_change_after_enable_blocks_trigger_and_clears_target(self):
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: 300, 9: 40, 34: 14, 35: 65522,
                               pr.POSITION_FILTER: pr.TEST_POSITION_FILTER})
        self.drive.writes.clear()
        original_write = self.drive.write

        def write(address, value):
            original_write(address, value)
            if (address, value) == (53, 1):
                self.drive.reg[pr.POSITION_FILTER] = pr.BASE_POSITION_FILTER

        self.drive.write = write
        with patch.object(pr, 'time', Clock()), self.assertRaisesRegex(RuntimeError, 'Position filter changed'):
            pr.check_finite_step(self.drive, self.log, {}, 1, torque_limits={34: 14, 35: 65522},
                                 small_step=True, position_gain=40, speed_integral_ms=300,
                                 compare_position_filter=True)
        self.assertNotIn((pr.PR_FORCE, 8), self.drive.writes)
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])

    def test_low_filtered_gain_requires_filter_and_can_clear_its_short_target(self):
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: 300, 9: pr.LOW_FILTERED_POSITION_GAIN})
        self.drive.writes.clear()
        with self.assertRaisesRegex(ValueError, 'requires the position filter'):
            pr.check_finite_step(self.drive, self.log, {}, 1, small_step=True,
                                 position_gain=pr.LOW_FILTERED_POSITION_GAIN, speed_integral_ms=300)
        self.assertEqual(self.drive.writes, [])
        self.drive.reg[pr.PR_STEP] = pr.SMALL_STEP_PULSES
        with patch.object(pr, 'time', Clock()):
            pr.clear_faulted_target(self.drive, self.log, {})
        self.assertEqual(self.drive.writes, [(pr.PR_STEP, 0)])

    def test_speed_gain_change_after_enable_blocks_trigger_and_clears_target(self):
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({5: pr.LOW_FILTERED_SPEED_GAIN, 6: 300, 9: 40, 34: 14, 35: 65522,
                               pr.POSITION_FILTER: pr.TEST_POSITION_FILTER})
        self.drive.writes.clear()
        original_read = self.drive.read

        def read(address, count=1):
            if address == 5 and self.drive.reg[53]:
                return [300]
            return original_read(address, count)

        self.drive.read = read
        with patch.object(pr, 'time', Clock()), self.assertRaisesRegex(RuntimeError, 'Speed gain changed'):
            pr.check_finite_step(self.drive, self.log, {}, 1, torque_limits={34: 14, 35: 65522},
                                 small_step=True, position_gain=40, speed_integral_ms=300,
                                 compare_position_filter=True, speed_gain=pr.LOW_FILTERED_SPEED_GAIN)
        self.assertNotIn((pr.PR_FORCE, 8), self.drive.writes)
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])

    def test_residual_position_error_blocks_enable_even_with_zero_presets(self):
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.writes.clear()
        monitor = self.drive.monitor

        def stale_target():
            sample = monitor()
            sample['raw'][5] = 8674
            return sample

        self.drive.monitor = stale_target
        with self.assertRaisesRegex(RuntimeError, 'Residual position error'):
            pr.check_finite_step(self.drive, self.log, {}, direction=1)
        self.assertEqual(self.drive.writes, [])

    def test_lost_trigger_ack_still_clears_trigger_and_enable(self):
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.drop_trigger_ack = True
        report = {}
        with patch.object(pr, 'time', Clock()), self.assertRaisesRegex(RuntimeError, 'ACK loss'):
            pr.check_zero_trigger(self.drive, self.log, report)
        self.assertEqual(self.drive.writes[-2:], [(53, 0), (pr.PR_FORCE, 0)])
        self.assertEqual(report['after']['forced_inputs'], [0] * 5)
        self.assertEqual(report['after']['pa'][53], 0)

    def test_soft_restart_sends_one_request_and_checks_running_mode_after_lost_ack(self):
        pr.apply_profile(self.drive, self.log, {})
        frames = []

        def restart(request):
            frames.append(request)
            self.drive.mode = 0
            raise RuntimeError('Injected reset ACK loss')

        self.drive.exchange = restart
        report = {}
        with patch.object(pr, 'time', Clock()):
            pr.soft_restart(self.drive, self.log, report)
        self.assertEqual([frame[:6].hex() for frame in frames], ['0106003c0001'])
        self.assertEqual(report['status'], 'position_mode_verified_after_soft_restart')
        self.assertEqual(report['after']['pa'][53], 0)

    def test_finite_pr_requires_displacement_and_clears_trigger_enable_and_target(self):
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        clock = Clock()
        base_monitor = self.drive.monitor
        motion = iter(range(820, 16384, 820))
        triggered = False
        write = self.drive.write

        def simulate_write(address, value):
            nonlocal triggered
            write(address, value)
            if (address, value) == (pr.PR_FORCE, 8):
                triggered = True

        def simulate_monitor():
            clock.sleep(.1)
            sample = base_monitor()
            if triggered:
                delta = next(motion, 16384)
                sample.update(encoder_words=[(65535 + delta) & 0xffff, 0], speed_rpm=4 if delta < 16384 else 0)
                sample['raw'][3] = delta
            return sample

        self.drive.write = simulate_write
        self.drive.monitor = simulate_monitor
        report = {}
        with patch.object(pr, 'time', clock):
            pr.check_finite_step(self.drive, self.log, report, direction=1)
        self.assertEqual(report['status'], 'finite_displacement_verified_in_motor_feedback')
        self.assertEqual(report['samples'][-1]['encoder_delta'], 16384)
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])
        self.assertEqual(self.drive.read(pr.PR_STEP), [0])
        self.assertEqual(self.drive.read(pr.PR_FORCE), [0])
        self.assertEqual(self.drive.read(53), [0])

    def test_protected_reverse_waits_for_coin_and_rechecks_from_trigger_origin(self):
        self.drive.reg.update({21: 4, 23: 6, 34: 14, 35: 65522})
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({6: 300, 9: 40, pr.POSITION_FILTER: pr.TEST_POSITION_FILTER})
        clock = Clock()
        base_monitor, write = self.drive.monitor, self.drive.write
        triggered, motion_frames = False, 0
        trigger_origin = 131071 - 16
        offsets = (-20, -30, -200, -600, -1000, -1400, -1800, -2200, -2516)
        commands = (-1165, -1935, -2466, -2516)

        def simulate_write(address, value):
            nonlocal triggered
            write(address, value & 0xffff if address == pr.PR_STEP else value)
            if (address, value) == (pr.PR_FORCE, 8):
                triggered = True

        def simulate_monitor():
            nonlocal motion_frames
            sample = base_monitor()
            if self.drive.reg[53]:
                count = trigger_origin
                if triggered:
                    i = motion_frames
                    clock.sleep(.312 if i == 0 else .094)
                    count += offsets[min(i, len(offsets)-1)]
                    sample['raw'][3] = commands[min(i, len(commands)-1)] & 0xffff
                    if i >= 12:
                        sample['outputs'] |= pr.COIN_OUTPUT
                    motion_frames += 1
                sample['encoder_words'] = [count & 0xffff, count >> 16]
            elif triggered:
                count = trigger_origin - 2255
                sample['encoder_words'] = [count & 0xffff, count >> 16]
            return sample

        self.drive.write, self.drive.monitor = simulate_write, simulate_monitor
        report = {}
        with patch.object(pr, 'time', clock), self.assertRaisesRegex(RuntimeError, 'left the target window'):
            pr.check_finite_step(self.drive, self.log, report, -1, torque_limits={34: 14, 35: 65522},
                                 small_step=True, small_step_pulses=192, position_gain=40,
                                 speed_integral_ms=300, compare_position_filter=True, settle_hold_s=.6)
        self.assertEqual(motion_frames, 20)  # COIN, followed by the complete dwell window.
        self.assertGreaterEqual(report['settled_hold']['elapsed_s'], .6)
        self.assertEqual(report['settled_hold']['encoder_span_counts'], 0)
        self.assertEqual(report['trigger_origin_count'], trigger_origin)
        self.assertEqual(report['stopped_encoder_delta'], -2255)
        self.assertEqual(report['disable_recoil_counts'], 261)
        self.assertEqual(report['status'], 'stopped_outside_motor_target')

    def test_faulted_target_clear_leaves_alarm_latched_and_uses_only_zero_target_write(self):
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg[pr.PR_STEP] = 1250
        self.drive.writes.clear()
        monitor = self.drive.monitor
        self.drive.monitor = lambda: {**monitor(), 'alarm': 1, 'outputs': 16}
        report = {}
        with patch.object(pr, 'time', Clock()):
            pr.clear_faulted_target(self.drive, self.log, report)
        self.assertEqual(self.drive.writes, [(pr.PR_STEP, 0)])
        self.assertEqual(report['after']['monitor']['alarm'], 1)

    def test_gain_and_torque_restore_refuses_fault_then_restores_known_profile(self):
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg.update({9: 40, 34: 14, 35: 65522})
        self.drive.writes.clear()
        monitor = self.drive.monitor
        self.drive.monitor = lambda: {**monitor(), 'alarm': 1, 'outputs': 16}
        with self.assertRaisesRegex(RuntimeError, 'Drive alarm 1'):
            pr.restore_torque_limits(self.drive, {})
        self.assertEqual(self.drive.writes, [])
        self.drive.monitor = monitor
        pr.restore_torque_limits(self.drive, {})
        self.assertEqual(self.drive.writes, [(9, 80), (34, 70), (35, 65236)])

    def test_command_jump_stops_before_encoder_motion_and_clears_target(self):
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.reg[pr.PR_SPEED] = 2
        clock = Clock()
        triggered = False
        original_write, original_monitor = self.drive.write, self.drive.monitor

        def write(address, value):
            nonlocal triggered
            original_write(address, value)
            if (address, value) == (pr.PR_FORCE, 8):
                triggered = True

        def monitor():
            clock.sleep(.1)
            sample = original_monitor()
            if triggered:
                sample['raw'][3] = 16384
            return sample

        self.drive.write, self.drive.monitor = write, monitor
        report = {}
        with patch.object(pr, 'time', clock), self.assertRaisesRegex(RuntimeError, 'command jumped'):
            pr.check_finite_step(self.drive, self.log, report, direction=1, pr_speed=2)
        self.assertEqual(len(report['samples']), 1)
        self.assertEqual(report['samples'][0]['encoder_delta'], 0)
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])

    def test_independent_monitor_cancels_and_disables_a_triggered_move(self):
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        cancelled = threading.Event()
        write = self.drive.write

        def abort_after_trigger(address, value):
            write(address, value)
            if (address, value) == (pr.PR_FORCE, 8):
                cancelled.set()

        self.drive.write = abort_after_trigger
        report = {}
        with patch.object(pr, 'time', Clock()), self.assertRaisesRegex(RuntimeError, 'optical monitor'):
            pr.check_finite_step(self.drive, self.log, report, 1, cancel_event=cancelled)
        self.assertTrue(report['trigger_sent'])
        self.assertEqual(self.drive.writes[-3:], [(53, 0), (pr.PR_FORCE, 0), (pr.PR_STEP, 0)])


if __name__ == '__main__':
    unittest.main()

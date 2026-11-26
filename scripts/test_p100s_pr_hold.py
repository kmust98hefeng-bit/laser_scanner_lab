"""Offline checks for HOLD sequencing and short release observation."""
import threading
import unittest
from unittest.mock import Mock

import p100s_pr_hold as hold
import p100s_pr_stage as pr
from test_p100s_jog import Log
from test_p100s_pr_stage import PositionDrive


class HoldTests(unittest.TestCase):
    def test_zero_hold_sets_and_clears_without_trigger(self):
        drive = PositionDrive()
        log = Log()
        log.error = None
        drive.reg.update({21: 4, 23: 6, 34: 14, 35: 65522})
        pr.apply_profile(drive, log, {})
        drive.mode = 0
        drive.reg.update({6: 300, 9: 40})
        drive.writes.clear()
        report = {}
        hold.check_zero_hold(drive, log, report, threading.Event())
        self.assertEqual(report['status'], 'zero_hold_readback_verified')
        self.assertEqual(drive.writes, [(53, 1), (pr.PR_FORCE, 4), (pr.PR_FORCE, 0), (53, 0), (pr.PR_FORCE, 0)])

    def test_release_requires_stationary_samples_and_detects_resume(self):
        drive = Mock()
        report = {}
        observation = hold.HoldObservation(report)
        rows = []

        def add(t, count, command, rpm=0):
            rows.append(dict(elapsed_s=t, encoder_delta=count, speed_rpm=0,
                             encoder_estimated_motor_rpm=rpm, command_delta_counts=command,
                             hold_phase=observation.phase))
            return observation.observe(drive, rows, 2516)

        for t, count, command in ((.312, -22, -1153), (.406, -33, -1920), (.59, -70, -2150),
                                  (.69, -72, -2150), (.79, -73, -2150)):
            self.assertFalse(add(t, count, command))
        self.assertEqual([c.args for c in drive.write.call_args_list], [(pr.PR_FORCE, 4), (pr.PR_FORCE, 0)])
        self.assertEqual(report['command_at_assert_counts'], -1920)
        self.assertTrue(add(.98, -102, -2182))
        self.assertTrue(report['resumed'])
        self.assertEqual(report['release_encoder_advance_counts'], 29)

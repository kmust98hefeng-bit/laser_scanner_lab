"""Exercise one-shot alarm clear and the no-motion preconditions."""
import unittest
from unittest.mock import patch

import p100s_alarm_recovery as recovery
import p100s_pr_stage as pr
from test_p100s_jog import Clock, Log
from test_p100s_pr_stage import PositionDrive


class AlarmRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.drive = PositionDrive()
        self.log = Log()
        self.log.error = None
        pr.apply_profile(self.drive, self.log, {})
        self.drive.mode = 0
        self.drive.writes.clear()
        self.alarm = 1
        self.frames = []
        monitor = self.drive.monitor
        self.drive.monitor = lambda: {**monitor(), 'alarm': self.alarm}

        def exchange(request):
            self.frames.append(request[:6].hex())
            self.alarm = 0
            raise RuntimeError('Injected clear ACK loss')

        self.drive.exchange = exchange

    def test_one_pulse_then_disabled_readback_even_on_lost_ack(self):
        report = {}
        with patch.object(recovery, 'time', Clock()):
            recovery.clear_overspeed(self.drive, self.log, report)
        self.assertEqual(self.frames, ['0106003d0001'])
        self.assertEqual(report['status'], 'overspeed_alarm_cleared_disabled')
        self.assertEqual(self.drive.read(53), [0])

    def test_other_alarm_and_pending_pr_target_refuse_to_clear(self):
        self.alarm = 2
        with self.assertRaisesRegex(RuntimeError, 'fault identity'):
            recovery.clear_overspeed(self.drive, self.log, {})
        self.alarm = 1
        self.drive.reg[pr.PR_STEP] = 1250
        with self.assertRaisesRegex(RuntimeError, 'Pr displacements zero'):
            recovery.clear_overspeed(self.drive, self.log, {})
        self.assertEqual(self.frames, [])


if __name__ == '__main__':
    unittest.main()

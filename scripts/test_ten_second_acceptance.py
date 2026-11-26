"""Offline tests for the specific 10-second proposal; no hardware."""
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch
import p100s_factory_timed_trial as trial
import p100s_internal_speed as speed
from p100s_ten_second_acceptance import prepare_ten_second_acceptance,run_ten_second_acceptance
from test_p100s_factory_timed_trial import Drive
from test_p100s_jog import Clock,Log

AUDIT=Path(__file__).resolve().parents[1]/'results/scans/20261114_191354_2c730e50_streaming_acceptance/report.json'


class Tests(unittest.TestCase):
    def test_ten_seconds_one_reference_original_limits_stop_restore(self):
        profile,plan=prepare_ten_second_acceptance(AUDIT,'Previously confirmed unchanged cup setup')
        clock=Clock();drive=Drive(clock,profile)
        with patch.object(trial,'time',clock),patch.object(speed,'time',clock):
            r=run_ten_second_acceptance(drive,Log(),profile,plan,Event(),None)
        self.assertEqual(r['status'],'motor_motion_and_stop_verified')
        self.assertAlmostEqual(r['motion_interval_until_stop_attempt_s'],10,places=2)
        self.assertLess(abs(r['settled_net_encoder_counts']),18*131072)
        self.assertEqual(drive.writes.count((24,-100)),1)
        self.assertEqual(drive.registers[53],0)
        self.assertFalse(any(a in (23,34,35) for a,_ in drive.writes))

    def test_failed_five_second_audit_rejected(self):
        data=json.loads(AUDIT.read_text());data['checks']['camera_complete']=False
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'failed.json';path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'Passed reverse five-second'):
                prepare_ten_second_acceptance(path,'Confirmed site')

    def test_changed_duration_cannot_expand_proposal(self):
        profile,plan=prepare_ten_second_acceptance(AUDIT,'Confirmed site')
        plan['duration_limit_s']=30
        drive=Drive(Clock(),profile)
        with self.assertRaisesRegex(ValueError,'proposal/evidence changed'):
            run_ten_second_acceptance(drive,Log(),profile,plan,Event(),None)
        self.assertFalse(drive.writes)


if __name__=='__main__':unittest.main()

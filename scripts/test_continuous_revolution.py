"""Offline safety-envelope and storage checks; never opens hardware."""
from copy import deepcopy
from threading import Event
import unittest
from unittest.mock import patch
import p100s_factory_timed_trial as trial
import p100s_internal_speed as speed
from p100s_continuous_revolution import prepare_revolution,run_revolution,require_long_motion_acceptance
from test_p100s_factory_timed_trial import Drive,GUARD
from test_p100s_jog import Clock,Log


class Tests(unittest.TestCase):
    def setUp(self):
        self.profile=trial.load_verified_trial(GUARD);self.clock=Clock()
        self.drive=Drive(self.clock,self.profile);self.cancel=Event()

    def run_motion(self,**extra):
        args={'direction':-1,'seconds':120,'max_counts':182*131072,
              'target_counts':180*131072,'cancel_event':self.cancel}
        args.update(extra)
        with patch.object(trial,'time',self.clock),patch.object(speed,'time',self.clock):
            return trial._run_reference_envelope(self.drive,Log(),self.profile,**args)

    def test_single_reference_until_target_then_disable_restore(self):
        r=self.run_motion()
        self.assertEqual(r['status'],'motor_motion_and_stop_verified')
        self.assertTrue(r['target_reached']);self.assertTrue(r['cleanup_stop']['confirmed'])
        self.assertGreater(abs(r['settled_net_encoder_counts']),180*131072)
        self.assertLess(abs(r['settled_net_encoder_counts']),182*131072)
        self.assertEqual(self.drive.writes.count((24,-100)),1)
        self.assertEqual(self.drive.registers[53],0)
        self.assertFalse(any(a in (23,34,35) for a,_ in self.drive.writes))

    def test_deadline_stops_incomplete_circle(self):
        r=self.run_motion(seconds=1)
        self.assertEqual(r['status'],'failed');self.assertIn('deadline',r['error'])
        self.assertTrue(r['cleanup_stop']['confirmed']);self.assertFalse(r['target_reached'])

    def test_overspeed_stops(self):
        self.drive.speed_override=-121
        r=self.run_motion();self.assertEqual(r['status'],'failed')
        self.assertTrue(r['cleanup_stop']['confirmed'])

    def test_lost_progress_stops_after_start(self):
        def callback(sample,phase):
            if phase=='moving' and sample['elapsed_s']>2:self.drive.speed_override=0
        r=self.run_motion(on_sample=callback)
        self.assertEqual(r['status'],'failed');self.assertIn('progress',r['error'])
        self.assertLess(r['motion_interval_until_stop_attempt_s'],4)

    def test_camera_failure_callback_stops(self):
        def callback(sample,phase):
            if phase=='moving' and sample['elapsed_s']>1:raise RuntimeError('camera failed')
        r=self.run_motion(on_sample=callback)
        self.assertEqual(r['status'],'failed');self.assertTrue(r['cleanup_stop']['confirmed'])

    def test_original_entry_cannot_run_long(self):
        with self.assertRaises(ValueError):
            trial.run_verified_trial(self.drive,Log(),self.profile,direction=-1,seconds=120,cancel_event=self.cancel)
        self.assertFalse(self.drive.writes)

    def test_modified_plan_rejected_without_writes(self):
        path=GUARD.parent.parent/'results/scans/20261114_190511_ec61a5e0_cup_time_alignment/report.json'
        profile,plan=prepare_revolution(path,'Current confirmed full-circle site')
        altered=deepcopy(plan);altered['maximum_seconds']=121
        with self.assertRaisesRegex(ValueError,'changed'):
            run_revolution(self.drive,Log(),profile,altered,self.cancel,None)
        self.assertFalse(self.drive.writes)

    def test_live_long_motion_remains_disabled_after_review_rejection(self):
        with self.assertRaisesRegex(RuntimeError,'live execution disabled'):
            require_long_motion_acceptance()
        self.assertFalse(self.drive.writes)


if __name__=='__main__':unittest.main()

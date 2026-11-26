"""Offline enable-at-zero, bounded reference, and lost-ACK cleanup tests."""
import unittest
import threading
from unittest.mock import patch
import p100s_internal_speed as s
from test_p100s_jog import Clock,Log

class Drive:
    def __init__(self):
        self.reg={4:1,21:10,22:5,23:10,24:100,53:0,71:1,72:96,73:0,0x100:1,0x101:2,0x102:3,0x103:4}
        self.writes=[];self.lose_ack=False;self.fail_stop=False;self.disabled_reference_seen=False
    def read(self,a,count=1):return [self.reg.get(a+i,0) for i in range(count)]
    def write(self,a,v):
        self.writes.append((a,v))
        if self.fail_stop and a==53 and v==0:raise RuntimeError('stop unavailable')
        if a==53 and v==1 and (self.reg[24]!=0 or self.reg[22]!=1):raise RuntimeError('Enabled nonzero reference')
        if a==24 and v==100 and (self.reg[53]!=0 or self.reg[22]!=5):raise RuntimeError('Unsafe restore')
        self.reg[a]=v
        if a==24 and v==5 and self.lose_ack:raise RuntimeError('reference applied but ACK lost')
    def monitor(self):
        speed=self.reg[24] if self.reg[53] and self.reg[22]==1 else 0
        return {'speed_rpm':speed,'speed_command_raw':speed,'alarm':0,'mode':1,'inputs':0}


class FactoryDrive(Drive):
    def __init__(self):
        super().__init__()
        self.reg.update({21: 100, 22: 1, 23: 5000, 24: 0, 34: 70, 35: 65236, 95: 17})
        self.phase = 125000

    def write_factory_reference(self, rpm):
        if self.reg[53] != 1 or self.reg[22] != 1 or self.reg[24] != 0:
            raise RuntimeError('Expected armed zero-reference profile')
        self.writes.append((24, rpm))
        self.reg[24] = rpm

    def monitor(self):
        sample = super().monitor()
        self.phase = (self.phase + round(sample['speed_rpm'] * .02 * 131072 / 60)) % 131072
        return {**sample, 'outputs': 26 if self.reg[53] else 18,
                'encoder_words': [self.phase & 65535, self.phase >> 16], 'raw': [0] * 21}


class Tests(unittest.TestCase):
    def test_workbench_stop_preserves_inactive_panel_preset(self):
        drive = FactoryDrive()
        drive.reg.update({22: 3, 24: 100, 53: 1})
        with patch.object(s, 'time', Clock()):
            result = s.stop(drive, Log(), verify_encoder=True, preserve_panel_reference=True)
        self.assertEqual(drive.writes, [(53, 0), (0x111, 0)])
        self.assertEqual(result['control_readback'], {53: 0, 24: 100, 0x111: 0})

    def test_factory_trial_preserves_limits_and_rejects_old_limits(self):
        d = FactoryDrive()
        with patch.object(s, 'time', Clock()):
            result = s.run(d, Log(), True, preserve_factory_limits=True)
        self.assertEqual(result['status'], 'motor_motion_and_stop_verified')
        self.assertIn((24, 100), d.writes)
        self.assertEqual(result['host_speed_stop_rpm'], 120)
        self.assertAlmostEqual(result['motion_samples'][-1]['encoder_estimated_motor_rpm'], 100, places=1)
        self.assertEqual(result['observed_drive_limits'], {23: 5000, 34: 70, 35: 65236})
        self.assertFalse(any(address in (22, 23, 34, 35) for address, _ in d.writes))
        d.reg.update({23: 6, 34: 14, 35: 65522})
        d.writes.clear()
        result = s.run(d, Log(), True, preserve_factory_limits=True)
        self.assertIn('factory drive limits', result['error'])
        self.assertEqual(d.writes, [])

    def test_factory_reference_wire_encoding_requires_live_zero_reference(self):
        drive = s.InternalDrive(None, Log())
        requests = []

        def read(address, count=1):
            if address == 24:
                return [int.from_bytes(requests[-1][4:6], 'big')]
            return {22: [1, 5000, 0], 53: [1]}[address]

        drive.read = read
        drive.exchange = lambda request: (requests.append(request) or request)
        for rpm, expected in ((100, '0064'), (-100, 'ff9c')):
            drive.write_factory_reference(rpm)
            self.assertEqual(requests[-1][4:6], bytes.fromhex(expected))
        drive.read = lambda address, count=1: [1, 5000, 0] if address == 22 else [0]
        with self.assertRaisesRegex(RuntimeError, 'armed internal-speed'):
            drive.write_factory_reference(100)
        self.assertEqual(len(requests), 2)

    def test_factory_encoder_rate_uses_both_words_across_rollover(self):
        previous = [44464, 1]  # Phase 110000.
        current = [18928, 0]   # Phase 18928, forward displacement 40000.
        interval = 40000 * 60 / (100 * 131072)
        self.assertAlmostEqual(s.factory_encoder_rate(previous, current, interval), 100)
        self.assertAlmostEqual(s.factory_encoder_rate(current, previous, interval), -100)
        with self.assertRaisesRegex(RuntimeError, 'sample gap'):
            s.factory_encoder_rate(previous, current, .21)

    def test_factory_trial_uses_high_resolution_feedback_clock(self):
        class CoarseWindowsClock(Clock):
            def monotonic(self):
                return int(self.now * 64) / 64

        drive = FactoryDrive()
        with patch.object(s, 'time', CoarseWindowsClock()):
            result = s.run(drive, Log(), True, preserve_factory_limits=True)
        self.assertEqual(result['status'], 'motor_motion_and_stop_verified')
        estimates = [row['encoder_estimated_motor_rpm'] for row in result['motion_samples'][1:]]
        self.assertTrue(estimates)
        self.assertLess(max(estimates), 101)

    def test_factory_overspeed_stops_and_duration_is_bounded(self):
        class OverspeedDrive(FactoryDrive):
            def monitor(self):
                sample = super().monitor()
                if sample['speed_rpm']:
                    sample['speed_rpm'] = 121
                return sample

        drive = OverspeedDrive()
        with self.assertRaises(ValueError):
            s.run(drive, Log(), True, seconds=2, preserve_factory_limits=True)
        self.assertEqual(drive.writes, [])
        with patch.object(s, 'time', Clock()):
            result = s.run(drive, Log(), True, preserve_factory_limits=True)
        self.assertIn('overspeed', result['error'])
        self.assertTrue(result['cleanup_stop']['confirmed'])
        self.assertEqual(drive.reg[53], 0)

    def test_loaded_trial_stops_on_stall_or_encoder_overspeed_with_limits_preserved(self):
        for counts_per_sample, reason in ((0, '持续达到限矩'), (500, '速度达到保护阈值')):
            with self.subTest(counts_per_sample=counts_per_sample):
                class LoadedDrive(Drive):
                    encoder = 0

                    def monitor(self):
                        sample = super().monitor()
                        moving = self.reg[53] and self.reg[24] != 0
                        if moving:
                            self.encoder += counts_per_sample
                        raw = [0] * 21
                        raw[7] = 14 if moving else 0
                        return {**sample, 'speed_rpm': 0, 'raw': raw,
                                'encoder_words': [self.encoder, 0],
                                'outputs': 26 if self.reg[53] else 18}

                drive = LoadedDrive()
                drive.reg.update({22: 1, 23: 6, 24: 0, 34: 14, 35: 65522, 95: 17})
                with patch.object(s, 'time', Clock()):
                    result = s.run(drive, Log(), True, seconds=2, keep_speed_limit=True, loaded_trial=True)
                self.assertIn(reason, result['error'])
                self.assertTrue(result['cleanup_stop']['confirmed'])
                self.assertLess(result['motion_interval_until_stop_attempt_s'], 2)
                self.assertEqual(drive.read(53), [0])
                self.assertEqual(drive.read(24), [0])
                self.assertFalse(any(a in (22, 23, 34, 35) for a, _ in drive.writes))

    def test_loaded_trial_rejects_wrong_torque_limit_before_writes(self):
        drive = Drive()
        drive.reg.update({22: 1, 23: 6, 24: 0, 34: 15, 35: 65522, 95: 17})
        result = s.run(drive, Log(), True, keep_speed_limit=True, loaded_trial=True)
        self.assertIn('±14%', result['error'])
        self.assertEqual(drive.writes, [])

    def test_encoder_early_stop_diagnostic_sign_and_wrap(self):
        self.assertGreater(s.encoder_rate([65530,0],[10,1],.1),0)
        self.assertGreater(s.encoder_rate([65530,1],[10,0],.1),0)
        self.assertLess(s.encoder_rate([10,0],[65530,1],.1),0)
        self.assertGreater(s.encoder_rate([30961,1],[32072,1],.11),0)
        d=Drive()
        with patch.object(s,'time',Clock()):
            result=s.run(d,Log(),True,seconds=4,keep_speed_limit=True,diagnostic_four_seconds=True)
        self.assertFalse(result['motion_trigger_attempted'])
        self.assertEqual(d.writes,[])

    def test_single_turn_phase_delta_across_recorded_rollovers(self):
        self.assertEqual(s.encoder_phase_delta(131063, 1101), 1110)
        self.assertEqual(s.encoder_phase_delta(67, 130674), -465)
        self.assertEqual(s.encoder_phase_delta(63949, 66006), 2057)
        with self.assertRaises(ValueError):
            s.encoder_phase_delta(131072, 0)

    def test_single_turn_phases_preserve_full_five_degree_travel_and_return(self):
        forward = [(82149 + offset) % 131072 for offset in range(0, 327681, 640)]
        travel = sum(s.encoder_phase_delta(a, b) for a, b in zip(forward, forward[1:]))
        returned = sum(s.encoder_phase_delta(b, a) for a, b in zip(forward, forward[1:]))
        self.assertEqual((travel, returned), (327680, -327680))
    def test_unrestored_s_curve_blocks_ordinary_motion(self):
        d=Drive();d.reg[42]=500
        result=s.run(d,Log(),True,keep_speed_limit=True)
        self.assertFalse(result['motion_trigger_attempted'])
        self.assertEqual(d.writes,[])
        self.assertIn('PA42',result['error'])
    def test_s_curve_comparison_restores_only_after_stop_and_no_gain_writes(self):
        d=Drive()
        with patch.object(s,'time',Clock()):
            r=s.run(d,Log(),True,seconds=2,keep_speed_limit=True,smoothing_ms=500)
        self.assertIn((42,500),d.writes)
        self.assertEqual(r['restored_smoothing_ms'],0)
        self.assertTrue(r['cleanup_stop']['confirmed'])
        self.assertFalse(any(a in (5,6,7,8,40,41) for a,v in d.writes))
        d=Drive();d.fail_stop=True
        with patch.object(s,'time',Clock()):r=s.run(d,Log(),True,smoothing_ms=500)
        self.assertEqual(r['status'],'stop_unverified_use_physical_emergency_stop')
        self.assertNotIn((42,0),d.writes)
    def test_negative_reference_uses_twos_complement_and_readback(self):
        d=s.InternalDrive(None,Log());requests=[]
        d.exchange=lambda request:(requests.append(request) or request)
        d.read=lambda address:[65531]
        d.write(24,-5)
        self.assertEqual(requests[0][4:6],bytes.fromhex('fffb'))

    def test_cancel_before_and_during_motion_disables_and_clears_reference(self):
        event=threading.Event();event.set();d=Drive()
        r=s.run(d,Log(),True,cancel_event=event)
        self.assertEqual(d.writes,[])
        self.assertFalse(r['motion_trigger_attempted'])
        event.clear();d=Drive()
        def callback(sample,phase):
            if phase=='moving':event.set()
        with patch.object(s,'time',Clock()):
            r=s.run(d,Log(),True,rpm=-5,seconds=2,keep_speed_limit=True,cancel_event=event,on_sample=callback)
        self.assertEqual(r['status'],'cancelled_and_stop_verified')
        self.assertTrue(r['cleanup_stop']['confirmed'])
        self.assertEqual(d.read(53),[0])
        self.assertEqual(d.read(22),[5])

    def test_zero_check_and_idle_stop_allow_next_operation(self):
        d=Drive()
        with patch.object(s,'time',Clock()):
            result=s.run(d,Log(),True,keep_speed_limit=True,check_only=True)
            self.assertEqual(result['status'],'zero_reference_enable_and_stop_verified')
            self.assertFalse(result['motion_trigger_attempted'])
            s.stop(d,Log())
            result=s.run(d,Log(),True,rpm=-5,keep_speed_limit=True)
        self.assertEqual(result['status'],'motor_motion_and_stop_verified')
        self.assertEqual(d.read(24),[0])
    def test_retained_ten_rpm_cap_is_not_raised_and_cleanup_runs(self):
        d=Drive()
        with patch.object(s,'time',Clock()):r=s.run(d,Log(),True,seconds=2,keep_speed_limit=True)
        self.assertEqual(r['trial_speed_limit_rpm'],10)
        self.assertNotIn((23,5),d.writes)
        self.assertFalse(any(a==23 and v>10 for a,v in d.writes))
        self.assertTrue(r['cleanup_stop']['confirmed'])
        self.assertEqual(d.read(53),[0])
    def test_one_rpm_keeps_five_rpm_limit_and_stops(self):
        d=Drive()
        with patch.object(s,'time',Clock()):r=s.run(d,Log(),True,seconds=2,rpm=1)
        self.assertIn((24,1),d.writes)
        self.assertIn((23,5),d.writes)
        self.assertNotIn((24,5),d.writes)
        self.assertTrue(r['cleanup_stop']['confirmed'])
        self.assertEqual(r['requested_motor_rpm'],1)
    def test_fault_does_not_erase_observed_motion_or_claim_success(self):
        class FaultDrive(Drive):
            def monitor(self):
                sample=super().monitor()
                if self.reg[24]==5 and self.reg[53]:sample['alarm']=1
                return sample
        d=FaultDrive()
        with patch.object(s,'time',Clock()):r=s.run(d,Log(),True)
        self.assertTrue(r['motion_observed_in_feedback'])
        self.assertNotEqual(r['status'],'motor_motion_and_stop_verified')
        self.assertEqual(d.read(53),[0])
    def test_duration_bounds_reject_before_writes_and_longer_trial_stops(self):
        for seconds in (0,2.1,float('nan'),float('inf')):
            d=Drive()
            with self.assertRaises(ValueError):s.run(d,Log(),True,seconds=seconds)
            self.assertEqual(d.writes,[])
        d=Drive()
        with patch.object(s,'time',Clock()):r=s.run(d,Log(),True,seconds=2)
        self.assertTrue(r['cleanup_stop']['confirmed'])
        self.assertEqual(r['requested_seconds'],2)
        self.assertEqual(d.read(53),[0])
    def test_zero_stage_never_enables_and_staged_execution_restores_original(self):
        d=Drive();original=dict(d.reg)
        with patch.object(s,'time',Clock()):r=s.run(d,Log(),True,True)
        self.assertEqual(r['status'],'zero_reference_staged_manual_restart_required')
        self.assertNotIn((53,1),d.writes)
        self.assertEqual(d.read(22),[1]);self.assertEqual(d.read(24),[0]);self.assertEqual(d.read(53),[0])
        target={k:original[k] for k in (4,21,22,23,24,53)}
        with patch.object(s,'time',Clock()):result=s.run(d,Log(),True,False,target)
        self.assertEqual(result['status'],'motor_motion_and_stop_verified')
        self.assertEqual(d.read(22),[5]);self.assertEqual(d.read(24),[100]);self.assertEqual(d.read(53),[0])
    def test_temporary_reference_keeps_enable_at_standard_address(self):
        d=s.InternalDrive(None,Log(),temporary=True)
        captured=[]
        def echo(request):captured.append(request);return request
        d.exchange=echo
        d.read=lambda address:[0 if address in (24,53) else 5]
        d.write(24,0)
        d.write(53,0)
        self.assertEqual(int.from_bytes(captured[0][2:4],'big'),0x98)
        self.assertEqual(int.from_bytes(captured[1][2:4],'big'),53)
    def test_enables_only_at_zero_and_restores_disabled(self):
        d=Drive()
        with patch.object(s,'time',Clock()):r=s.run(d,Log(),True)
        self.assertEqual(r['status'],'motor_motion_and_stop_verified')
        self.assertEqual(d.read(22),[5]);self.assertEqual(d.read(24),[100]);self.assertEqual(d.read(53),[0])
        self.assertFalse(any(0x100<=a<=0x103 for a,_ in d.writes))
    def test_lost_start_ack_still_clears_reference_and_disables(self):
        d=Drive();d.lose_ack=True
        with patch.object(s,'time',Clock()):r=s.run(d,Log(),True)
        self.assertTrue(r['motion_trigger_attempted']);self.assertTrue(r['cleanup_stop']['confirmed'])
        self.assertEqual(d.read(53),[0]);self.assertEqual(d.read(22),[5])
    def test_stop_failure_blocks_high_reference_restoration(self):
        d=Drive();d.fail_stop=True
        with patch.object(s,'time',Clock()):r=s.run(d,Log(),True)
        self.assertEqual(r['status'],'stop_unverified_use_physical_emergency_stop')
        self.assertNotIn((24,100),d.writes)
    def test_default_is_read_only(self):
        d=Drive();r=s.run(d,Log())
        self.assertEqual(r['status'],'inspection_complete');self.assertEqual(d.writes,[])

if __name__=='__main__':unittest.main()

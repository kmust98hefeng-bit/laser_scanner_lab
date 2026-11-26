"""Safety checks for disabled PA6-only tuning and lost acknowledgement rollback."""
import unittest
from unittest.mock import patch
import p100s_speed_tuning as tuning
import p100s_internal_speed as internal
from test_p100s_internal_speed import Drive
from test_p100s_jog import Clock,Log


def baseline():
    class TuningBaseline(Drive):
        def monitor(self):
            return {**super().monitor(), 'outputs': 18}

    d=TuningBaseline()
    d.reg.update({1:1,2:8028,5:150,6:75,7:100,8:100,22:1,24:0,40:100,41:100,42:500,95:17})
    return d


class Tests(unittest.TestCase):
    def test_default_applies_factory_loop_with_limits_and_source_preserved(self):
        d = baseline()
        d.reg.update({5: 300, 6: 150, 23: 6, 34: 14, 35: 65522})
        with patch.object(internal, 'time', Clock()):
            result = tuning.prepare(d, Log(), True)
        self.assertEqual(result['status'], 'factory_speed_loop_staged_disabled')
        self.assertEqual([d.reg[a] for a in (5, 6, 42)], [150, 75, 0])
        self.assertEqual([d.reg[a] for a in (22, 23, 34, 35, 53)], [1, 6, 14, 65522, 0])
        self.assertNotIn((53, 1), d.writes)
        d.writes.clear()
        self.assertEqual(tuning.prepare(d, Log(), True)['status'], 'factory_speed_loop_already_set')
        self.assertEqual(d.writes, [])

    def test_factory_apply_refuses_enabled_drive_before_writes(self):
        d = baseline()
        d.reg[53] = 1
        self.assertEqual(tuning.prepare(d, Log(), True)['status'], 'failed')
        self.assertEqual(d.writes, [])

    def test_proportional_300_requires_previous_200_baseline(self):
        d=baseline();d.reg.update({5:200,6:150,42:0})
        with patch.object(internal,'time',Clock()):result=tuning.prepare(d,Log(),True,'proportional_300')
        self.assertEqual(result['status'],'proportional_300_staged_disabled')
        self.assertIn((5,300),d.writes)
        d=baseline();d.reg[6]=150
        result=tuning.prepare(d,Log(),True,'proportional_300')
        self.assertEqual(d.writes,[])
    def test_proportional_step_keeps_integral_and_limits(self):
        d=baseline();d.reg.update({6:150,42:0})
        with patch.object(internal,'time',Clock()):result=tuning.prepare(d,Log(),True,'proportional')
        self.assertEqual(result['status'],'proportional_200_staged_disabled')
        self.assertIn((5,200),d.writes);self.assertNotIn((6,150),d.writes)
        self.assertEqual(d.reg[6],150);self.assertEqual(d.reg[23],10)
        self.assertNotIn((53,1),d.writes)
    def test_prepare_never_enables_and_changes_only_documented_comparison(self):
        d=baseline()
        with patch.object(internal,'time',Clock()):result=tuning.prepare(d,Log(),True,'integral')
        self.assertEqual(result['status'],'integral_150_staged_disabled')
        self.assertNotIn((53,1),d.writes)
        self.assertEqual(d.reg[6],150);self.assertEqual(d.reg[42],0)
        self.assertFalse(any(a in (5,7,8,23,34,35,40,41) for a,v in d.writes))
    def test_lost_gain_ack_rolls_back_after_verified_stop(self):
        d=baseline();write=d.write
        def lose(address,value):
            write(address,value)
            if (address,value)==(6,150):raise RuntimeError('Applied but ACK lost')
        d.write=lose
        with patch.object(internal,'time',Clock()):result=tuning.prepare(d,Log(),True,'integral')
        self.assertEqual(result['status'],'failed')
        self.assertEqual(d.reg[6],75);self.assertEqual(d.reg[42],500);self.assertEqual(d.reg[53],0)
    def test_changed_baseline_is_not_written(self):
        d=baseline();d.reg[5]=180
        result=tuning.prepare(d,Log(),True,'integral')
        self.assertEqual(result['status'],'failed');self.assertEqual(d.writes,[])


if __name__=='__main__':unittest.main()

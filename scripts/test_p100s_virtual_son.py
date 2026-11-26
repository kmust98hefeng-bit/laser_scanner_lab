"""Zero-reference virtual SON safety, preservation, and lost-ACK checks."""
import unittest
from unittest.mock import patch
import p100s_virtual_son as son
from test_p100s_jog import Clock,Log


class Drive:
    def __init__(self):
        self.reg={1:1,2:8028,4:1,5:300,6:150,22:1,23:10,24:0,42:0,53:0,71:1,72:96,73:0,
                  0x100:1,0x101:2,0x102:3,0x103:4,0x114:18,0x115:3,0x116:5,0x117:8,0x118:18}
        self.writes=[];self.lose_ack=False;self.fail_clear=False
    def read(self,a,count=1):return [self.reg.get(a+i,0) for i in range(count)]
    def write(self,a,v):
        self.writes.append((a,v))
        if self.fail_clear and a==son.STATE and v==0 and self.reg.get(son.STATE):raise RuntimeError('Cannot clear SON')
        self.reg[a]=v
        if a==son.STATE and v==1 and self.lose_ack:raise RuntimeError('Applied but ACK lost')
    def monitor(self):
        active=self.reg.get(son.STATE,0)==1 and self.reg.get(son.MODE)==2 and self.reg.get(son.FUNCTION)==1
        return {'speed_rpm':0,'speed_command_raw':0,'mode':1,'alarm':0,
                'inputs':64 if active else 0,'outputs':26 if active else 18}


class Tests(unittest.TestCase):
    def test_write_whitelist_cannot_enable_pa53_or_send_motion_or_replace_inputs(self):
        for address,value in [(53,1),(24,5),(son.MODE,1),(son.FUNCTION,2),(0x111,32)]:
            with self.assertRaises(ValueError):son.write_request(address,value)
    def test_default_is_read_only(self):
        d=Drive();r=son.run(d,Log());self.assertEqual(r['status'],'inspection_complete');self.assertEqual(d.writes,[])
    def test_cycles_preserve_physical_inputs_and_leave_disabled(self):
        d=Drive();original=dict(d.reg)
        with patch.object(son,'time',Clock()):r=son.run(d,Log(),True,3)
        self.assertEqual(r['status'],'virtual_son_zero_link_cycles_verified')
        self.assertEqual(len(r['cycles']),3)
        self.assertNotIn((53,1),d.writes)
        self.assertFalse(any(a in range(0x100,0x106) for a,v in d.writes))
        self.assertTrue(all(v==0 for a,v in d.writes if a==24))
        self.assertEqual({a:d.reg.get(a) for a in original},original)
    def test_lost_ack_still_clears_virtual_son(self):
        d=Drive();d.lose_ack=True
        with patch.object(son,'time',Clock()):r=son.run(d,Log(),True)
        self.assertEqual(r['status'],'failed');self.assertTrue(r['cleanup_stop']['confirmed'])
        self.assertEqual(d.reg[son.STATE],0);self.assertEqual(d.reg[son.FUNCTION],0)
    def test_clear_failure_does_not_claim_disabled_or_restore_configuration(self):
        d=Drive();d.fail_clear=True
        with patch.object(son,'time',Clock()):r=son.run(d,Log(),True)
        self.assertEqual(r['status'],'stop_or_restoration_unverified_use_physical_emergency_stop')
        self.assertNotIn('restored_parameters',r)
        self.assertNotIn((son.FUNCTION,0),d.writes)
    def test_forced_enable_baseline_blocks_before_writes(self):
        d=Drive();d.reg[53]=1
        r=son.run(d,Log(),True);self.assertEqual(r['status'],'failed');self.assertEqual(d.writes,[])
    def test_any_additional_input_aborts_and_clears_virtual_son(self):
        d=Drive();monitor=d.monitor
        def physical_input():
            sample=monitor()
            if sample['inputs']==64:sample['inputs']=65
            return sample
        d.monitor=physical_input
        with patch.object(son,'time',Clock()):r=son.run(d,Log(),True)
        self.assertEqual(r['status'],'failed')
        self.assertTrue(r['cleanup_stop']['confirmed'])
        self.assertEqual(d.reg[son.STATE],0)

    def test_initial_brake_delay_requires_eventual_transition(self):
        for transitions in (True,False):
            with self.subTest(transitions=transitions):
                d=Drive();monitor=d.monitor;active_samples=0
                def delayed_brake():
                    nonlocal active_samples
                    sample=monitor()
                    if sample['inputs']==64:
                        active_samples+=1
                        if active_samples==1 or not transitions:sample['outputs']=18
                    return sample
                d.monitor=delayed_brake
                with patch.object(son,'time',Clock()):r=son.run(d,Log(),True)
                self.assertEqual(r['status'],'virtual_son_zero_link_cycles_verified' if transitions else 'failed')
                self.assertTrue(r['cleanup_stop']['confirmed'])


if __name__=='__main__':raise SystemExit(unittest.main())

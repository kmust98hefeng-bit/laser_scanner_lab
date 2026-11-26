"""Offline failure-path tests for the additive virtual-DI experiment."""
import unittest
from unittest.mock import patch
import p100s_virtual_jog as v
from test_p100s_jog import Clock, Log


class Drive:
    def __init__(self):
        self.reg = {4:1,21:10,22:5,23:10,53:0,71:1,72:96,73:0,
                    0x100:1,0x101:2,0x102:3,0x103:4}
        self.writes = []
        self.drop_trigger_ack = False
        self.ignore_virtual = False
        self.fail_stop = False
    def read(self, address, count=1):
        return [self.reg.get(address+i,0) for i in range(count)]
    def write(self,address,value):
        self.writes.append((address,value))
        if self.fail_stop and address==53 and value==0:
            raise RuntimeError("stop unavailable")
        self.reg[address]=value
        if self.drop_trigger_ack and address==v.VIRTUAL_STATE and value==1 and self.reg[53]:
            raise RuntimeError("applied but acknowledgement lost")
    def monitor(self):
        active=(self.reg.get(v.VIRTUAL_STATE)==1 and self.reg.get(v.VIRTUAL_MODE)==2
                and self.reg.get(v.VIRTUAL_DI1)==22 and not self.ignore_virtual)
        return {"speed_rpm":5 if active and self.reg[53] else 0,"alarm":0,"mode":1,
                "inputs":64 if active else 0,"speed_command_raw":5 if active else 0}


class VirtualJogTests(unittest.TestCase):
    def test_prepare_activates_only_disabled_input_and_restores(self):
        drive=Drive()
        with patch.object(v,"time",Clock()): result=v.run(drive,Log(),"prepare")
        self.assertEqual(result['status'],'disabled_virtual_input_verified')
        self.assertNotIn((53,1),drive.writes)
        self.assertEqual(drive.read(v.VIRTUAL_MODE),[0])
        self.assertEqual(drive.read(v.VIRTUAL_DI1),[0])
        self.assertFalse(any(0x100<=a<=0x103 for a,_ in drive.writes))
    def test_motion_feedback_and_final_zero_controls(self):
        drive=Drive()
        with patch.object(v,"time",Clock()): result=v.run(drive,Log(),"execute")
        self.assertEqual(result['status'],'motor_motion_and_stop_verified')
        self.assertEqual(drive.read(53),[0])
        self.assertEqual(drive.read(v.VIRTUAL_STATE),[0])
        self.assertEqual(drive.read(21),[10])
    def test_missing_runtime_input_blocks_enable(self):
        drive=Drive();drive.ignore_virtual=True
        with patch.object(v,"time",Clock()): result=v.run(drive,Log(),"execute")
        self.assertEqual(result['status'],'failed')
        self.assertFalse(result['motion_trigger_attempted'])
        self.assertNotIn((53,1),drive.writes)
    def test_lost_trigger_ack_still_stops_and_restores(self):
        drive=Drive();drive.drop_trigger_ack=True
        with patch.object(v,"time",Clock()): result=v.run(drive,Log(),"execute")
        self.assertTrue(result['motion_trigger_attempted'])
        self.assertTrue(result['cleanup_stop']['confirmed'])
        self.assertEqual(drive.read(53),[0])
        self.assertEqual(drive.read(v.VIRTUAL_STATE),[0])
    def test_unverified_stop_never_restores_configuration(self):
        drive=Drive();drive.fail_stop=True
        with patch.object(v,"time",Clock()): result=v.run(drive,Log(),"execute")
        self.assertEqual(result['status'],'stop_unverified_use_physical_emergency_stop')
        self.assertEqual(drive.read(v.VIRTUAL_MODE),[2])
    def test_dangerous_writes_rejected(self):
        for address,value in [(0x100,22),(20,1),(v.VIRTUAL_MODE,1),(v.VIRTUAL_DI1,1),(21,100),(v.VIRTUAL_STATE,255)]:
            with self.assertRaises(ValueError): v.request_write(address,value)


if __name__=='__main__':unittest.main()

"""Offline controller and failure-path checks; no serial ports are opened."""
import struct
import unittest
from unittest.mock import Mock, patch

import p100s_jog as jog


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def perf_counter(self):
        return self.now

    def sleep(self, delay):
        # Simulate timer resolution, avoiding float-rounding stalls at a deadline.
        self.now += max(delay, 0.000001)


class Log:
    def event(self, *args, **kwargs):
        pass


class Drive:
    def __init__(self):
        self.reg = {4: 0, 21: 100, 22: 0, 23: 5000, 53: 0,
                    71: 1, 72: 96, 73: 0, 0x100: 1, 0x101: 2,
                    0x102: 3, 0x103: 4, 0x114: 18}
        self.writes = []
        self.stuck_mode = self.overspeed = self.fail_trigger_ack = False
        self.fail_stop = False

    def read(self, address, count=1):
        return [self.reg.get(address + i, 0) for i in range(count)]

    def write(self, address, value):
        self.writes.append((address, value))
        if self.fail_stop and address == jog.P3_FORCE_JOG and value == 0:
            raise RuntimeError("Injected JOG-stop write failure")
        self.reg[address] = value
        if self.fail_trigger_ack and address == jog.P3_FORCE_JOG and value == 32:
            raise RuntimeError("Trigger applied but acknowledgement lost")

    def monitor(self):
        moving = self.reg[53] == 1 and self.reg.get(jog.P3_FORCE_JOG, 0) == 32
        return {"speed_rpm": (100 if self.overspeed else self.reg[21]) if moving else 0,
                "mode": 0 if self.stuck_mode else self.reg[4], "inputs": 0,
                "alarm": 0, "position_words": [0, 0]}


class JogTests(unittest.TestCase):
    def test_transport_rejects_old_limit_writes_before_touching_serial(self):
        port = Mock()
        drive = jog.RtuDrive(port, Log())
        for address, value in ((23, 6), (23 + 0x80, 5), (34, 14), (35, 65522), (50, 6)):
            with self.subTest(address=address, value=value):
                body = struct.pack('>BBHH', 1, 6, address, value)
                with self.assertRaisesRegex(RuntimeError, 'factory limit'):
                    drive.exchange(body + struct.pack('<H', jog.crc16(body)))
        port.reset_input_buffer.assert_not_called()
        port.write.assert_not_called()

    def test_transport_rejects_enable_under_old_limits(self):
        port = Mock()
        drive = jog.RtuDrive(port, Log())
        drive.read = Mock(side_effect=([6], [14, 65522]))
        with self.assertRaisesRegex(RuntimeError, 'factory values'):
            drive.exchange(jog.write_request(53, 1))
        port.write.assert_not_called()

    def test_write_frame_and_allowlist(self):
        request = jog.write_request(21, 10)
        self.assertEqual(request[:6], bytes.fromhex("01060015000a"))
        self.assertEqual(jog.crc16(request[:-2]), int.from_bytes(request[-2:], "little"))
        with self.assertRaises(ValueError):
            jog.write_request(60, 1)  # reset is outside the allowlist

    def test_software_enable_uses_standard_address_and_independent_readback(self):
        class Transport(jog.RtuDrive):
            def exchange(self, request):
                self.request = request
                return request

            def read(self, address, count=1):
                self.read_address = address
                return [1]
        transport = Transport(None, Log())
        transport.write(53, 1)
        self.assertEqual(int.from_bytes(transport.request[2:4], "big"), 53)
        self.assertEqual(transport.read_address, 53)
        with self.assertRaises(ValueError):
            jog.write_request(0xB5, 1)

    def test_signed_feedback(self):
        self.assertEqual(jog.signed16(65526), -10)

    def test_inspect_is_read_only(self):
        drive = Drive()
        self.assertEqual(jog.trial(drive, Log())["status"], "inspection_complete")
        self.assertEqual(drive.writes, [])

    def test_prepare_never_enables_or_starts(self):
        drive = Drive()
        with patch.object(jog, "time", Clock()):
            result = jog.trial(drive, Log(), "prepare")
        self.assertEqual(result["status"], "configuration_and_stop_writes_verified_without_motion")
        self.assertNotIn((53, 1), drive.writes)
        self.assertNotIn((jog.P3_FORCE_JOG, 32), drive.writes)
        self.assertEqual([drive.reg[a] for a in jog.READBACKS], [0, 100, 0, 5000, 0])

    def test_mode_not_active_aborts_before_enable(self):
        drive = Drive()
        drive.stuck_mode = True
        with patch.object(jog, "time", Clock()):
            result = jog.trial(drive, Log(), "execute")
        self.assertEqual(result["status"], "failed")
        self.assertNotIn((53, 1), drive.writes)
        self.assertEqual(drive.reg[53], 0)

    def test_stage_leaves_low_speed_but_never_enables(self):
        drive = Drive()
        drive.stuck_mode = True
        with patch.object(jog, "time", Clock()):
            result = jog.trial(drive, Log(), "stage")
        self.assertEqual(result["status"], "staged_disabled_manual_power_cycle_required")
        self.assertNotIn((53, 1), drive.writes)
        self.assertNotIn((jog.P3_FORCE_JOG, 32), drive.writes)
        self.assertEqual([drive.reg[a] for a in jog.READBACKS], [1, 10, 5, 10, 0])

    def test_enable_only_check_never_sends_jog_and_finishes_disabled(self):
        drive = Drive()
        with patch.object(jog, "time", Clock()):
            jog.trial(drive, Log(), "stage")
            result = jog.qualify_enable(drive, Log())
        self.assertEqual(result["status"], "enable_link_qualified_without_jog")
        self.assertEqual(len(result["samples"]), 5)
        self.assertNotIn((jog.P3_FORCE_JOG, 32), drive.writes)
        self.assertEqual(drive.reg[53], 0)

    def test_enable_link_failure_prevents_any_motion_trigger(self):
        class UnstableDrive(Drive):
            def monitor(self):
                if self.reg[53] == 1:
                    raise RuntimeError("Simulated reply loss while enabled")
                return super().monitor()
        drive = UnstableDrive()
        with patch.object(jog, "time", Clock()):
            jog.trial(drive, Log(), "stage")
            result = jog.execute_qualified(drive, Log(), 10, 1)
        self.assertEqual(result["status"], "enable_qualification_failed")
        self.assertFalse(result["motion_trigger_attempted"])
        self.assertNotIn((jog.P3_FORCE_JOG, 32), drive.writes)
        self.assertEqual(drive.reg[53], 0)

    def test_qualified_execution_runs_and_restores(self):
        drive = Drive()
        original = {a: drive.reg[a] for a in jog.READBACKS}
        with patch.object(jog, "time", Clock()):
            jog.trial(drive, Log(), "stage")
            result = jog.execute_qualified(drive, Log(), 10, 1, original)
        self.assertEqual(result["status"], "motion_and_stop_verified_in_motor_feedback")
        self.assertEqual({a: drive.reg[a] for a in jog.READBACKS}, original)

    def test_staged_run_can_restore_original_pre_stage_snapshot(self):
        drive = Drive()
        original = {a: drive.reg[a] for a in jog.READBACKS}
        with patch.object(jog, "time", Clock()):
            jog.trial(drive, Log(), "stage")
            result = jog.trial(drive, Log(), "execute", restore_target=original)
        self.assertEqual(result["status"], "motion_and_stop_verified_in_motor_feedback")
        self.assertEqual({a: drive.reg[a] for a in jog.READBACKS}, original)

    def test_bounded_motion_stop_and_restore(self):
        drive = Drive()
        with patch.object(jog, "time", Clock()):
            result = jog.trial(drive, Log(), "execute", 10, 1)
        self.assertEqual(result["status"], "motion_and_stop_verified_in_motor_feedback")
        self.assertTrue(result["post_motion_stop"]["confirmed"])
        self.assertLessEqual(result["motion_interval_until_stop_attempt_s"], 1.0001)
        self.assertEqual(drive.reg[jog.P3_FORCE_JOG], 0)
        self.assertEqual([drive.reg[a] for a in jog.READBACKS], [0, 100, 0, 5000, 0])

    def test_overspeed_stops_and_disables(self):
        drive = Drive()
        drive.overspeed = True
        with patch.object(jog, "time", Clock()):
            result = jog.trial(drive, Log(), "execute")
        self.assertEqual(result["status"], "failed")
        self.assertIn("exceeds", result["error"])
        self.assertEqual(drive.reg[53], 0)
        self.assertEqual(drive.reg[jog.P3_FORCE_JOG], 0)

    def test_start_ack_loss_still_clears_and_disables(self):
        drive = Drive()
        drive.fail_trigger_ack = True
        with patch.object(jog, "time", Clock()):
            result = jog.trial(drive, Log(), "execute")
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["post_motion_stop"]["confirmed"])
        self.assertEqual(drive.reg[53], 0)

    def test_stop_failure_still_attempts_disable_and_does_not_restore(self):
        drive = Drive()
        drive.fail_stop = True
        with patch.object(jog, "time", Clock()):
            result = jog.trial(drive, Log(), "prepare")
        self.assertEqual(result["status"], "stop_unverified_use_physical_emergency_stop")
        self.assertIn((53, 0), drive.writes)
        self.assertNotIn("restored_parameters", result)

    def test_preexisting_forced_input_rejected_without_writes(self):
        drive = Drive()
        drive.reg[0x10F] = 1
        result = jog.trial(drive, Log(), "execute")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(drive.writes, [])

    def test_bounds_rejected_without_writes(self):
        drive = Drive()
        for rpm, seconds in [(11, 1), (10, 2), (0, 1)]:
            with self.assertRaises(ValueError):
                jog.trial(drive, Log(), "execute", rpm, seconds)
        self.assertEqual(drive.writes, [])


if __name__ == "__main__":
    unittest.main()

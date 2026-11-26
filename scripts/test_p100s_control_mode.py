"""Offline checks for the disabled P100S position/speed mode selector."""
from pathlib import Path
import struct
from threading import Event
import unittest
from unittest.mock import patch

import p100s_control_mode as control
from p100s_factory_timed_trial import INPUT_MAP, load_verified_trial
from p100s_jog import crc16
from test_p100s_jog import Clock, Log


class Drive:
    temporary = False

    def __init__(self, parameters):
        self.registers = {**parameters, 71: 1, 72: 96, 73: 0,
                          **{0x100 + index: value for index, value in enumerate(INPUT_MAP)},
                          **{0x114 + index: value for index, value in enumerate((18, 3, 5, 8, 18))}}
        self.mode = parameters[4]
        self.writes = []
        self.immediate = False
        self.apply_on_restart = True
        self.ack_missing = False
        self.moved = 0
        self.extra_outputs = 0
        self.faulty_readback_at = None
        self.active_position_source = self.registers.get(14, 0)
        self.following_error = 0

    def read(self, address, count=1):
        return [self.registers.get(address + index, 0) for index in range(count)]

    def _write_verified(self, address, value):
        self._record_write(address, value)
        self.registers[address] = value
        if address == 4 and self.immediate:
            self.mode = value
        if address == self.faulty_readback_at:
            raise RuntimeError("Injected write readback failure")

    def exchange(self, request):
        body = struct.pack(">BBHH", 1, 6, 60, 1)
        if request != body + struct.pack("<H", crc16(body)):
            raise AssertionError("Unexpected restart frame")
        self._record_write(60, 1)
        if self.apply_on_restart:
            self.mode = self.registers[4]
            self.active_position_source = self.registers.get(14, 0)
        if self.ack_missing:
            raise RuntimeError("Injected missing restart reply")
        return request

    def _record_write(self, address, value):
        if self.registers[53] != 0:
            raise AssertionError("Unexpected write while enabled")
        if address == 22 and value == 0 and self.mode == 1:
            raise AssertionError("Unexpected speed source while still in speed mode")
        if address == 24 and value != 0 and (self.mode != 1 or self.registers[22] != 3):
            raise AssertionError("Unexpected active speed reference")
        self.writes.append((address, value))

    def monitor(self):
        self.moved += self.registers.get("count_step", 0)
        raw = [0] * 21
        raw[5:7] = [self.following_error & 0xffff, (self.following_error >> 16) & 0xffff]
        return {"mode": self.mode, "outputs": control.DISABLED_OUTPUTS[self.mode] | self.extra_outputs,
                "speed_rpm": 0, "speed_command_raw": 0, "alarm": 0, "inputs": 0,
                "encoder_words": [self.moved, 0], 'raw': raw}


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        guard = Path(__file__).resolve().parents[1] / "configs" / "turntable_motion_guard.json"
        cls.profile = load_verified_trial(guard)
        cls.baselines = control.verified_control_mode_baselines(cls.profile)

    def setUp(self):
        self.cancel = Event()
        self.clock = Clock()
        self.drive = Drive(self.baselines[1][0])

    def configure(self, mode, on_sample=None, **options):
        with patch.object(control, "time", self.clock):
            return control.configure_verified_control_mode(
                self.drive, Log(), self.profile, target_mode=mode, cancel_event=self.cancel,
                on_sample=on_sample, **options)

    def test_internal_source_is_staged_before_restart_and_restored_before_speed(self):
        result = self.configure(0, internal_position_source=True)
        self.assertEqual(result['status'], 'verified_control_mode_configured', result)
        self.assertEqual(self.drive.writes, [(24, 0), (14, 3), (4, 0), (60, 1), (22, 0)])
        self.assertEqual(self.drive.active_position_source, 3)
        self.assertEqual(result['final_parameters'][14], 3)
        self.assertFalse(result['position_source_activation_verified'])
        self.assertEqual(result['motion_commands'], 0)
        self.drive.writes.clear()
        result = self.configure(1, internal_position_source=True)
        self.assertEqual(result['status'], 'verified_control_mode_configured', result)
        self.assertEqual(self.drive.writes, [(14, 0), (22, 3), (4, 1), (60, 1), (24, 100)])
        self.assertEqual(self.drive.active_position_source, 0)
        self.assertEqual(result['final_parameters'][14], 0)

    def test_internal_source_requires_clear_slots_known_outputs_and_no_pending_error(self):
        for address, value in ((0x202, 1), (0x203, 100), (0x218, 1), (0x204, 5001), (0x114, 4)):
            self.drive = Drive(self.baselines[1][0]); self.drive.registers[address] = value
            result = self.configure(0, internal_position_source=True)
            self.assertEqual(result['status'], 'control_mode_configuration_failed', result)
            self.assertEqual(self.drive.writes, [])
        self.drive = Drive(self.baselines[1][0]); self.drive.following_error = 100
        self.assertEqual(self.configure(0, internal_position_source=True)['status'], 'control_mode_configuration_failed')
        self.assertEqual(self.drive.writes, [])

    def test_internal_source_restarts_even_if_mode_changes_immediately_or_already_position(self):
        for already in (False, True):
            self.drive = Drive(self.baselines[0][0] if already else self.baselines[1][0])
            self.drive.immediate = True
            result = self.configure(0, internal_position_source=True)
            self.assertEqual(result['status'], 'verified_control_mode_configured', result)
            self.assertEqual(self.drive.writes.count((60, 1)), 1)
            self.assertEqual(self.drive.active_position_source, 3)

    def test_internal_source_cancellation_or_changed_slot_blocks_restart(self):
        for change in ('cancel', 'slot'):
            self.setUp()
            def changed(sample, phase):
                if self.drive.registers.get(14) == 3:
                    if change == 'cancel': self.cancel.set()
                    else: self.drive.registers[0x203] = 1
            result = self.configure(0, changed, internal_position_source=True)
            self.assertEqual(result['status'], 'control_mode_configuration_unverified', result)
            self.assertNotIn((60, 1), self.drive.writes)
            self.assertNotIn((53, 1), self.drive.writes)
            self.assertEqual(self.drive.registers[24], 0)

    def test_internal_source_failed_write_never_retries_or_restarts(self):
        self.drive.faulty_readback_at = 14
        result = self.configure(0, internal_position_source=True)
        self.assertEqual(result['status'], 'control_mode_configuration_unverified')
        self.assertEqual(self.drive.writes, [(24, 0), (14, 3)])
        self.assertEqual(self.drive.registers[53], 0)

    def test_speed_to_position_while_disabled(self):
        result = self.configure(0)
        self.assertEqual(result["status"], "verified_control_mode_configured")
        self.assertEqual(result["actual_mode"], 0)
        self.assertEqual(result["final_parameters"], self.baselines[0][0])
        self.assertEqual(self.drive.writes, [(24, 0), (4, 0), (60, 1), (22, 0)])
        self.assertTrue(result["restart_ack_matched"])

    def test_position_to_speed_confirms_target_even_after_lost_restart_ack(self):
        self.drive = Drive(self.baselines[0][1])
        self.drive.ack_missing = True
        result = self.configure(1)
        self.assertEqual(result["status"], "verified_control_mode_configured")
        self.assertEqual(result["final_parameters"], self.baselines[1][0])
        self.assertIn("restart_ack_error", result)
        self.assertEqual(self.drive.writes, [(24, 0), (22, 3), (4, 1), (60, 1), (24, 100)])

    def test_noop_is_read_only_and_immediate_change_skips_restart(self):
        result = self.configure(1)
        self.assertEqual(result["status"], "verified_control_mode_configured")
        self.assertEqual(self.drive.writes, [])
        self.drive.immediate = True
        result = self.configure(0)
        self.assertEqual(result["status"], "verified_control_mode_configured")
        self.assertFalse(result["restart_attempted"])
        self.assertEqual(self.drive.writes, [(24, 0), (4, 0), (22, 0)])

    def test_rejects_unknown_baseline_identity_inputs_and_unstable_encoder(self):
        for address, value in ((23, 4900), (71, 2), (14, 3), (53, 1), (0x11E, 1),
                               ("count_step", 3)):
            with self.subTest(address=address):
                self.drive = Drive(self.baselines[1][0])
                self.drive.registers[address] = value
                self.assertEqual(self.configure(0)["status"], "control_mode_configuration_failed")
                self.assertEqual(self.drive.writes, [])

    def test_rejects_active_outputs_or_mode_register_mismatch(self):
        self.drive.extra_outputs = 8
        self.assertEqual(self.configure(0)["status"], "control_mode_configuration_failed")
        self.drive.extra_outputs = 0
        self.drive.mode = 0
        self.assertEqual(self.configure(0)["status"], "control_mode_configuration_failed")
        self.assertEqual(self.drive.writes, [])

    def test_restart_timeout_leaves_speed_reference_at_zero_and_does_not_retry(self):
        self.drive = Drive(self.baselines[0][0])
        self.drive.apply_on_restart = False
        result = self.configure(1)
        self.assertEqual(result["status"], "control_mode_configuration_unverified")
        self.assertEqual(self.drive.writes, [(22, 3), (4, 1), (60, 1)])
        self.assertEqual(self.drive.registers[24], 0)

    def test_cancellation_during_switch_never_attempts_restart(self):
        def cancel_after_staging(sample, phase):
            if phase == "switching" and self.drive.registers[4] == 0:
                self.cancel.set()

        result = self.configure(0, cancel_after_staging)
        self.assertTrue(result["cancelled"])
        self.assertEqual(result["status"], "control_mode_configuration_unverified")
        self.assertEqual(self.drive.writes, [(24, 0), (4, 0)])

    def test_failed_write_readback_is_unverified_and_never_retried(self):
        self.drive.faulty_readback_at = 4
        result = self.configure(0)
        self.assertEqual(result["status"], "control_mode_configuration_unverified")
        self.assertEqual(self.drive.writes, [(24, 0), (4, 0)])

    def test_encoder_shift_during_restart_blocks_final_reference_restore(self):
        self.drive = Drive(self.baselines[0][0])

        def shift_after_restart(sample, phase):
            if phase == "restarting" and sample["mode"] == 1:
                self.drive.moved = 9

        result = self.configure(1, shift_after_restart)
        self.assertEqual(result["status"], "control_mode_configuration_unverified")
        self.assertEqual(self.drive.writes, [(22, 3), (4, 1), (60, 1)])


if __name__ == "__main__":
    unittest.main()

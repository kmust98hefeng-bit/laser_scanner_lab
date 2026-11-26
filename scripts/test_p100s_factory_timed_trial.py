"""Offline checks for the manually supervised factory timed trial."""
from copy import deepcopy
from pathlib import Path
from threading import Event
import unittest
from unittest.mock import patch

import p100s_factory_timed_trial as trial
import p100s_internal_speed as speed
from test_p100s_jog import Clock, Log


GUARD = Path(__file__).resolve().parents[1] / "configs" / "turntable_motion_guard.json"


class Drive:
    temporary = False

    def __init__(self, clock, profile):
        self.clock = clock
        self.registers = {**profile["panel_registers"], 71: 1, 72: 96, 73: 0,
                          **{0x100 + index: value for index, value in enumerate(trial.INPUT_MAP)}}
        self.encoder = 120000
        self.stamp = clock.perf_counter()
        self.writes = []
        self.commanded = False
        self.speed_override = None
        self.cancel_at_reference = None
        self.fail_stop = False
        self.zero_offsets = iter(())
        self.origin = self.encoder

    def read(self, address, count=1):
        return [self.registers.get(address + index, 0) for index in range(count)]

    def _write_verified(self, address, value):
        self.write(address, value)

    def write(self, address, value):
        if (address, value) == (53, 0) and self.fail_stop and self.commanded:
            raise RuntimeError("Injected lost stop communication")
        self.writes.append((address, value))
        self.registers[address] = value
        if (address, value) == (53, 1):
            self.origin = self.encoder

    def write_factory_reference(self, rpm, *, before_write):
        if self.cancel_at_reference:
            self.cancel_at_reference.set()
        before_write()
        self.commanded = True
        self.stamp = self.clock.perf_counter()
        self.write(24, rpm)

    def monitor(self):
        rpm = self.registers[24] if self.registers[53] and self.registers[22] == 1 else 0
        if rpm and self.speed_override is not None:
            rpm = self.speed_override
        self.clock.sleep(.07)
        now = self.clock.perf_counter()
        self.encoder = (self.encoder + round(rpm * (now - self.stamp) * trial.COUNTS_PER_MOTOR_TURN / 60)) % trial.COUNTS_PER_MOTOR_TURN
        self.stamp = now
        if self.registers[53] and not rpm:
            offset = next(self.zero_offsets, None)
            if offset is not None:
                self.encoder = (self.origin + offset) % trial.COUNTS_PER_MOTOR_TURN
        return {"speed_rpm": rpm, "speed_command_raw": rpm, "mode": 1, "alarm": 0,
                "inputs": 0, "outputs": 26 if self.registers[53] else 18,
                "encoder_words": [self.encoder & 65535, self.encoder >> 16], "raw": [0] * 21}


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = trial.load_verified_trial(GUARD)

    def setUp(self):
        self.clock = Clock()
        self.drive = Drive(self.clock, self.profile)
        self.cancel = Event()

    def run_trial(self, **kwargs):
        with patch.object(trial, "time", self.clock), patch.object(speed, "time", self.clock):
            return trial.run_verified_trial(self.drive, Log(), self.profile, cancel_event=self.cancel,
                                            **{"direction": -1, "seconds": 5, **kwargs})

    def test_signed_five_second_motion_checks_feedback_and_restores(self):
        self.drive.zero_offsets = iter([-40, -47, -50, -54, -60, -61])
        result = self.run_trial()
        self.assertEqual(result["status"], "motor_motion_and_stop_verified")
        self.assertEqual(len(result["zero_reference_encoder_offsets"]), 6)
        self.assertAlmostEqual(result["motion_interval_until_stop_attempt_s"], 5, places=2)
        self.assertAlmostEqual(result["motion_samples"][1]["encoder_estimated_motor_rpm"], -100, places=2)
        self.assertLess(result["settled_net_encoder_counts"], 0)
        self.assertTrue(result["cleanup_stop"]["confirmed"])
        self.assertEqual(result["restored_parameters"], self.profile["panel_registers"])
        self.assertEqual(len(result["final_stopped"]), 5)
        self.assertEqual(self.drive.writes[:4], [(24, 0), (22, 1), (53, 1), (24, -100)])
        self.assertEqual(self.drive.writes[-2:], [(22, 3), (24, 100)])
        self.assertFalse(any(address in (23, 34, 35) for address, _ in self.drive.writes))

    def test_cancel_during_arm_read_cannot_send_nonzero_reference(self):
        self.drive.cancel_at_reference = self.cancel
        result = self.run_trial()
        self.assertEqual(result["status"], "cancelled_and_stop_verified")
        self.assertFalse(result["motion_trigger_attempted"])
        self.assertNotIn((24, -100), self.drive.writes)
        self.assertEqual(self.drive.registers[53], 0)

    def test_reverse_zero_drift_stops_without_command(self):
        self.drive.zero_offsets = iter(range(-8, -81, -8))
        result = self.run_trial()
        self.assertEqual(result["status"], "failed")
        self.assertIn("未收敛", result["error"])
        self.assertNotIn((24, -100), self.drive.writes)
        self.assertTrue(result["cleanup_stop"]["confirmed"])

    def test_overspeed_stops_before_deadline(self):
        self.drive.speed_override = -121
        result = self.run_trial()
        self.assertEqual(result["status"], "failed")
        self.assertIn("超速", result["error"])
        self.assertLess(result["motion_interval_until_stop_attempt_s"], 5)
        self.assertEqual(self.drive.registers[53], 0)

    def test_unverified_stop_skips_panel_restore(self):
        self.drive.fail_stop = True
        result = self.run_trial()
        self.assertEqual(result["status"], "stop_unverified_use_physical_emergency_stop")
        self.assertNotIn((22, 3), self.drive.writes)
        self.assertNotIn((24, 100), self.drive.writes)

    def test_zero_reference_qualification_never_sends_move(self):
        result = self.run_trial(direction=1, check_only=True)
        self.assertEqual(result["status"], "zero_reference_enable_and_stop_verified")
        self.assertFalse(result["motion_trigger_attempted"])
        self.assertFalse(result["motion_samples"])

    def test_extended_forward_zero_observation_accepts_stable_offset_only_without_motion(self):
        self.drive.zero_offsets = iter([-40, -48, -50, -55, -55, -56, -53, -55, -56, -55])
        result = self.run_trial(direction=1, check_only=True, observe_forward_zero=True)
        self.assertEqual(result["status"], "zero_reference_enable_and_stop_verified")
        self.assertEqual(len(result["zero_reference_encoder_offsets"]), 10)
        self.assertEqual(result["forward_motion_zero_enable_limit_counts"], 32)
        self.assertFalse(result["motion_trigger_attempted"])
        self.assertTrue(result["cleanup_stop"]["confirmed"])
        self.assertEqual(self.drive.writes, [(24, 0), (22, 1), (53, 1), (53, 0), (24, 0),
                                             (0x111, 0), (22, 3), (24, 100)])

    def test_extended_forward_zero_observation_rejects_drift_and_nonzero_mode(self):
        with self.assertRaisesRegex(ValueError, "仅限零速检查"):
            self.run_trial(direction=1, observe_forward_zero=True)
        self.assertFalse(self.drive.writes)
        self.drive.zero_offsets = iter(range(-8, -81, -8))
        result = self.run_trial(direction=1, check_only=True, observe_forward_zero=True)
        self.assertEqual(result["status"], "failed")
        self.assertIn("未收敛", result["error"])
        self.assertTrue(result["cleanup_stop"]["confirmed"])

    def test_missing_independent_stop_record_is_rejected(self):
        original = trial._read_json

        def read(path):
            data = deepcopy(original(path))
            if path == GUARD:
                data["automatic_trial"]["independent_link_loss_stop_verified_bauds"] = []
            return data

        with patch.object(trial, "_read_json", side_effect=read):
            with self.assertRaisesRegex(RuntimeError, "独立失联停机"):
                trial.load_verified_trial(GUARD)

    def test_panel_profile_mismatch_makes_no_writes(self):
        self.drive.registers[53] = 1
        result = self.run_trial()
        self.assertEqual(result["status"], "failed")
        self.assertIn("待机配置", result["error"])
        self.assertFalse(self.drive.writes)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import p100s_torque_start_compare as comparison


class TorquePulseTests(unittest.TestCase):
    def simulate(self, advance, optical):
        now = 0
        armed = False
        steps = 0
        writes = []

        def monitor():
            nonlocal now, steps
            now += .101
            if armed:
                steps += 1
            raw = [0] * 20
            raw[7] = 5 if armed else 0
            raw[12] = 11 if armed else 0
            return {'mode': 2, 'speed_rpm': 0, 'alarm': 0, 'inputs': 0,
                    'outputs': 26 if (53, 0) not in writes else 18,
                    'encoder_words': [1000 + advance * steps, 0], 'raw': raw}

        def selector(value):
            nonlocal armed
            writes.append((comparison.TRQ1, value))
            armed = True

        def write(address, value):
            nonlocal armed
            writes.append((address, value))
            armed = False

        def read(address, count=1):
            if address == 53:
                return [1]
            return [0, comparison.TRQ1_ON, 0, 0, 0]

        drive = SimpleNamespace(monitor=monitor, read=read, write=write, selector=selector,
                                enable_ack=lambda: writes.append((53, 1)),
                                journal=SimpleNamespace(error=None, event=lambda *args, **kwargs: None))
        camera = SimpleNamespace(check=lambda: None, stationary_between=lambda *_: optical,
                                 mark_post_stop=lambda: None)
        arm = {}
        error = None
        with (patch.object(comparison.time, 'perf_counter', lambda: now),
              patch.object(comparison.time, 'monotonic_ns', lambda: round(now * 1e9))):
            try:
                comparison.pulse(drive, arm, camera, lambda: None, 1000,
                                 live_step=True, matched_origin=1000)
            except RuntimeError as exc:
                error = str(exc)
        return arm, writes, error

    def test_sustained_lag_disables_and_verifies_stop(self):
        arm, writes, error = self.simulate(1, {'frame_indices': [1, 2, 3]})
        self.assertIn('no more than 32 counts', error)
        self.assertTrue(arm['stop_verified'])
        self.assertEqual(writes[-1], (53, 0))

    def test_progress_can_complete_without_disabling_the_lag_guard(self):
        arm, _, error = self.simulate(20, {'frame_indices': [1, 2, 3]})
        self.assertIsNone(error)
        self.assertEqual(arm['end_reason'], 'displacement_gate')
        self.assertTrue(arm['stop_verified'])

    def test_missing_zero_optics_prevents_torque_step(self):
        arm, writes, error = self.simulate(1, None)
        self.assertIn('lacks optical stillness', error)
        self.assertTrue(arm['stop_verified'])
        self.assertEqual(writes, [(53, 1), (53, 0)])

    def test_failed_post_restart_pairing_never_stages_torque_or_enables(self):
        writes = []
        restarts = []
        drive = SimpleNamespace(
            read=lambda address, count=1: [1, 2, 3, 4] if address == 0x100 else [0],
            write=lambda address, value: writes.append((address, value)),
            restart=lambda mode, evidence: restarts.append(mode),
            monitor=lambda: {'mode': 2}, selector=lambda value: writes.append((comparison.TRQ1, value)),
        )
        report = {}
        with (patch.object(comparison, 'verify', return_value={'monitor': {'encoder_words': [1000, 0]}}),
              patch.object(comparison, 'still'), patch.object(comparison, 'pulse') as pulse):
            comparison.compare(drive, report, lambda: None, None, 1000,
                               match_stopped=lambda _: {'start_matched': False})
        self.assertEqual(report['status'], 'comparison_aborted')
        self.assertEqual(restarts, [2, 1])
        self.assertFalse(any(address in (53, 65, comparison.TRQ1) for address, _ in writes))
        pulse.assert_not_called()


if __name__ == '__main__':
    unittest.main()

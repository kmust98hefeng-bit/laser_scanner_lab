"""Offline checks for camera watchdog failures; no SDK/serial connections."""
import unittest
from types import SimpleNamespace
from capture_cup_continuous_trial import check_camera_health, frozen_inputs


class CameraWatchdogTests(unittest.TestCase):
    def test_live_frames(self):
        check_camera_health(SimpleNamespace(is_alive=lambda: True),
                            SimpleNamespace(value=12.1), 10, 12.5)

    def test_stalled_capture_stops(self):
        with self.assertRaisesRegex(RuntimeError, 'no progress'):
            check_camera_health(SimpleNamespace(is_alive=lambda: True),
                                SimpleNamespace(value=10), 11, 11.61)

    def test_dead_camera_stops_even_before_start(self):
        with self.assertRaisesRegex(RuntimeError, 'exited'):
            check_camera_health(SimpleNamespace(is_alive=lambda: False),
                                SimpleNamespace(value=0), None, 12)

    def test_calibrations_still_frozen(self):
        self.assertEqual(set(frozen_inputs()), {'intrinsics', 'laser', 'axis'})


if __name__ == '__main__':
    unittest.main()

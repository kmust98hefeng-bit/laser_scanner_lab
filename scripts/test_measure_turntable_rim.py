import unittest

from measure_turntable_rim import assess_steady_rim


class SteadyRimTests(unittest.TestCase):
    def assess(self, displacement, omit=lambda t: False):
        rows = []
        for index in range(185):
            t = 9 + index / 25
            if omit(t):
                continue
            base_shift = .005 * (index % 3)
            rows.append({'trigger_monotonic_ns': round(t * 1e9),
                         'rim_shift_px': [displacement(t) + base_shift, 0],
                         'base_shift_px': [base_shift, 0], 'reference_disagreement_px': .02,
                         'scores': [.99, .99, .99]})
        return assess_steady_rim(rows, 10, [11, 16], -1)

    def test_continuous_motion_passes(self):
        self.assertTrue(self.assess(lambda t: -.8 * max(0, t - 10))['passed'])

    def test_stall_fails_despite_motor_tracking_window(self):
        self.assertFalse(self.assess(lambda t: -.8 * min(2, max(0, t - 10)))['passed'])

    def test_missing_camera_coverage_fails(self):
        result = self.assess(lambda t: -.8 * max(0, t - 10), omit=lambda t: 12.1 < t < 12.5)
        self.assertFalse(result['passed'])
        self.assertIn('coverage', result['reason'])

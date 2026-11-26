import unittest
import numpy as np
from capture_turntable_calibration_trial import laser_stationary_displacements


class LaserStationaryTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.mgrid[:11, :8].T.astype(float) * 30
        self.lines = {'test': np.column_stack((np.linspace(-10, 320, 100), np.full(100, 60.)))}

    def test_laser_corner_jitter_is_separate_from_board_motion(self):
        perturbed = self.grid.copy()
        perturbed[2, 5] += [0, 1.2]
        shifts, kept = laser_stationary_displacements([self.grid, perturbed, self.grid], [self.lines]*3)
        self.assertNotIn(2*11+5, kept)
        self.assertLess(max(s['max_px'] for s in shifts), .01)

    def test_real_translation_still_exceeds_original_limit(self):
        moved = self.grid + [0, .6]
        shifts, _ = laser_stationary_displacements([self.grid, moved, moved], [self.lines]*3)
        self.assertTrue(all(s['max_px'] > .5 for s in shifts))

    def test_unaffected_local_motion_is_not_hidden(self):
        moved = self.grid.copy(); moved[5, 5] += [1, 0]
        shifts, _ = laser_stationary_displacements([self.grid, moved, self.grid], [self.lines]*3)
        self.assertGreater(shifts[0]['max_px'], .5)

    def test_corner_order_reversal(self):
        shifts, _ = laser_stationary_displacements([self.grid, self.grid[::-1, ::-1], self.grid], [self.lines]*3)
        self.assertLess(max(s['max_px'] for s in shifts), .01)

    def test_sparse_common_support_rejected(self):
        many = {str(y): np.column_stack((np.linspace(-10, 320, 100), np.full(100, y))) for y in (0, 30, 60, 90, 120)}
        with self.assertRaises((ValueError, RuntimeError)):
            laser_stationary_displacements([self.grid]*3, [many]*3)


if __name__ == '__main__':
    unittest.main()

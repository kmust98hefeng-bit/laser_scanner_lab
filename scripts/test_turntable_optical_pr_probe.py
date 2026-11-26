import unittest

from turntable_optical_pr_probe import check_optical_reference


class OpticalReferenceTests(unittest.TestCase):
    def row(self, time_ms, disagreement_px, scores=(.99, .99, .99)):
        return {'trigger_monotonic_ns': time_ms * 1_000_000,
                'reference_disagreement_px': disagreement_px, 'scores': scores}

    def test_isolated_small_excursion_clears_on_good_frame(self):
        pending = check_optical_reference(self.row(100, .207), None)
        self.assertEqual(pending, 100_000_000)
        self.assertIsNone(check_optical_reference(self.row(116, .15), pending))

    def test_persistent_excursion_stops_by_elapsed_time(self):
        pending = check_optical_reference(self.row(100, .207), None)
        self.assertEqual(check_optical_reference(self.row(149, .21), pending), pending)
        with self.assertRaisesRegex(RuntimeError, 'persisted'):
            check_optical_reference(self.row(150, .21), pending)

    def test_large_shift_or_failed_match_stops_on_first_frame(self):
        for row in (self.row(100, .30), self.row(100, .10, (.99, .94, .99))):
            with self.subTest(row=row), self.assertRaisesRegex(RuntimeError, 'lost its match'):
                check_optical_reference(row, None)

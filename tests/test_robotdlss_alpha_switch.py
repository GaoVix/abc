import unittest
from scripts.probe_robotdlss_alpha import inference_alpha
from scripts.run_robotdlss_alpha_world69_switch import next_midpoint


class ScheduledAlphaTests(unittest.TestCase):
    def test_exact_real_inference_boundary_and_constant_endpoints(self):
        low, high = .015625, .03125
        for n in (0, 1, 8, 74):
            weights = [inference_alpha(i, low, high, n) for i in range(80)]
            self.assertEqual(weights, [low]*n + [high]*(80-n))
        self.assertEqual([inference_alpha(i, low) for i in range(80)], [low]*80)

    def test_invalid_schedules_cannot_silently_change_protocol(self):
        for after, count in ((.03125, None), (None, 8), (.03125, -1), (.03125, 1.5),
                             (.03125, True), (float('nan'), 8), (2., 8)):
            with self.assertRaises(ValueError):
                inference_alpha(0, .015625, after, count)

    def test_bisection_finishes_at_adjacent_tested_inference_counts(self):
        # Independent fake outcome boundary, including odd count 13.
        for threshold in (1, 8, 13, 31, 73):
            low, high = 0, 74
            while (mid := next_midpoint(low, high)) is not None:
                if mid >= threshold:
                    high = mid
                else:
                    low = mid
            self.assertEqual((low, high), (threshold-1, threshold))


if __name__ == '__main__':
    unittest.main()

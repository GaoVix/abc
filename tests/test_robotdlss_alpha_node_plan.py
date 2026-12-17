import unittest

from scripts.run_robotdlss_alpha_world69_switch_nodes import PLAN, validate_plan


class NodePlanTests(unittest.TestCase):
    def test_parallel_nodes_never_duplicate_the_existing_queue(self):
        validate_plan(PLAN, {8, 16, 17, 18, 20, 24, 32, 40, 48, 56, 64, 72, 74}, 75)

    def test_duplicate_counts_across_nodes_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_plan({'a': (36,), 'b': (36,)}, set(), 75)

    def test_completed_or_already_queued_count_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_plan({'a': (64,)}, {64}, 75)

    def test_missing_switch_and_invalid_count_are_rejected(self):
        for count in (75, 0, -1, True, 36.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                validate_plan({'a': (count,)}, set(), 75)


if __name__ == '__main__':
    unittest.main()

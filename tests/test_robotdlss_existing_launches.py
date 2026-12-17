import copy
import unittest

from scripts.run_robotdlss_alpha_existing import existing_endpoints
from scripts.run_robotdlss_full_existing import compare_config


class ExistingProtocolTest(unittest.TestCase):
    def test_existing_pair_reuses_the_correct_world_and_clock(self):
        baseline = dict(config=dict(policy_seed=186109139, seed=20260511),
            resolved_physics=dict(physics_dt=.002, control_decimation=17),
            worlds=[dict(world_index=58, world_seed=20260569, success=True,
                         reward=1., steps=1319)])
        metadata = dict(speed='reference', temporal=True, memory=True)
        result = existing_endpoints(baseline,
            'world=058 done success=False reward=0.00 steps=3540\n', metadata)
        self.assertEqual([r['alpha'] for r in result], [0., 1.])
        self.assertEqual([r['success'] for r in result], [False, True])
        self.assertAlmostEqual(result[0]['simulation_seconds'], 120.36)
        self.assertAlmostEqual(result[1]['simulation_seconds'], 44.846)
        self.assertTrue(all(r['historical_reference'] for r in result))
        with self.assertRaises(AssertionError):
            existing_endpoints(baseline,
                'world=058 done success=True reward=1.00 steps=1000\n', metadata)
        with self.assertRaises(AssertionError):
            existing_endpoints(baseline,
                'world=069 done success=False reward=0.00 steps=3540\n', metadata)

    def test_full_eval_preserves_policy_settings_and_all_worlds(self):
        saved = dict(output_dir='old', prefix_length=0, robotdlss={'enabled': False},
            num_worlds=100, world_indices=None, deterministic_inference=True,
            fast_inference=False, parallel_worlds=0, rtc=True,
            policy_seed=1412186067, checkpoint='/data/real_sim/100000.pt',
            model={'camera_keys': ['top', 'left', 'right']}, num_chunks=236)
        actual = copy.deepcopy(saved)
        actual.update(output_dir='new', prefix_length=None, robotdlss={'enabled': True})
        self.assertTrue(compare_config(actual, saved))
        for key, value in (('world_indices', [69]), ('fast_inference', True),
                           ('policy_seed', 186109139), ('num_chunks', 100),
                           ('checkpoint', '/data/real_only/100000.pt')):
            broken = copy.deepcopy(actual); broken[key] = value
            with self.subTest(key=key), self.assertRaises(AssertionError):
                compare_config(broken, saved)


if __name__ == '__main__':
    unittest.main()

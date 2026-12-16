import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scripts.probe_robotdlss_alpha import SustainedLift, mix_rgb


class AlphaProbeTests(unittest.TestCase):
    def test_sweep_stops_if_either_endpoint_does_not_reproduce(self):
        from scripts import run_robotdlss_alpha_world69 as experiment
        for successes, expected in (([False], [1]), ([True, True], [1, 0])):
            calls = []
            def fake_case(alpha, label):
                calls.append(alpha)
                return {'success': successes[len(calls)-1]}
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'asset_preflight.log').write_text('CPU_SCENE_RESET_MATCHES_HISTORICAL_WORLD69')
                with patch.object(experiment, 'ROOT', root), patch.object(experiment, 'case', fake_case), \
                     patch.object(experiment, 'save'), patch.object(experiment, 'phase'), \
                     patch.object(experiment.subprocess, 'check_output', return_value='reviewed_commit'):
                    experiment.main()
            self.assertEqual(calls, expected)

    def test_endpoints_preserve_exact_original_arrays(self):
        sim = np.random.default_rng(3).integers(0, 256, (3, 168, 224), dtype=np.uint8)
        converted = 255 - sim
        self.assertIs(mix_rgb(sim, converted, 1), sim)
        self.assertIs(mix_rgb(sim, converted, 0), converted)
        before = converted.copy()
        mixed = mix_rgb(sim, converted, .25)
        self.assertFalse(np.array_equal(mixed, sim))
        np.testing.assert_array_equal(converted, before)

    def test_blend_is_uint8_and_rejects_invalid_weight(self):
        sim, converted = np.full((3, 2, 2), 240, np.uint8), np.full((3, 2, 2), 40, np.uint8)
        np.testing.assert_array_equal(mix_rgb(sim, converted, .25), np.full_like(sim, 90))
        for value in (-1, 2, float("nan")):
            with self.assertRaises(ValueError):
                mix_rgb(sim, converted, value)

    def test_contact_or_height_alone_is_not_a_grasp(self):
        lift = SustainedLift()
        for t in (0, .1, .3):
            lift.update(t, lift_m=.1, opposed_contact=False, support_contact=False)
        self.assertIsNone(lift.first)
        for t in (.4, .5, .7):
            lift.update(t, lift_m=.1, opposed_contact=True, support_contact=True)
        self.assertIsNone(lift.first)
        for t in (.8, .9, 1.01):
            lift.update(t, lift_m=.1, opposed_contact=True, support_contact=False)
        self.assertAlmostEqual(lift.first["start_s"], .8)


if __name__ == "__main__":
    unittest.main()

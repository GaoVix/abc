"""Actual CPU MuJoCo rendering checks for intervention and geometry isolation."""
import os
os.environ.setdefault("MUJOCO_GL", "osmesa")
import unittest

import numpy as np
import torch

from abc_minimal.cape import observation_plucker
from scripts.dit_scene_perturbations import CONDITIONS, Scene
from scripts.audit_dit_scene_perturbations import normalized_masks


class SceneTests(unittest.TestCase):
    def test_rendered_interventions_restore_state_and_preserve_other_inputs(self):
        for seed in (0, 1, 2):
            scene = Scene(seed, "sim load the plates into the dish rack")
            try:
                baseline, _, baseline_details = scene.observation("clean")
                rays = observation_plucker(baseline, ("left", "right"), "cpu", "top_average", np.eye(4))
                for condition in CONDITIONS:
                    obs, segmentation, details = scene.observation(condition)
                    masks = normalized_masks(segmentation)
                    for camera, groups in masks.items():
                        valid = sum(groups.values())
                        self.assertEqual(int((valid > .999).sum()), 168 * 224)
                        if condition in ("clean", "repeat", "language"):
                            np.testing.assert_array_equal(obs["images"][camera], baseline["images"][camera])
                        if condition in ("camera", "sensor") and camera != "top":
                            np.testing.assert_array_equal(obs["images"][camera], baseline["images"][camera])
                        if condition == "background":
                            foreground = ~segmentation[camera]["background"]
                            np.testing.assert_array_equal(obs["images"][camera][:, foreground], baseline["images"][camera][:, foreground])
                    if condition != "robot_init":
                        np.testing.assert_array_equal(obs["state"], baseline["state"])
                    else:
                        self.assertAlmostEqual(float(np.linalg.norm(obs["state"] - baseline["state"])), np.sqrt(.02), places=6)
                    if condition in ("camera", "layout", "robot_init", "background", "lighting", "sensor"):
                        self.assertTrue(any(np.any(obs["images"][c] != baseline["images"][c]) for c in obs["images"]))
                    if condition in ("camera", "layout", "robot_init"):
                        self.assertGreaterEqual(details["minimum_contact_distance"], baseline_details["minimum_contact_distance"] - 1e-6)
                    changed_rays = observation_plucker(obs, ("left", "right"), "cpu", "top_average", np.eye(4))
                    if condition in ("camera", "robot_init"):
                        self.assertTrue(any(not torch.equal(rays[c], changed_rays[c]) for c in rays))
                    else:
                        for camera in rays:
                            torch.testing.assert_close(rays[camera], changed_rays[camera], rtol=0, atol=0)
                    if condition == "language":
                        self.assertNotEqual(obs["prompt"], baseline["prompt"])
                again, _, _ = scene.observation("clean")
                for camera in baseline["images"]:
                    np.testing.assert_array_equal(again["images"][camera], baseline["images"][camera])
            finally:
                scene.close()


if __name__ == "__main__":
    unittest.main()

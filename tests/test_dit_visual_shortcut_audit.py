"""Audit must measure the real attention path without changing DiT inference."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from abc_minimal.config import DiTConfig
from abc_minimal.dit import DiTPolicy
from abc_minimal.preprocess import NORM_PRESETS
from scripts.audit_dit_visual_shortcuts import (
    ActionImageAttention, VARIANTS, action_metrics, attention_metrics,
    attention_weights, js_divergence, load_sample, parser, perturb_images, save_sheet,
    sample_masks, selected_frames, valid_pixels, validation_roots,
)


class AttentionAuditTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)

    def model_batch(self, cape=False):
        config = DiTConfig(hidden_size=32, depth=2, num_heads=4, mlp_ratio=2,
                           vit_embed_dim=32, vit_depth=1, vit_num_heads=4,
                           vision_pool_num_queries=2, vision_pool_num_heads=4,
                           chunk_length=4, task_embed_dim=8, use_cape=cape,
                           cape_camera_keys=("left", "right"))
        model = DiTPolicy(config).eval()
        batch = dict(state=torch.randn(1, 14), actions=torch.randn(1, 4, 14),
                     task_vec_clip=torch.randn(1, 8),
                     images={c: torch.randn(1, 3, 32, 32) for c in config.camera_keys})
        if cape:
            batch["plucker"] = {c: torch.randn(1, 6, 32, 32) for c in config.cape_cameras}
        return model, batch

    def test_qk_recorder_matches_pytorch_multihead_attention(self):
        module = torch.nn.MultiheadAttention(16, 4, batch_first=True).eval()
        query, key = torch.randn(2, 5, 16), torch.randn(2, 7, 16)
        with torch.no_grad():
            _, expected = module(query, key, key, need_weights=True)
            actual = attention_weights(module, query, key)
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)

    def test_real_dit_samplers_outputs_and_parameters_are_bit_identical(self):
        for cape in (False, True):
            for prefix in (0, 1):
                with self.subTest(cape=cape, prefix=prefix), torch.no_grad():
                    model, batch = self.model_batch(cape)
                    before = {k: v.clone() for k, v in model.state_dict().items()}
                    noise = torch.randn_like(batch["actions"])
                    def sample():
                        if prefix:
                            return model.sample_actions_rtc(batch, batch["actions"], prefix,
                                                            num_steps=2, noise=noise.clone())
                        return model.sample_actions(batch, num_steps=2, noise=noise.clone())
                    original = sample()
                    with ActionImageAttention(model, start=prefix, stop=3) as recorder:
                        observed = sample()
                    self.assertTrue(torch.equal(original, observed))
                    weights = recorder.result()
                    self.assertEqual(recorder.calls, 4)
                    self.assertAlmostEqual(sum(w.sum() for w in weights.values()), 1., places=6)
                    self.assertTrue(all(w.shape == (5,) for w in weights.values()))
                    for key, value in model.state_dict().items():
                        self.assertTrue(torch.equal(value, before[key]), key)
                    self.assertFalse(model.blocks[0].cross_attn._forward_pre_hooks)

    def test_composition_preserves_camera_query_order_and_cls_mass(self):
        model, _ = self.model_batch()
        recorder = ActionImageAttention(model)
        recorder.calls = 1
        recorder.action_sum = torch.tensor([.1, .2, .1, .1, .2, .3])
        pool = torch.tensor([[.5, .5, 0, 0, 0], [.1, 0, .3, .3, .3]])
        recorder.pool = {c: pool for c in model.camera_keys}
        result = recorder.result()
        for index, camera in enumerate(model.camera_keys):
            expected = recorder.action_sum[2 * index:2 * index + 2] @ pool
            np.testing.assert_array_equal(result[camera], expected.numpy())
        self.assertAlmostEqual(result["top"][0], .07, places=6)
        self.assertAlmostEqual(result["right"].sum(), .5, places=6)

    def test_hook_cleanup_on_failure_and_mask_rejection(self):
        model, _ = self.model_batch()
        with self.assertRaisesRegex(ValueError, "masked attention"):
            with ActionImageAttention(model) as recorder:
                recorder._check_masks((), {"attn_mask": torch.zeros(1)})
        self.assertFalse(model.blocks[0].cross_attn._forward_pre_hooks)
        self.assertFalse(model.apool["top"].attention._forward_pre_hooks)

    def test_photometric_pairs_keep_padding_and_original_inputs_unchanged(self):
        for preset in ("imagenet", "clip"):
            with self.subTest(preset=preset):
                mask = valid_pixels(torch.ones(3, 168, 224))
                self.assertEqual(mask.sum(), 168 * 224)
                mean, std = NORM_PRESETS[preset]
                rgb = torch.zeros(3, 224, 224)
                rgb[:, mask] = .4
                image = (rgb - mean) / (std + 1e-6)
                saved = image.clone()
                for variant in VARIANTS:
                    output = perturb_images({"top": image}, {"top": mask}, preset, variant, 11)["top"]
                    self.assertTrue(torch.equal(output[:, ~mask], image[:, ~mask]))
                    self.assertTrue(torch.equal(image, saved))
                    if variant in ("clean", "repeat"):
                        self.assertTrue(torch.equal(output, image))
                    if variant == "sensor_noise":
                        repeat = perturb_images({"top": image}, {"top": mask}, preset, variant, 11)["top"]
                        self.assertTrue(torch.equal(output, repeat))

    def test_padding_and_cls_are_not_mislabelled_as_task_regions(self):
        mask = torch.zeros(32, 32, dtype=torch.bool)
        mask[:16] = True
        weights = {"top": np.array([.2, .1, .2, .3, .2], np.float32)}
        metrics = attention_metrics(weights, {"top": mask}, (2, 2))["top"]
        self.assertAlmostEqual(metrics["cls_mass"], .2, places=6)
        self.assertAlmostEqual(metrics["letterbox_mass_fractional_patch_area"], .5, places=6)
        self.assertAlmostEqual(metrics["camera_mass"], 1., places=6)
        with self.assertRaisesRegex(ValueError, "refusing a guessed reshape"):
            attention_metrics(weights, {"top": mask}, (14, 14))

    def test_exported_letterbox_comes_from_recorded_source_size_or_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / "episode_metadata.json"
            metadata.write_text(json.dumps({"source_camera_resolutions": {"top": [640, 480]}}))
            raw = {"top": torch.zeros(3, 224, 224)}
            mask = sample_masks(root, raw)["top"]
            self.assertEqual(int(mask.sum()), 168 * 224)
            metadata.write_text("{}")
            with self.assertRaisesRegex(ValueError, "refusing to guess letterbox"):
                sample_masks(root, raw)
            (root / "camera_parameters.json").write_text("{}")
            directions = torch.zeros(1, 3, 224, 224)
            directions[0, 2, 28:196] = 1
            with patch("abc_minimal.camera_parameters.load_camera_parameters",
                       return_value=({"camera_keys": ["top"]}, None)), \
                 patch("abc_minimal.camera_parameters.load_camera_directions", return_value=directions):
                torch.testing.assert_close(sample_masks(root, raw)["top"], mask)

    def test_joint_gripper_units_and_immutable_prefix(self):
        base = np.zeros((4, 14))
        changed = base.copy()
        changed[0] = 100
        changed[1:, 0] = np.pi / 180
        changed[1:, [6, 13]] = .2
        stats = dict(mean=np.zeros(14), std=np.ones(14) - 1e-6)
        result = action_metrics(changed, base, base, stats, 1, 4)
        self.assertAlmostEqual(result["joint_delta_max_deg"], 1.)
        self.assertAlmostEqual(result["joint_delta_rms_deg"], 1 / np.sqrt(12))
        self.assertAlmostEqual(result["gripper_delta_rms_native"], .2)

    def cape_sample_fixture(self, folder):
        from abc_minimal.camera_parameters import clear_camera_parameter_caches
        clear_camera_parameter_caches()
        self.addCleanup(clear_camera_parameter_caches)
        keys = ("top", "left", "right")
        rows = np.arange(10 * 28, dtype=np.float64).reshape(10, 28) / 1000
        rows.tofile(folder / "states_actions.bin")
        (folder / "episode_metadata.json").write_text(json.dumps({"cameras": keys}))
        calibration = dict(height=32, width=64, K=[[40, 0, 32], [0, 40, 16], [0, 0, 1]],
                           distortion_model="none", D=[0] * 5, pixel_center=.5)
        description = dict(version=4, convention="opencv", reference_frame="top",
                           camera_keys=keys, ray_image_size=[32, 32],
                           cameras={c: calibration for c in keys})
        (folder / "camera_parameters.json").write_text(json.dumps(description))
        dtype = np.dtype([("state", "<f8", (14,)), ("camera_to_world", "<f4", (3, 4, 4))])
        frames = np.zeros(10, dtype=dtype)
        frames["state"] = rows[:, :14]
        frames["camera_to_world"] = np.eye(4)
        np.save(folder / "camera_parameters.npy", frames)
        directions = np.zeros((3, 3, 32, 32), np.float32)
        directions[:, 2, 8:24] = 1
        np.save(folder / "camera_directions.npy", directions)
        config = DiTConfig(use_cape=True, cape_camera_keys=("left", "right"),
                           cape_reference_frame="top_average", chunk_length=4)
        stats = {name: dict(mean=np.zeros(14), std=np.ones(14)) for name in ("state", "actions")}
        episode = (folder, 10, 7, keys, "task", ((0, "load plates"),))
        raw = {c: torch.full((3, 32, 32), .5) for c in keys}
        average_inverse = np.eye(4)
        average_inverse[:3, 3] = [-.2, .1, -.9]
        return rows, config, stats, episode, raw, average_inverse

    def test_actual_sample_reuses_aligned_rows_calibration_and_checkpoint_mean(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            rows, config, stats, episode, raw, average = self.cape_sample_fixture(folder)
            with patch("abc_minimal.dataloader.decode_frame", return_value=raw):
                sample, masks = load_sample(episode, 2, config, stats, average)
            np.testing.assert_allclose(sample["state"], rows[2, :14] / (1 + 1e-6), atol=1e-8)
            np.testing.assert_allclose(sample["actions"], rows[2:6, 14:] / (1 + 1e-6), atol=1e-8)
            self.assertEqual(sample["prompt"], "load plates")
            self.assertEqual(set(sample["plucker"]), {"left", "right"})
            np.testing.assert_allclose(sample["plucker"]["left"][:, 112, 112],
                                       [.1, .2, 0, 0, 0, 1], atol=1e-6)
            self.assertTrue(all(0 < mask.sum() < 224 ** 2 for mask in masks.values()))

    def test_missing_calibration_and_misaligned_states_fail_instead_of_falling_back(self):
        from abc_minimal.camera_parameters import clear_camera_parameter_caches
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            rows, config, stats, episode, raw, average = self.cape_sample_fixture(folder)
            rows[2, 0] += .1
            rows.tofile(folder / "states_actions.bin")
            with patch("abc_minimal.dataloader.decode_frame", return_value=raw):
                with self.assertRaisesRegex(ValueError, "cached state differs"):
                    load_sample(episode, 2, config, stats, average)
                (folder / "camera_parameters.json").unlink()
                clear_camera_parameter_caches()
                with self.assertRaisesRegex(ValueError, "parameters missing"):
                    load_sample(episode, 2, config, stats, average)

    def test_js_uses_camera_mass_and_keeps_nonspatial_cls(self):
        a = {"top": np.array([.2, .3]), "left": np.array([.1, .4])}
        b = {"top": np.array([.1, .4]), "left": np.array([.2, .3])}
        self.assertAlmostEqual(js_divergence(a, a), 0.)
        self.assertGreater(js_divergence(a, b), 0.)
        self.assertAlmostEqual(js_divergence(a, b), js_divergence(b, a))

    def test_stratified_samples_are_reproducible_and_in_bounds(self):
        episodes = [(Path(str(i)), 31, 2, (), "", ()) for i in range(10)]
        first = list(selected_frames(episodes, 4, 3, 0))
        self.assertEqual(first, list(selected_frames(episodes, 4, 3, 0)))
        self.assertEqual(len({e[0] for e, _ in first}), 4)
        self.assertTrue(all(0 <= frame < e[2] for e, frame in first))
        with self.assertRaisesRegex(ValueError, "no usable"):
            list(selected_frames([], 4, 3, 0))

    def test_source_roots_come_from_selected_checkpoint_and_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ("old/val_real", "old/val_sim", "physical/val_sim"):
                (root / folder).mkdir(parents=True)
            ckpt = {"train_config": {"cache_root": str(root / "old")}}
            result = validation_roots(ckpt, {"sim": str(root / "physical")}, ["val_real", "val_sim"])
            self.assertEqual(result["val_real"], root / "old/val_real")
            self.assertEqual(result["val_sim"], root / "physical/val_sim")
            with self.assertRaisesRegex(ValueError, "not a directory"):
                validation_roots(ckpt, {"sim": str(root / "missing")}, ["val_sim"])

    def test_cli_requires_an_explicit_model_and_sheet_has_fixed_dimensions(self):
        args = parser().parse_args(["--checkpoint", "/model/100000.pt", "--output-dir", "/out"])
        self.assertEqual(str(args.checkpoint), "/model/100000.pt")
        self.assertEqual(args.prefix_length, 4)
        images = {"top": torch.zeros(3, 32, 32)}
        weights = {"top": np.full(5, .2, np.float32)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attention.png"
            save_sheet(path, [("clean", images, weights)], {"top": torch.ones(32, 32, dtype=torch.bool)}, "imagenet")
            from PIL import Image
            with Image.open(path) as image:
                self.assertEqual(image.size, (224, 250))


if __name__ == "__main__":
    unittest.main()

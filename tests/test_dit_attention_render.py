"""Plotting controls must expose scale changes without altering audit arrays."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from scripts.render_dit_attention_comparison import (
    CONDITIONS, jet, overlay, pixel_attention, run, scale_attention,
)


class RenderTests(unittest.TestCase):
    def test_palette_and_probability_grid(self):
        np.testing.assert_array_equal(jet(np.array([0., 1.])),
                                      [[0, 0, .5], [.5, 0, 0]])
        vector = np.r_[.8, np.full(196, .2 / 196)].astype(np.float32)
        result = pixel_attention(vector, (224, 224))
        np.testing.assert_allclose(result, .2 / 196, atol=1e-8)
        with self.assertRaisesRegex(ValueError, "CLS"):
            pixel_attention(np.zeros(196), (224, 224))

    def test_relative_and_shared_scales_have_different_meanings(self):
        heat = np.array([[1., 2.], [3., 100.]])
        mask = np.array([[True, True], [True, False]])
        relative, limits = scale_attention(heat, mask, "relative", 10.)
        self.assertEqual(limits, (1., 3.))
        np.testing.assert_array_equal(relative[mask], [0, .5, 1])
        shared, limits = scale_attention(heat, mask, "shared_probability", 10.)
        self.assertEqual(limits, (0., 10.))
        np.testing.assert_allclose(shared[mask], [.1, .2, .3])
        constant, _ = scale_attention(np.ones((2, 2)), mask, "relative", 10.)
        np.testing.assert_array_equal(constant, 0)

    def test_overlay_keeps_padding_and_original_arrays_exact(self):
        rgb = np.full((2, 2, 3), .4)
        heat = np.array([[.1, .2], [.3, .8]])
        saved_rgb, saved_heat = rgb.copy(), heat.copy()
        mask = np.array([[True, True], [True, False]])
        result, _ = overlay(rgb, heat, mask, "relative", .8)
        np.testing.assert_array_equal(result[~mask], rgb[~mask])
        np.testing.assert_array_equal(rgb, saved_rgb)
        np.testing.assert_array_equal(heat, saved_heat)

    def fixture(self, root):
        report = root / "report"
        report.mkdir()
        model = dict(vision_backbone="dinov3", camera_keys=["top", "left", "right"])
        (report / "metadata.json").write_text(json.dumps(dict(
            status="complete", model_config=model, checkpoint="/selected/state_only/100000.pt",
            diffusion_steps=10, prefix_length=4, execute_steps=15)))
        for index, split in enumerate(("val_real", "val_sim")):
            episode = root / f"source_{index}"
            episode.mkdir()
            sizes = {c: [640, 480] for c in model["camera_keys"]}
            (episode / "episode_metadata.json").write_text(json.dumps(
                dict(source_camera_resolutions=sizes)))
            folder = report / f"{split}_{index:04}"
            folder.mkdir()
            arrays, variants = {}, {}
            for number, condition in enumerate(CONDITIONS):
                by_camera = {}
                for camera in model["camera_keys"]:
                    arrays[f"{condition}_{camera}_normalized_rgb"] = np.zeros((3, 224, 224), np.float32)
                    attention = np.full(197, .001, np.float32)
                    attention[0] = .1
                    attention[80] = .002 * (number + 1)
                    arrays[f"{condition}_{camera}_attention_cls_patches"] = attention
                    by_camera[camera] = dict(camera_mass=float(attention.sum()), cls_mass=.1)
                variants[condition] = dict(joint_delta_rms_deg=float(number),
                                           attention_by_camera=by_camera)
            np.savez_compressed(folder / "arrays.npz", **arrays)
            (folder / "metrics.json").write_text(json.dumps(dict(
                split=split, episode=str(episode), frame=100, variants=variants)))
        return report

    def test_cpu_end_to_end_reuses_all_arrays_and_records_one_shared_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = self.fixture(root)
            # A case not selected for the overview must still set the shared
            # scale. This catches accidentally normalizing each displayed map.
            extra = report / "val_real_0002"
            extra.mkdir()
            source = report / "val_real_0000"
            record = json.loads((source / "metrics.json").read_text())
            record["frame"] = 200
            record["variants"]["blur"]["joint_delta_rms_deg"] = 0
            (extra / "metrics.json").write_text(json.dumps(record))
            with np.load(source / "arrays.npz", allow_pickle=False) as archive:
                arrays = {k: archive[k].copy() for k in archive.files}
            arrays["clean_top_attention_cls_patches"][80] = .2
            np.savez_compressed(extra / "arrays.npz", **arrays)
            files = list(report.rglob("*"))
            hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
            output = root / "rendered"
            run(report, output)
            receipt = json.loads((output / "render_metadata.json").read_text())
            self.assertEqual(receipt["shared_scale_sample_count"], 3)
            self.assertEqual(len(receipt["selected_samples"]), 2)
            self.assertNotIn(extra.name, receipt["selected_samples"])
            self.assertGreater(receipt["shared_probability_max"], .15)
            self.assertEqual(len(list(output.glob("*.png"))), 6)
            for name, entries in receipt["scales"].items():
                if "shared_probability" in name:
                    self.assertTrue(all(v["low"] == 0 and v["high"] == receipt["shared_probability_max"] for v in entries))
                with Image.open(output / name) as image:
                    self.assertEqual(image.width, 1579)
                    self.assertEqual(image.height, 1276)
            for path, value in hashes.items():
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), value)
            with self.assertRaisesRegex(ValueError, "new or empty"):
                run(report, output)


if __name__ == "__main__":
    unittest.main()

"""Causal memory, output routing and episode isolation without model weights."""
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from abc_minimal.config import RobotDLSSConfig, SimEvalConfig
from abc_minimal.robotdlss import OfficialMemorySession, RobotDLSSEnv, instance_lookup, pad_view_preserving_fov, validate_robotdlss_config


class Bank:
    def __init__(self):
        self.entries = []

    def read(self, _time, _pose):
        return dict(entries=self.entries.copy()) if self.entries else None

    def offer(self, token, _grid, stamp, _pose):
        self.entries.append(dict(t=stamp, token=token))


class Reader:
    def new_bank(self):
        return Bank()

    def camera_of(self, group, row):
        return group["cam_c2w"][row, 0]

    def grid_of_view(self, group):
        return tuple(group["src_rgb"].shape[-2:])


class Generator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mem_reader = Reader()
        self.calls = []

    def forward(self, src, _feat, _grid, *, context=None, cached=None, store=None, **kwargs):
        roles = [c["role"] for c in (context or [])]
        self.calls.append((roles, cached is not None, bool(kwargs.get("memory"))))
        value = src * 0.5 + (0.1 if "prev" in roles else 0)
        if store is not None:
            store.append(dict(anchor=src.clone()))
        return value, None, value.mean(dim=(2, 3))


class Model:
    def __init__(self):
        from robotdlss._core.model_temporal import TemporalModel
        self._call_generator = TemporalModel._call_generator.__get__(self)
        self.generator = Generator()
        self._text = dict(plan=None)

    def text_plan(self, batch):
        return batch, None

    def aligned_frames(self, _batch):
        return {}

    def encode(self, batch):
        keys = list(batch["views"])
        return dict(keys=keys,
            src_features=[torch.zeros(g["src_rgb"].shape[0], 1, 1) for g in batch["views"].values()],
            shapes=[tuple(s // 16 for s in g["src_rgb"].shape[-2:]) for g in batch["views"].values()])


class Renderer:
    speed = "reference"
    device = torch.device("cpu")

    def __init__(self):
        self._model = Model()


def views(value=100):
    from robotdlss import View
    return [View(np.full((1, 24, 32, 3), value, np.uint8),
                 depth=np.ones((1, 24, 32), np.float32), ids=np.zeros((1, 24, 32), np.uint8),
                 focal=20., cam_to_world=np.eye(4), name=n, static=n == "top")
            for n in ("top", "left", "right")]


class RobotDLSSMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.refs = Path(self.tmp.name)
        Image.new("RGB", (24, 24), "gray").save(self.refs / "overview.png")
        (self.refs / "refs.json").write_text(json.dumps(dict(refs=[dict(file="overview.png", kind="overview")])))

    def tearDown(self):
        self.tmp.cleanup()

    def test_second_frame_reads_first_without_replaying_and_reset_isolates(self):
        renderer = Renderer()
        session = OfficialMemorySession(renderer, str(self.refs), max_frames=3, short_side=32)
        try:
            first, a = session.render(views(), 0.)
            second, b = session.render(views(), .374)
            _, c = session.render(views(110), 1.394)
            self.assertEqual(len(renderer._model.generator.calls), 4)  # first anchor+output, then one each
            for name in first:
                self.assertGreater(float(second[name].mean()), float(first[name].mean()))
                self.assertEqual(b["generator_context"][name]["context_roles"], ["prev"])
                self.assertTrue(b["generator_context"][name]["cached_anchor"])
                self.assertTrue(b["generator_context"][name]["memory_supplied"])
                self.assertEqual(b["banks"][name]["times"][0], 0.)
            self.assertEqual(a["previous_time_s"], None)
            self.assertEqual(b["previous_time_s"], 0.)
            self.assertEqual(c["previous_time_s"], .374)
        finally:
            session.close()
        self.assertFalse(session._thread.is_alive())
        self.assertEqual(len(renderer._model.generator._forward_hooks), 0)
        new = OfficialMemorySession(renderer, str(self.refs), max_frames=1, short_side=32)
        try:
            _, d = new.render(views(), 0.)
            self.assertEqual(d["banks"]["top"]["times"], [0.])
            self.assertFalse(d["generator_context"]["top"]["memory_supplied"])
        finally:
            new.close()

    def test_timestamp_and_horizon_errors_do_not_hang_close(self):
        session = OfficialMemorySession(Renderer(), str(self.refs), max_frames=2, short_side=32)
        try:
            session.render(views(), 0.)
            with self.assertRaisesRegex(ValueError, "timestamps"):
                session.render(views(), 0.)
            session.render(views(), 1.)
            with self.assertRaisesRegex(RuntimeError, "horizon"):
                session.render(views(), 2.)
        finally:
            session.close()

    def test_worker_error_propagates_and_removes_hook(self):
        renderer = Renderer()
        session = OfficialMemorySession(renderer, str(self.refs), max_frames=2, short_side=32)
        bad = views()
        bad[0].static = False
        with self.assertRaisesRegex(RuntimeError, "static top"):
            session.render(bad, 0.)
        session.close()
        self.assertFalse(session._thread.is_alive())
        self.assertFalse(renderer._model.generator._forward_hooks)

    def test_online_pixels_match_official_public_render(self):
        from robotdlss import RobotDLSS, View
        renderer = Renderer()
        stamps = [0., .374, 1.394]
        source = views()
        whole = [View(np.repeat(v.rgb, 3, axis=0), depth=np.repeat(v.depth, 3, axis=0),
                      ids=np.repeat(v.ids, 3, axis=0), focal=v.focal,
                      cam_to_world=v.cam_to_world, static=v.static, name=v.name) for v in source]
        public = RobotDLSS(renderer._model, None, "reference", renderer.device, {})
        expected = public.render(whole, str(self.refs), times=stamps, short_side=32,
                                 convention="opengl", temporal=True, memory=True, pad_to=0)
        session = OfficialMemorySession(renderer, str(self.refs), max_frames=3, short_side=32)
        try:
            for index, stamp in enumerate(stamps):
                actual, _ = session.render(views(), stamp)
                for name in actual:
                    np.testing.assert_array_equal(actual[name], expected[name][index])
        finally:
            session.close()


class ObservationTests(unittest.TestCase):
    def test_instance_ids_ignore_nested_plate_asset_body_names(self):
        import mujoco
        xml = '<mujoco><worldbody>'
        for root in ('left_arm', 'right_arm', 'dishrack', 'plate', 'plate_1', 'plate_2'):
            child = 'plate_0_plate_0_model' if root == 'plate' else root + '_mesh'
            xml += f'<body name="{root}"><body name="{child}"><geom name="{root}_geom" type="sphere" size=".01"/></body></body>'
        xml += '</worldbody></mujoco>'
        model = mujoco.MjModel.from_xml_string(xml)
        lookup, mapping = instance_lookup(model)
        self.assertEqual([mapping[n] for n in ('plate', 'plate_1', 'plate_2')], [11, 12, 13])
        self.assertEqual([int(lookup[model.geom(n + '_geom').id]) for n in ('left_arm', 'dishrack', 'plate')], [1, 10, 11])

    def test_raw_transform_precedes_only_pillow_resize_and_preserves_metadata(self):
        from types import SimpleNamespace
        from abc_minimal.sim_env import SimTaskEnv
        native = object.__new__(SimTaskEnv)
        native.width, native.height = 224, 168
        native.camera_keys = ("top", "left", "right")
        native.camera_geometry = True
        native.spec = SimpleNamespace(name="dishrack")
        native.env = SimpleNamespace(model=None, data=SimpleNamespace(time=2.))
        raw = {n: np.full((3, 768, 1024), 19, np.uint8) for n in native.camera_keys}
        wrapper = object.__new__(RobotDLSSEnv)
        wrapper._env = native
        wrapper._origin, wrapper._last_stamp = 2., None
        wrapper._last_frames = wrapper._last_info = None
        wrapper._log = io.StringIO()
        wrapper.config = RobotDLSSConfig(save_frames=False)
        events, calls = [], []

        def capture(images):
            events.append("convert")
            self.assertIs(images["top"], raw["top"])
            self.assertEqual(images["top"].shape, (3, 768, 1024))
            wrapper._image_geometry = {n: dict(pillow_box=[8/3, 0, 688-8/3, 512]) for n in native.camera_keys}
            return None

        def render(_views, stamp):
            calls.append(stamp)
            frames = {n: np.full((512, 688, 3), 123, np.uint8) for n in native.camera_keys}
            return frames, dict(frame=0, previous_time_s=None, generator_context={}, banks={},
                                intrinsics={n: np.eye(3) for n in frames})

        original_resize = Image.Image.resize
        def resize(image, size, *args, **kwargs):
            events.append("resize")
            self.assertEqual(image.size, (688, 512))
            self.assertEqual(size, (224, 168))
            return original_resize(image, size, *args, **kwargs)

        wrapper._views = capture
        wrapper._session = SimpleNamespace(render=render)
        native.policy_image_transform = wrapper._convert_images
        state = np.arange(14, dtype=np.float32)
        k = {n: np.array([[100, 0, 112], [0, 100, 84], [0, 0, 1]], np.float32) for n in native.camera_keys}
        poses = {n: np.eye(4) for n in native.camera_keys}
        geometry = dict(camera_intrinsics=k, camera_to_world=poses, arm_base_to_world={"left_arm": np.eye(4)},
                        camera_reference_frame="left_arm")
        with patch("abc_minimal.cape.mujoco_camera_geometry", return_value=geometry), patch.object(Image.Image, "resize", resize):
            result = native._policy_obs(dict(images=raw, state=state, prompt="sim task"))
        self.assertEqual(events, ["convert", "resize", "resize", "resize"])
        self.assertEqual(calls, [0.])
        self.assertIs(result["state"], state)
        for name, value in geometry.items():
            self.assertIs(result[name], value)  # includes unchanged CaPE intrinsics
        self.assertEqual(result["prompt"], "sim task")
        self.assertEqual(result["images"]["top"].shape, (3, 168, 224))
        self.assertTrue((result["images"]["top"] == 123).all())
        # Same timestamp: output is reused without another official inference.
        wrapper._convert_images(raw)
        self.assertEqual(calls, [0.])
        self.assertTrue((raw["top"] == 19).all())

    def test_disabled_resize_is_pixel_identical_and_debug_does_not_advance_memory(self):
        from types import SimpleNamespace
        from abc_minimal.sim_env import SimTaskEnv
        env = object.__new__(SimTaskEnv)
        env.width, env.height = 224, 168
        env.camera_keys = ("top", "left", "right")
        env.spec = SimpleNamespace(name="dishrack")
        env.policy_image_transform = None
        rng = np.random.default_rng(4)
        raw = {n: rng.integers(0, 256, (3, 768, 1024), dtype=np.uint8) for n in env.camera_keys}
        result = env._camera_images(raw, for_policy=True)
        for n, image in raw.items():
            expected = np.asarray(Image.fromarray(image.transpose(1, 2, 0)).resize((224, 168))).transpose(2, 0, 1)
            np.testing.assert_array_equal(result[n], expected)
        env.policy_image_transform = lambda _: self.fail("Debug rendering must not advance RobotDLSS memory")
        env._camera_images(raw)  # debug path

    def test_padding_preserves_native_pixels_and_original_cape_intrinsics(self):
        from robotdlss import View
        from robotdlss._core import batching as R
        raw = np.random.default_rng(0).integers(0, 256, (1, 768, 1024, 3), dtype=np.uint8)
        view = View(raw, depth=np.ones((1, 768, 1024), np.float32),
                    ids=np.ones((1, 768, 1024), np.uint8), focal=700., cam_to_world=np.eye(4), name="top", static=True)
        for short in (256, 384, 512):
            padded, g = pad_view_preserving_fov(view, short)
            left, top, right, bottom = g["padding_ltrb"]
            ph, pw = g["padded_hw"]
            np.testing.assert_array_equal(padded.rgb[:, top:top+768, left:left+1024], raw)
            self.assertEqual((ph / pw), (g["bucket_hw"][0] / g["bucket_hw"][1]))
            self.assertIs(padded.cam_to_world, view.cam_to_world)
            self.assertEqual(padded.focal, 700.)
            window = R.center_window((ph, pw), g["bucket_hw"])
            self.assertEqual((window.x0, window.y0, window.w, window.h), (0., 0., 1., 1.))
            k, _ = R.view_camera(window, (ph, pw), g["bucket_hw"], 700., np.zeros(3), np.eye(3))
            k[:2, 2] += .5  # official integer centers -> CaPE pixel edges
            x0, y0, x1, y1 = g["pillow_box"]
            k[0, 2] -= x0
            k[1, 2] -= y0
            k[0] *= 224 / (x1-x0)
            k[1] *= 168 / (y1-y0)
            np.testing.assert_allclose(k, [[700*224/1024, 0, 112], [0, 700*168/768, 84], [0, 0, 1]], atol=2e-5)
            if short == 512:
                self.assertEqual(g["padding_ltrb"], [4, 0, 4, 0])
                self.assertEqual(g["padded_hw"], [768, 1032])

    def test_disabled_default_and_rejects_shared_episode_memory(self):
        config = SimEvalConfig(checkpoint="unused")
        self.assertFalse(config.robotdlss.enabled)
        self.assertEqual(validate_robotdlss_config(config, ()), [])
        config = replace(config, task="dishrack", parallel_worlds=10,
                         robotdlss=RobotDLSSConfig(enabled=True))
        self.assertTrue(any("parallel-worlds 0" in x for x in validate_robotdlss_config(config, ("top", "left", "right"))))


if __name__ == "__main__":
    unittest.main()

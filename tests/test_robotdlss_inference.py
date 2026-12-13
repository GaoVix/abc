"""Causal memory, output routing and episode isolation without model weights."""
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from abc_minimal.config import RobotDLSSConfig, SimEvalConfig
from abc_minimal.robotdlss import OfficialMemorySession, RobotDLSSEnv, instance_lookup, validate_robotdlss_config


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

    def test_only_images_and_matching_intrinsics_change_and_duplicate_is_cached(self):
        from types import SimpleNamespace
        wrapper = object.__new__(RobotDLSSEnv)
        wrapper._env = SimpleNamespace(width=8, height=6, camera_keys=("top", "left", "right"),
                                     env=SimpleNamespace(data=SimpleNamespace(time=2.)))
        wrapper._origin = 2.
        wrapper._last_stamp = wrapper._last_frames = wrapper._last_info = None
        wrapper._log = io.StringIO()
        wrapper.config = RobotDLSSConfig(save_frames=False)
        wrapper._views = lambda: None
        calls = []

        def render(_views, stamp):
            calls.append(stamp)
            frames = {n: np.full((12, 16, 3), 123, np.uint8) for n in wrapper._env.camera_keys}
            k = np.array([[20, 0, 7.5], [0, 22, 5.5], [0, 0, 1]], np.float32)
            return frames, dict(frame=0, previous_time_s=None, generator_context={}, banks={},
                                intrinsics={n: k for n in frames})

        wrapper._session = SimpleNamespace(render=render)
        obs = dict(state=np.arange(14), prompt="sim task", camera_to_world={"top": np.eye(4)},
                   camera_intrinsics={n: np.eye(3) for n in wrapper._env.camera_keys},
                   images={n: np.zeros((3, 6, 8), np.uint8) for n in wrapper._env.camera_keys})
        a = wrapper._convert(obs)
        wrapper._convert(obs)
        self.assertEqual(calls, [0.])
        self.assertIs(a["state"], obs["state"])
        self.assertIs(a["camera_to_world"], obs["camera_to_world"])
        self.assertEqual(a["prompt"], obs["prompt"])
        self.assertEqual(a["images"]["top"].shape, (3, 6, 8))
        self.assertTrue((a["images"]["top"] == 123).all())
        self.assertTrue((obs["images"]["top"] == 0).all())
        np.testing.assert_array_equal(a["camera_intrinsics"]["top"], [[10, 0, 4], [0, 11, 3], [0, 0, 1]])

    def test_disabled_default_and_rejects_shared_episode_memory(self):
        config = SimEvalConfig(checkpoint="unused")
        self.assertFalse(config.robotdlss.enabled)
        self.assertEqual(validate_robotdlss_config(config, ()), [])
        config = replace(config, task="dishrack", parallel_worlds=10,
                         robotdlss=RobotDLSSConfig(enabled=True))
        self.assertTrue(any("parallel-worlds 0" in x for x in validate_robotdlss_config(config, ("top", "left", "right"))))


if __name__ == "__main__":
    unittest.main()

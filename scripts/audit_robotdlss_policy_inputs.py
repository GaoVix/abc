"""Run the real eval with bounded, read-only RGB taps at the model boundary.

Accepts the same CLI as eval_policy.py. Run this separate entrypoint with the
original eval arguments; production launchers and running jobs stay untouched.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import threading
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw
import torch

from abc_minimal.preprocess import NORM_PRESETS, resize_pad_normalize


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def pillow_rgb(frame, box, size):
    return np.asarray(Image.fromarray(frame.transpose(1, 2, 0)).resize(size, box=box)).transpose(2, 0, 1).copy()


class InputAudit:
    """Only copy selected frames; never return replacement inference data."""

    def __init__(self, root, frame_indices=(0, 1, 10, 100), episodes=2):
        self.root = Path(root)
        self.frame_indices, self.episodes = set(frame_indices), episodes
        self.active = None
        self.context = threading.local()

    def converted(self, env, raw, result):
        self.active = None
        info = env._last_info
        if env._episode >= self.episodes or info["frame"] not in self.frame_indices:
            return
        frames, boxes = result
        directory = self.root / f"episode_{env._episode:03d}_seed{env._pending_seed}" / f"frame_{info['frame']:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        expected = {}
        raw_policy = {}
        report = dict(frame=info["frame"], seed=env._pending_seed,
                      time_s=info["time_s"], previous_time_s=info["previous_time_s"],
                      generator_context=info["generator_context"],
                      banks=info["banks"], cameras={}, policy_calls=[])
        size = (env._env.width, env._env.height)
        for camera in env._env.camera_keys:
            folder = directory / camera
            folder.mkdir(exist_ok=True)
            for label, pixels in (("raw", raw[camera]), ("dlss", frames[camera])):
                assert pixels.dtype == np.uint8 and pixels.ndim == 3 and pixels.shape[0] == 3
                Image.fromarray(pixels.transpose(1, 2, 0)).save(folder / f"{label}.png")
            expected[camera] = pillow_rgb(frames[camera], boxes[camera], size)
            raw_policy[camera] = pillow_rgb(raw[camera], None, size)
            report["cameras"][camera] = dict(raw_sha256=digest(raw[camera]),
                dlss_sha256=digest(frames[camera]), pillow_box=list(boxes[camera]))
        self.active = dict(directory=directory, expected=expected, raw_policy=raw_policy, report=report)

    def observation(self, obs, policy):
        record = self.active
        if record is None:
            return None
        for camera, expected in record["expected"].items():
            actual = obs["images"][camera]
            if not np.array_equal(actual, expected):
                raise RuntimeError(f"RGB audit: policy {camera} is not Pillow(DLSS output)")
            Image.fromarray(actual.transpose(1, 2, 0)).save(record["directory"] / camera / "policy_rgb.png")
            record["report"]["cameras"][camera].update(
                policy_rgb_sha256=digest(actual), policy_rgb_shape=list(actual.shape),
                policy_rgb_dtype=str(actual.dtype), policy_rgb_matches_dlss_pillow=True,
                policy_rgb_differs_from_raw=not np.array_equal(actual, record["raw_policy"][camera]))
        record["report"]["prompt"] = obs.get("prompt")
        record["report"]["norm_preset"] = policy.norm_preset
        return record

    def sampler(self, batch, kind):
        current = getattr(self.context, "current", None)
        if current is None:
            return
        record, obs, policy = current
        arrays = {}
        for camera in record["expected"]:
            actual = batch["images"][camera].detach().cpu()
            expected = resize_pad_normalize(obs["images"][camera], preset=policy.norm_preset).unsqueeze(0).to(actual.dtype)
            if not torch.equal(actual, expected):
                raise RuntimeError(f"RGB audit: model {camera} tensor is not preprocessed policy RGB")
            if not torch.isfinite(actual).all():
                raise RuntimeError(f"RGB audit: nonfinite model image {camera}")
            pixels = actual.float()
            mean, std = NORM_PRESETS[policy.norm_preset]
            decoded = ((pixels[0] * (std + 1e-6) + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
            Image.fromarray(decoded).save(record["directory"] / camera / "model_rgb.png")
            arrays[camera] = actual.float().numpy()
            record["report"]["cameras"][camera].update(
                model_tensor_sha256=digest(arrays[camera]), model_tensor_shape=list(actual.shape),
                model_tensor_dtype=str(actual.dtype), model_tensor_finite=True,
                model_tensor_matches_policy_preprocessing=True)
        np.savez_compressed(record["directory"] / "model_tensors.npz", **arrays)
        record["report"]["policy_calls"].append(kind)
        (record["directory"] / "audit.json").write_text(json.dumps(record["report"], indent=2))
        self.contact_sheet(record)
        print(f"[RGB_AUDIT] PASS {record['directory']} sampler={kind}", flush=True)

    @staticmethod
    def contact_sheet(record):
        cameras = tuple(record["expected"])
        stages = ("raw", "dlss", "policy_rgb", "model_rgb")
        width, height = 384, 312
        sheet = Image.new("RGB", (width * 3, height * len(stages)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, stage in enumerate(stages):
            for col, camera in enumerate(cameras):
                with Image.open(record["directory"] / camera / f"{stage}.png") as original:
                    picture = original.copy()
                picture.thumbnail((width, height - 24))
                sheet.paste(picture, (col * width + (width-picture.width)//2, row * height + 24))
                draw.text((col * width + 6, row * height + 6), f"{camera}: {stage}", fill="black")
        sheet.save(record["directory"] / "comparison.jpg", quality=92)


def run(config):
    from abc_minimal.dit import DiTPolicy
    from abc_minimal.eval_policy import run_eval
    from abc_minimal.policy import DiTInferencePolicy
    from abc_minimal.robotdlss import RobotDLSSEnv

    if not config.robotdlss.enabled or config.policy != "dit" or config.fast_inference:
        raise ValueError("RGB audit requires RobotDLSS, --policy dit and --no-fast-inference")
    if not config.output_dir:
        raise ValueError("RGB audit requires an explicit output directory")
    audit = InputAudit(Path(config.output_dir) / "policy_input_audit")
    original_convert = RobotDLSSEnv._convert_images
    original_infer = DiTInferencePolicy.infer
    original_plain, original_rtc = DiTPolicy.sample_actions, DiTPolicy.sample_actions_rtc

    def convert(env, raw):
        result = original_convert(env, raw)
        audit.converted(env, raw, result)
        return result

    def infer(policy, obs, *args, **kwargs):
        record = audit.observation(obs, policy)
        audit.context.current = (record, obs, policy) if record is not None else None
        try:
            return original_infer(policy, obs, *args, **kwargs)
        finally:
            audit.context.current = None

    def plain(model, batch, *args, **kwargs):
        audit.sampler(batch, "sample_actions")
        return original_plain(model, batch, *args, **kwargs)

    def rtc(model, batch, *args, **kwargs):
        audit.sampler(batch, "sample_actions_rtc")
        return original_rtc(model, batch, *args, **kwargs)

    with patch.object(RobotDLSSEnv, "_convert_images", convert), \
         patch.object(DiTInferencePolicy, "infer", infer), \
         patch.object(DiTPolicy, "sample_actions", plain), \
         patch.object(DiTPolicy, "sample_actions_rtc", rtc):
        return run_eval(config)


if __name__ == "__main__":
    import tyro
    from abc_minimal.config import SimEvalConfig

    run(tyro.cli(SimEvalConfig))

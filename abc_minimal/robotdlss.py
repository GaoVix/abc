"""Causal observation adapter around the unmodified RobotDLSS reference stream.

One official ``stream_memory.stream`` call stays alive for the whole episode.
Its existing frame_at callback waits for actual simulator observations. A
read-only PyTorch forward hook exposes completed images before stream returns;
it never replaces a module, its inputs, its output, or the inference algorithm.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import multiprocessing
import queue
import re
import threading
import traceback
from pathlib import Path
from dataclasses import replace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ("top", "left", "right")
_STOP = object()


def validate_robotdlss_config(config, camera_keys) -> list[str]:
    cfg = config.robotdlss
    if not cfg.enabled:
        return []
    errors = []
    if config.parallel_worlds:
        errors.append("RobotDLSS currently requires --parallel-worlds 0 (one isolated episode memory)")
    if config.task != "dishrack":
        errors.append("RobotDLSS reference/instance mapping currently supports --task dishrack only")
    if set(camera_keys) != set(CAMERAS) or len(camera_keys) != 3:
        errors.append("RobotDLSS requires policy cameras top, left, right")
    if cfg.short_side not in (256, 384, 512):
        errors.append("robotdlss.short_side must be 256, 384 or 512")
    if not 1 <= cfg.max_refs <= 8:
        errors.append("robotdlss.max_refs must be between 1 and 8")
    refs = Path(cfg.references).expanduser()
    refs = refs if refs.is_absolute() else ROOT / refs
    if not (refs / "refs.json").is_file():
        errors.append(f"RobotDLSS references missing: {refs / 'refs.json'}")
    return errors


class _EndEpisode(Exception):
    pass


class OfficialMemorySession:
    """One episode, one stream invocation, with the official anchor/prev/banks.

    Calling render on frame 1 does not re-render frame 0. close terminates the
    input stream, drops its banks, and leaves the shared model loaded.
    """

    def __init__(self, renderer, references: str, *, max_frames: int, short_side=512, max_refs=8):
        if renderer.speed != "reference":
            raise ValueError("Online adapter uses the official reference path exclusively")
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        self.renderer, self.references = renderer, str(references)
        self.max_frames, self.short_side, self.max_refs = max_frames, short_side, max_refs
        self._input, self._output = queue.Queue(), queue.Queue()
        self._thread = None
        self._closed = False
        self._failed = False
        self._lock = threading.Lock()
        self.count = 0
        self.last_time = None

    def render(self, views: list, time_s: float) -> tuple[dict, dict]:
        """Submit a synchronized three-camera frame; block until all are rendered."""
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError("RobotDLSS episode stream is closed or failed")
            if self.count >= self.max_frames:
                raise RuntimeError("RobotDLSS episode exceeded the configured observation horizon")
            if not np.isfinite(time_s) or (self.last_time is not None and time_s <= self.last_time):
                raise ValueError("RobotDLSS observation timestamps must increase within an episode")
            self._input.put((views, float(time_s)))
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="robotdlss-reference", daemon=True)
                self._thread.start()
            while True:
                try:
                    ok, payload = self._output.get(timeout=1)
                    break
                except queue.Empty:
                    if not self._thread.is_alive():
                        raise RuntimeError("RobotDLSS reference worker exited without an output")
            if not ok:
                self._failed = True
                raise RuntimeError(f"RobotDLSS reference inference failed:\n{payload}")
            self.last_time = float(time_s)
            self.count += 1
            return payload

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._input.put(_STOP)
            if self._thread is not None:
                self._thread.join(timeout=60)
                if self._thread.is_alive():
                    raise RuntimeError("RobotDLSS episode worker did not stop")

    def _run(self):
        import torch
        from robotdlss._core import batching as R, inputs, loader, stream_memory

        handle = None
        try:
            net, device = self.renderer._model, self.renderer.device
            if "frame_at" not in inspect.signature(stream_memory.stream).parameters:
                raise RuntimeError("Unsupported RobotDLSS: install the pinned requirements-robotdlss.txt")
            if not loader.has_memory(net):
                raise RuntimeError("The loaded RobotDLSS model has no long-term memory")
            if device.type == "cuda":
                if device.index is None:
                    device = next(net.parameters()).device
                torch.cuda.set_device(device)
            times = [None] * (self.max_frames + 1)
            first_pose, names, shape_to_key = None, None, None
            latest, traces, banks = {}, {}, {}
            current_batch, first_info = None, None

            def next_batch(index):
                nonlocal first_pose, names, current_batch, first_info
                item = self._input.get()
                if item is _STOP:
                    raise _EndEpisode()
                views, stamp = item
                if names is None:
                    names = [v.name for v in views]
                    if tuple(names) != CAMERAS or not views[0].static:
                        raise ValueError("Online canonical frame requires static top, followed by left and right")
                    first_pose = np.asarray(views[0].cam_to_world).reshape(-1, 4, 4)[0].copy()
                if names != [v.name for v in views]:
                    raise ValueError("Camera order changed during RobotDLSS episode")
                pose = np.asarray(views[0].cam_to_world).reshape(-1, 4, 4)[0]
                if not np.allclose(pose, first_pose, atol=1e-8, rtol=0):
                    raise ValueError("Top camera moved: the episode's canonical frame must stay fixed")
                packed = []
                for v in views:
                    if len(v.rgb) != 1:
                        raise ValueError("Submit exactly one synchronized frame per camera")
                    d = inputs.view(v.rgb, depth=v.depth, normal=v.normal, iid=v.ids, focal=v.focal,
                                    c2w=np.asarray(v.cam_to_world).reshape(1, 4, 4), times=[stamp],
                                    static=v.static, camera=True)
                    d["name"] = v.name
                    packed.append(d)
                batch, _, info = inputs.build_batch(packed, self.references, short_side=self.short_side,
                                                    max_refs=self.max_refs, convention="opengl")
                first_info = first_info or info
                times[index] = stamp
                current_batch = batch
                return batch

            initial = next_batch(0)
            layout = R.ViewLayout.of(initial)
            shape_to_key = {tuple(g["src_rgb"].shape[-2:]): k for k, g in initial["views"].items()}
            # Zero-stride metadata gives the official loop a horizon without
            # allocating or fabricating future images. frame_at supplies every
            # actual frame before encode and before the official timestamp read.
            horizon = {**initial, "views": {
                k: {n: x.expand(x.shape[0], self.max_frames + 1, *x.shape[2:])
                    if n in R.PER_FRAME else x for n, x in g.items()}
                for k, g in initial["views"].items()}}

            def capture(_module, _args, kwargs, output):
                image = output[0]
                key = shape_to_key[tuple(image.shape[-2:])]
                latest[key] = image
                traces[key] = dict(
                    context_roles=[c["role"] for c in (kwargs.get("context") or [])],
                    cached_anchor=kwargs.get("cached") is not None,
                    memory_supplied=any(bool(m) for m in (kwargs.get("memory") or [])),
                )
                # Returning None makes this a read-only forward hook.

            handle = net.generator.register_forward_hook(capture, with_kwargs=True)

            def frame_at(index):
                latest.clear()
                return R.to_float(initial if index == 0 else next_batch(index), device)

            def completed(index):
                frames, intrinsics, history = {}, {}, {}
                for key, group in current_batch["views"].items():
                    # Same clamp/round rule as stream_memory.host_uint8.
                    pixels = latest[key].float().clamp(0, 1).mul(255).add(0.5).floor().to(torch.uint8)
                    pixels = pixels.permute(0, 2, 3, 1).cpu().numpy()
                    for row, vid in enumerate(layout.view_ids[key].tolist()):
                        name = names[vid]
                        frames[name] = np.ascontiguousarray(pixels[row])
                        intrinsics[name] = group["cam_K"][row, 0].numpy().copy()
                        history[name] = traces[key].copy()
                memory = loader.memory_summary(horizon, banks, t_max=times[index])
                report = dict(frame=index, time_s=times[index], temporal=True, memory=True,
                              previous_time_s=times[index-1] if index else None,
                              anchor_time_s=times[0], generator_context=history,
                              banks={names[vid]: value for vid, value in memory.items()},
                              intrinsics=intrinsics)
                if index == 0:
                    report["input_info"] = first_info
                self._output.put((True, (frames, report)))

            # This is the exact function used by loader.render(speed=reference).
            # All anchor, previous-frame and bank logic remains owned by it.
            stream_memory.stream(net, horizon, times, device, context=True, flux_memory=True,
                                 banks="reference", banks_out=banks, host_uint8=True,
                                 frame_at=frame_at, on_frame=completed)
        except _EndEpisode:
            pass
        except BaseException:
            self._output.put((False, traceback.format_exc()))
        finally:
            if handle is not None:
                handle.remove()


def instance_lookup(model) -> tuple[np.ndarray, dict[str, int]]:
    """Stable dishrack scene ids, independent of body enumeration order."""
    roots, mapping = {}, {}
    for name, iid in (("left_arm", 1), ("right_arm", 1), ("dishrack", 10)):
        roots[model.body(name).id] = iid
        mapping[name] = iid
    plates = [model.body(i).name for i in range(model.nbody)
              if re.fullmatch(r"plate(?:_[0-9]+)?", model.body(i).name)]
    plates.sort(key=lambda n: -1 if n == "plate" else int(n.removeprefix("plate_")))
    if len(plates) != 3:
        raise ValueError(f"The supplied RobotDLSS references require exactly three plates; got {plates}")
    for iid, name in enumerate(plates, 11):
        roots[model.body(name).id] = iid
        mapping[name] = iid
    lookup = np.zeros(model.ngeom, dtype=np.uint8)
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        while body and body not in roots:
            body = int(model.body_parentid[body])
        lookup[geom] = roots.get(body, 0)
    return lookup, mapping


def _renderer_worker(connection, config, device, references, max_frames):
    """Own CUDA/torch settings separately from the deterministic policy process."""
    session = None
    try:
        import torch
        import robotdlss
        from robotdlss import RobotDLSS

        # Official depth_input uses CUDA nanmedian, which strict deterministic
        # mode rejects. Spawn isolates this setting from ABC's policy/RTC.
        torch.use_deterministic_algorithms(False)
        torch.manual_seed(0)
        np.random.seed(0)
        flux = config.flux
        if not Path(flux).is_dir():
            from huggingface_hub import snapshot_download
            from robotdlss.hub import FLUX_FILES

            flux = snapshot_download(flux, revision=config.flux_revision, allow_patterns=FLUX_FILES)
        renderer = RobotDLSS.from_pretrained(model=config.model, flux=flux,
            revision=config.model_revision, device=config.device or device, speed="reference")
        core = Path(robotdlss.__file__).resolve().parent
        metadata = dict(speed="reference", temporal=True, memory=True, process_isolated=True,
            entrypoint="robotdlss._core.stream_memory.stream", short_side=config.short_side,
            seed=0, max_refs=config.max_refs, model=config.model, model_revision=config.model_revision,
            flux=config.flux, flux_revision=config.flux_revision,
            version=robotdlss.__version__, references=str(references),
            core_sha256={p: hashlib.sha256((core / p).read_bytes()).hexdigest()
                         for p in ("api.py", "_core/stream_memory.py", "_core/model_temporal.py")})
        connection.send((True, metadata))
        while True:
            op, payload = connection.recv()
            if op == "reset":
                if session is not None:
                    session.close()
                session = OfficialMemorySession(renderer, references, max_frames=max_frames,
                    short_side=config.short_side, max_refs=config.max_refs)
                connection.send((True, None))
            elif op == "render":
                if session is None:
                    raise RuntimeError("RobotDLSS episode was not initialized")
                connection.send((True, session.render(*payload)))
            elif op in ("end", "shutdown"):
                if session is not None:
                    session.close()
                    session = None
                connection.send((True, None))
                if op == "shutdown":
                    break
            else:
                raise ValueError(f"Unknown renderer operation {op}")
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send((False, traceback.format_exc()))
        except (BrokenPipeError, OSError):
            pass
    finally:
        if session is not None:
            session.close()
        connection.close()


class _RendererProcess:
    def __init__(self, config, device, references, max_frames):
        ctx = multiprocessing.get_context("spawn")
        self.connection, child = ctx.Pipe()
        self.process = ctx.Process(target=_renderer_worker,
            args=(child, config, device, str(references), max_frames), name="robotdlss-renderer", daemon=True)
        self.failed = False
        self.process.start()
        child.close()
        try:
            self.metadata = self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        while not self.connection.poll(1):
            if not self.process.is_alive():
                self.failed = True
                raise RuntimeError(f"RobotDLSS process exited: {self.process.exitcode}")
        try:
            ok, value = self.connection.recv()
        except (EOFError, OSError) as exc:
            self.failed = True
            raise RuntimeError("RobotDLSS process closed its connection") from exc
        if not ok:
            self.failed = True
            raise RuntimeError(f"RobotDLSS process failed:\n{value}")
        return value

    def request(self, op, payload=None):
        if self.failed:
            raise RuntimeError("RobotDLSS renderer process has failed")
        try:
            self.connection.send((op, payload))
        except (BrokenPipeError, OSError) as exc:
            self.failed = True
            raise RuntimeError("RobotDLSS process is unavailable") from exc
        return self._receive()

    def close(self):
        try:
            if self.process.is_alive() and not self.failed:
                self.request("shutdown")
        finally:
            self.process.join(timeout=30)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=5)
            self.connection.close()


class _RemoteSession:
    def __init__(self, process):
        self.process = process
        process.request("reset")

    def render(self, views, stamp):
        return self.process.request("render", (views, stamp))

    def close(self):
        if not self.process.failed:
            self.process.request("end")


def pad_view_preserving_fov(view, short_side):
    """Pad to the official bucket's exact aspect ratio; keep every native pixel.

    The public packer otherwise center-crops 1024x768 to its 688x512 bucket.
    Symmetric padding preserves the pinhole centre and focal length. The
    returned Pillow box removes only that padding during the final resize.
    """
    height, width = view.rgb.shape[1:3]
    long_side = int(round(short_side * max(width, height) / min(width, height) / 16)) * 16
    bh, bw = (short_side, long_side) if width >= height else (long_side, short_side)
    gcd = math.gcd(bh, bw)
    rh, rw = bh // gcd, bw // gcd
    scale = max(math.ceil(height / rh), math.ceil(width / rw))
    for candidate in (scale, scale + 1):
        if (candidate * rh - height) % 2 == 0 and (candidate * rw - width) % 2 == 0:
            scale = candidate
            break
    else:
        raise ValueError("Render dimensions cannot be symmetrically padded to the official image bucket")
    ph, pw = scale * rh, scale * rw
    top, left = (ph - height) // 2, (pw - width) // 2
    spatial = ((0, 0), (top, top), (left, left))
    padded = replace(view,
        rgb=np.pad(view.rgb, (*spatial, (0, 0)), mode="edge"),
        depth=None if view.depth is None else np.pad(view.depth, spatial, constant_values=0),
        ids=None if view.ids is None else np.pad(view.ids, spatial, constant_values=255),
        normal=None if view.normal is None else np.pad(view.normal, (*spatial, (0, 0)), constant_values=0))
    sx, sy = bw / pw, bh / ph
    box = (left * sx, top * sy, (left + width) * sx, (top + height) * sy)
    geometry = dict(native_hw=[height, width], padded_hw=[ph, pw], bucket_hw=[bh, bw],
                    padding_ltrb=[left, top, left, top], pillow_box=list(box))
    return padded, geometry


class RobotDLSSEnv:
    """Replace only policy RGB; state, prompt, physics and RTC stay with ABC."""

    def __init__(self, env, config, *, max_frames: int, output_dir: Path, device: str):
        self._env, self.config, self.max_frames = env, config, max_frames
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        refs = Path(config.references).expanduser()
        self.references = refs if refs.is_absolute() else ROOT / refs
        try:
            self._process = _RendererProcess(config, device, self.references, max_frames)
        except BaseException:
            env.close()
            raise
        (self.output_dir / "inference.json").write_text(json.dumps(self._process.metadata, indent=2))
        self._session = self._gbuffer = self._log = None
        self._episode = -1
        self._last_stamp = self._last_frames = self._last_info = None
        self._origin = 0.0
        self._pending_seed = None
        self._env.policy_image_transform = self._convert_images
        print("[robotdlss] official reference; temporal + memory; reset only between episodes", flush=True)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def _end_episode(self):
        try:
            if self._session is not None:
                self._session.close()
        finally:
            self._session = None
            if self._gbuffer is not None:
                self._gbuffer.close()
                self._gbuffer = None
            if self._log is not None:
                self._log.close()
                self._log = None

    def reset(self, seed: int, options: dict | None = None):
        self._end_episode()
        self._last_stamp = self._last_frames = self._last_info = None
        self._episode += 1
        self._pending_seed = seed
        return self._env.reset(seed=seed, options=options)

    def _begin_episode(self):
        # SimTaskEnv calls the transform after native reset/get_obs, before PIL.
        native = self._env.env
        self._origin = float(native.data.time)
        self._lookup, mapping = instance_lookup(native.model)
        import mujoco

        self._gbuffer = mujoco.Renderer(native.model, height=self._env.render_height,
                                       width=self._env.render_width)
        self._scene_option = mujoco.MjvOption()
        self._scene_option.sitegroup[:] = False
        self._session = _RemoteSession(self._process)
        self._episode_dir = self.output_dir / f"episode_{self._episode:03d}_seed{self._pending_seed}"
        self._episode_dir.mkdir(parents=True, exist_ok=True)
        (self._episode_dir / "instances.json").write_text(json.dumps(mapping, indent=2))
        self._log = (self._episode_dir / "memory.jsonl").open("w")

    def obs(self):
        return self._env.obs()

    obs_vanilla_state = obs

    def _views(self, images):
        import mujoco
        from robotdlss import View

        native = self._env.env
        model, data = native.model, native.data
        views = []
        self._image_geometry = {}
        for name in CAMERAS:
            rgb = np.ascontiguousarray(images[name].transpose(1, 2, 0))
            self._gbuffer.enable_depth_rendering()
            self._gbuffer.update_scene(data, camera=name, scene_option=self._scene_option)
            depth = self._gbuffer.render().copy()
            self._gbuffer.disable_depth_rendering()
            self._gbuffer.enable_segmentation_rendering()
            self._gbuffer.update_scene(data, camera=name, scene_option=self._scene_option)
            seg = self._gbuffer.render().copy()
            self._gbuffer.disable_segmentation_rendering()
            obj, kind = seg[..., 0], seg[..., 1]
            hit = (obj >= 0) & (kind == int(mujoco.mjtObj.mjOBJ_GEOM))
            ids = np.full(depth.shape, 255, np.uint8)
            ids[hit] = self._lookup[obj[hit]]
            depth[~hit] = 0
            camera = model.camera(name).id
            pose = np.eye(4)
            pose[:3, :3] = data.cam_xmat[camera].reshape(3, 3)
            pose[:3, 3] = data.cam_xpos[camera]
            focal = 0.5 * rgb.shape[0] / np.tan(0.5 * np.deg2rad(model.cam_fovy[camera]))
            view = View(rgb[None], depth=depth[None], ids=ids[None], focal=float(focal),
                        cam_to_world=pose, static=name == "top", name=name)
            padded, geometry = pad_view_preserving_fov(view, self.config.short_side)
            views.append(padded)
            self._image_geometry[name] = geometry
        return views

    def _convert_images(self, images):
        if self._session is None:
            self._begin_episode()
        stamp = float(self._env.env.data.time) - self._origin
        if stamp != self._last_stamp:
            frames, info = self._session.render(self._views(images), stamp)
            self._last_stamp, self._last_frames, self._last_info = stamp, frames, info
            serial = {**info, "intrinsics": {n: k.tolist() for n, k in info["intrinsics"].items()}}
            serial["image_geometry"] = self._image_geometry
            serial["policy_resize_wh"] = [self._env.width, self._env.height]
            self._log.write(json.dumps(serial) + "\n")
            self._log.flush()
            if self.config.save_frames:
                for name, image in frames.items():
                    folder = self._episode_dir / name
                    folder.mkdir(exist_ok=True)
                    Image.fromarray(image).save(folder / f"{info['frame']:06d}.png")
            if info["frame"] < 2:
                print(f"[robotdlss] frame={info['frame']} t={stamp:.3f} "
                      f"previous={info['previous_time_s']} contexts={info['generator_context']} "
                      f"banks={info['banks']}", flush=True)
        frames = {n: self._last_frames[n].transpose(2, 0, 1) for n in self._env.camera_keys}
        boxes = {n: tuple(self._image_geometry[n]["pillow_box"]) for n in self._env.camera_keys}
        # SimTaskEnv performs the single, original Pillow resize next and builds
        # state/prompt/CaPE exactly as before. No observation metadata is edited.
        return frames, boxes

    def close(self):
        self._env.policy_image_transform = None
        try:
            self._end_episode()
        finally:
            try:
                self._process.close()
            finally:
                self._env.close()

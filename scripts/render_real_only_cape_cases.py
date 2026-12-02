"""Film real-only wrist-CaPE success/failure cases under their saved XML protocol.

Mixed-data results ONLY filter the failure: the same policy seed, world index,
environment seed and initial scene must have succeeded with the mixed policy.
Both videos are inferred with the real-only checkpoint. Physics is recorded
before raw, pre-Pillow camera videos are rendered from the recorded trajectory.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, fields
import hashlib
import json
import os
from pathlib import Path
import tarfile


ROOT = Path("/mnt/afs/L202500703/abc_storage/output")
REAL_MODEL = "dit_three_stage_filtered_cape_wrists_topavg_noise40_real_only_bs88_20261129_175736"
MIXED_MODEL = "dit_three_stage_filtered_cape_wrists_topavg_noise40_bs88_20261117_185058"
PREFIXES = {
    "real_only": "eval_cape_wrists_topavg_real_only_xml_direct_strict_100k_highres_pseed",
    "mixed": "eval_cape_wrists_topavg_xml_direct_strict_100k_highres_pseed",
}
SEEDS = (
    186109139, 2107183402, 636244850, 1004037165, 1548170658,
    809028483, 1137129688, 257568292, 530360079, 2137946100,
    1719700662, 320068298, 1523341385, 1106746985, 1412186067,
    22373076, 1815032804, 796088752, 1800435190, 857321548,
)
PROTOCOL_KEYS = (
    "policy", "task", "seed", "policy_seed", "num_worlds", "num_chunks",
    "diffusion_steps", "execute_chunk_dim", "prefix_length", "rtc",
    "rtc_prefix_length", "rtc_inference_lead_steps", "camera_backend",
    "camera_height", "camera_width", "parallel_worlds", "fast_inference",
    "deterministic_inference", "norm_stats_path", "compensate_arm_bases",
)
FALSE_DEFAULTS = (
    "vanilla_physics", "disable_arm_control_limits", "disable_arm_joint_limits",
    "disable_all_arm_limits", "render_policy_cameras_only",
)
MODEL_FIELDS = (
    "body_pos", "body_quat", "cam_pos", "cam_quat", "geom_contype", "geom_conaffinity",
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def request(config):
    value = config.get("randomization") or {}
    return json.loads(value) if isinstance(value, str) else value


def protocol(data):
    config = data["config"]
    signature = {key: config.get(key) for key in PROTOCOL_KEYS}
    signature.update({key: config.get(key, False) for key in FALSE_DEFAULTS})
    signature.update(model=config.get("model"), randomization=request(config),
                     prompt=data.get("prompt", config.get("prompt")),
                     physics=data.get("resolved_physics"))
    signature["clip"] = {key: value for key, value in config.get("clip", {}).items()
                         if key != "cache_dir"}
    return signature


def read_runs(root, side):
    expected = REAL_MODEL if side == "real_only" else MIXED_MODEL
    latest = {}
    paths = sorted(Path(root).glob(PREFIXES[side] + "*/summary.json"),
                   key=lambda p: p.stat().st_mtime)
    for path in paths:
        data = json.loads(path.read_text())
        config, worlds = data.get("config", {}), data.get("worlds", [])
        model, settings = config.get("model", {}), request(config)
        checkpoint = Path(data.get("checkpoint", ""))
        if checkpoint.parent.name != expected or checkpoint.name != "100000.pt":
            continue
        if not (
            config.get("policy") == "dit" and config.get("task") == "dishrack"
            and config.get("deterministic_inference") is True
            and config.get("fast_inference") is False and config.get("parallel_worlds") == 0
            and config.get("camera_backend") == "mjwarp" and config.get("rtc") is True
            and config.get("seed") == 20260511
            and config.get("camera_height") == 168 and config.get("camera_width") == 224
            and config.get("num_chunks") == 236 and config.get("diffusion_steps") == 10
            and config.get("execute_chunk_dim") == 15
            and config.get("rtc_prefix_length") == config.get("rtc_inference_lead_steps") == 4
            and config.get("compensate_arm_bases") is False
            and settings.get("randomize_arm_bases") is False
            and settings.get("arm_base_source") == "xml"
            and settings.get("arm_collision_mode") == "eef_only"
            and model.get("use_cape") is True
            and tuple(model.get("camera_keys", ())) == ("top", "left", "right")
            and tuple(model.get("cape_camera_keys", ())) == ("left", "right")
            and model.get("cape_reference_frame") == "top_average"
            and not any(config.get(key, False) for key in FALSE_DEFAULTS)
            and config.get("num_worlds") == 100 and len(worlds) == 100
            and data.get("resolved_physics")
        ):
            continue
        keyed = {int(world["world_index"]): {
            key: value for key, value in world.items() if key != "chunk_metrics"
        } for world in worlds}
        if set(keyed) != set(range(100)):
            raise ValueError(f"Duplicate or missing original world indices: {path}")
        seed = int(config["policy_seed"])
        if seed not in SEEDS:
            continue
        latest[seed] = dict(summary=str(path), checkpoint=str(checkpoint),
                            config=config, physics=data["resolved_physics"],
                            protocol=protocol(data), worlds=keyed)
    return latest


def case(run, world):
    return {key: copy.deepcopy(run[key])
            for key in ("summary", "checkpoint", "config", "physics", "protocol")} | {
                "world": copy.deepcopy(world)}


def same_scene(a, b):
    x, y = a["world"], b["world"]
    return (x["world_index"] == y["world_index"] and x["world_seed"] == y["world_seed"]
            and bool(x.get("randomization", {}).get("object_states"))
            and x["randomization"] == y.get("randomization"))


def compatible_except_policy_seed(a, b):
    return ({key: value for key, value in a["protocol"].items() if key != "policy_seed"}
            == {key: value for key, value in b["protocol"].items() if key != "policy_seed"})


def select_cases(root, *, exclude_worlds=(), pair_index=0, same_scene_only=False):
    if pair_index < 0:
        raise ValueError("pair_index must be nonnegative")
    excluded = set(exclude_worlds)
    real, mixed = read_runs(root, "real_only"), read_runs(root, "mixed")
    successes, failures = [], []
    for seed in SEEDS:
        if seed not in real:
            continue
        current = real[seed]
        for index in range(100):
            if index in excluded:
                continue
            world = current["worlds"][index]
            entry = case(current, world)
            if world.get("success") is True:
                successes.append(entry)
            elif (world.get("success") is False and seed in mixed
                  and current["protocol"] == mixed[seed]["protocol"]):
                previous = case(mixed[seed], mixed[seed]["worlds"][index])
                if previous["world"].get("success") is True and same_scene(entry, previous):
                    failures.append((entry, previous))
    if not successes or not failures:
        raise ValueError(f"Cannot select both cases: real runs={len(real)}, mixed runs={len(mixed)}, "
                         f"real successes={len(successes)}, matched failures={len(failures)}")
    # Keep one pair per original world so additional selections show new scenes,
    # rather than the same scene again with another policy seed.
    pairs, seen_worlds = [], set()
    for failure, previous in failures:
        index = failure["world"]["world_index"]
        if index in seen_worlds:
            continue
        success = next((entry for entry in successes
                        if same_scene(entry, failure)
                        and compatible_except_policy_seed(entry, failure)), None)
        if success is not None:
            pairs.append((success, failure, previous))
            seen_worlds.add(index)
    if not pairs and not same_scene_only:
        pairs.append((successes[0], *failures[0]))
    if pair_index >= len(pairs):
        raise ValueError(f"Requested pair_index={pair_index}, but only {len(pairs)} distinct "
                         f"scene pairs are available after excluding worlds {sorted(excluded)}")
    success, failure, previous = pairs[pair_index]
    return dict(
        status="selected", eligible_runs=dict(real_only=len(real), mixed=len(mixed)),
        real_only_success_count=len(successes), matched_failure_count=len(failures),
        distinct_scene_pair_count=len(pairs), pair_index=pair_index,
        excluded_worlds=sorted(excluded),
        criteria="Both videos use the real-only model. Failure requires mixed SUCCESS and "
                 "real-only FAILURE with identical protocol, policy seed, world and saved scene.",
        same_initial_scene_between_videos=same_scene(success, failure),
        cases=dict(success=success, failure=failure),
        failure_filter_mixed_result=previous,
        mixed_checkpoint_is_rendered=False,
    )


def replay_config(entry, output, gpu_id, checkpoint=None):
    from abc_minimal.config import ClipConfig, DiTConfig, SimEvalConfig

    saved = entry["config"]
    keys = {field.name for field in fields(SimEvalConfig)} - {"model", "clip", "vla_model"}
    values = {key: copy.deepcopy(value) for key, value in saved.items() if key in keys}
    values.update(checkpoint=str(checkpoint or entry["checkpoint"]),
                  world_indices=(entry["world"]["world_index"],), gpu_id=gpu_id,
                  output_dir=str(output), save_video=False, log_every_chunk=True,
                  prefix_length=None)  # Re-resolve this derived RTC value, as in normal eval.
    return SimEvalConfig(**values, model=DiTConfig(**saved["model"]),
                         clip=ClipConfig(**saved.get("clip", {})))


def verify_replay_physics(scene, historical):
    from abc_minimal.eval_policy import resolved_physics

    # CheckedScene adds one layer around SimTaskEnv. The resolver follows only
    # one .env link, so start at SimTaskEnv to reach the native MuJoCo settings.
    current = resolved_physics(scene.env)
    if current is None or current != historical:
        raise ValueError(f"Current physics differs from the historical evaluation: "
                         f"current={current}, historical={historical}")
    return current


def render_raw(env, output, stride, camera_keys):
    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from abc_minimal.eval_policy import video_frame

    native = env.env.env
    native._reset_camera_backend()
    indices = list(range(0, len(env.integration), stride))
    if indices[-1] != len(env.integration) - 1:
        indices.append(len(env.integration) - 1)
    fps = 1 / (native._physics_dt * native._control_decimation * stride)
    options = dict(fps=fps, codec="libx264rgb", pixelformat="rgb24", quality=None,
                   macro_block_size=1, output_params=["-crf", "0", "-preset", "fast"])
    top_path, three_path = output / "top.mp4", output / "three_views.mp4"
    with imageio.get_writer(str(top_path), **options) as top, \
            imageio.get_writer(str(three_path), **options) as three:
        for number, index in enumerate(indices, 1):
            mujoco.mj_setState(native.model, native.data, env.integration[index],
                              mujoco.mjtState.mjSTATE_INTEGRATION)
            native.cur_step = index
            mujoco.mj_forward(native.model, native.data)
            images = native.get_obs()["images"]  # Raw render; no SimTaskEnv/Pillow resize.
            top.append_data(np.ascontiguousarray(images["top"].transpose(1, 2, 0)))
            three.append_data(video_frame(images, camera_keys))
            if number % 200 == 0 or number == len(indices):
                print(f"Raw video frames: {number}/{len(indices)}", flush=True)
    return dict(top=str(top_path), three_views=str(three_path), fps=fps,
                frames=len(indices), raw_height=env.env.render_height,
                raw_width=env.env.render_width, camera_order=list(camera_keys))


def run_case(label, entry, output, gpu_id, stride, checkpoint):
    import gc
    import numpy as np
    import torch
    from PIL import Image
    from abc_minimal.determinism import configure_determinism
    from abc_minimal.eval_policy import (
        _make_env, build_summary, resolve_prefix_length, resolve_prompt, rollout_worlds,
    )
    from abc_minimal.policy import DiTInferencePolicy
    from scripts.retest_xml_policy_failure_case import CheckedScene, RecordedPolicy

    class CaptureScene(CheckedScene):
        def reset(self, seed, options=None):
            obs = super().reset(seed, options)
            native = self.env.env
            arrays = {key: np.array(getattr(native.model, key)) for key in MODEL_FIELDS}
            arrays.update(qpos=native.data.qpos.copy(), qvel=native.data.qvel.copy(),
                          ctrl=native.data.ctrl.copy(), integration=self.integration[0])
            self.initial_hashes = {
                key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                for key, value in arrays.items()
            }
            for cam, pixels in self.env.raw_camera_images.items():
                Image.fromarray(pixels.transpose(1, 2, 0)).save(output / f"initial_raw_{cam}.png")
            write_json(output / "actual_prompt.json", dict(prompt=obs.get("prompt")))
            return obs

    output.mkdir()
    config = replay_config(entry, output, gpu_id, checkpoint)
    write_json(output / "requested_config.json", asdict(config))
    configure_determinism(config.policy_seed)
    torch.cuda.set_device(gpu_id)
    config.prompt = resolve_prompt(config)
    policy = RecordedPolicy(DiTInferencePolicy(Path(config.checkpoint), config, f"cuda:{gpu_id}"))
    config.prefix_length = resolve_prefix_length(config, policy.trained_max_prefix, config.model)
    env = CaptureScene(_make_env(config, tuple(config.model.camera_keys)),
                       entry["world"]["randomization"])
    try:
        physics = verify_replay_physics(env, entry["physics"])
        print("[physics verified] " + json.dumps(physics), flush=True)
        print(f"{label}: real-only checkpoint={config.checkpoint}; "
              f"policy_seed={config.policy_seed}; original_world={config.world_indices[0]}", flush=True)
        worlds = rollout_worlds(config, policy, env, config.prefix_length,
                               {"randomization": request(entry["config"])}, output, config.model)
        world, historical = worlds[0], entry["world"]
        np.savez_compressed(output / "trajectory.npz", integration=np.array(env.integration),
                            time=np.array(env.times), actions=np.array(env.actions),
                            diffusion_noise=np.array(policy.noise), predictions=np.array(policy.predictions))
        del policy
        gc.collect()
        torch.cuda.empty_cache()
        videos = render_raw(env, output, stride, tuple(config.model.camera_keys))
        world["video_path"] = videos["three_views"]
        build_summary(config=config, ckpt_path=Path(config.checkpoint), device=f"cuda:{gpu_id}",
                      worlds=worlds, out_dir=output, physics=physics)
        result = dict(historical_success=historical["success"], replay_success=world["success"],
                      policy_seed=config.policy_seed, world_index=world["world_index"],
                      world_seed=world["world_seed"], historical_steps=historical["steps"],
                      replay_steps=world["steps"], max_progress=world.get("max_reward"),
                      same_world_seed=world["world_seed"] == historical["world_seed"],
                      same_steps=world["steps"] == historical["steps"],
                      initial_hashes=env.initial_hashes, videos=videos)
        write_json(output / "replay_check.json", result)
        return result
    finally:
        env.env.close()


def comparison_video(results, output):
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from itertools import zip_longest
    camera_keys = ("top", "left", "right")
    readers = {}
    for key in ("success", "failure"):
        if tuple(results[key]["videos"]["camera_order"]) != camera_keys:
            raise ValueError("Comparison requires top, left and right camera order")
    fps = results["success"]["videos"]["fps"]
    if fps != results["failure"]["videos"]["fps"]:
        raise ValueError("Comparison requires the same physics/video clock")
    path, last = output / "real_only_success_vs_failure_three_views.mp4", {}
    header_height = 40
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    options = dict(fps=fps, codec="libx264rgb", pixelformat="rgb24", quality=None,
                   macro_block_size=1, output_params=["-crf", "0", "-preset", "fast"])
    try:
        for key in ("success", "failure"):
            # Also support a downloaded/extracted bundle at a new location.
            local = output / key / "three_views.mp4"
            source = local if local.is_file() else Path(results[key]["videos"]["three_views"])
            readers[key] = imageio.get_reader(str(source))
        with imageio.get_writer(str(path), **options) as writer:
            for pair in zip_longest(readers["success"], readers["failure"]):
                for key, frame in zip(("success", "failure"), pair):
                    if frame is not None:
                        last[key] = frame
                if len(last) != 2:
                    raise ValueError("Both source videos must contain frames")
                height, width = last["success"].shape[:2]
                if last["failure"].shape != last["success"].shape or width % 3:
                    raise ValueError("Three-view videos must have equal dimensions and three equal columns")
                row_height = height + header_height
                canvas = Image.new("RGB", (width, row_height * 2), "#161a20")
                draw = ImageDraw.Draw(canvas)
                for row, key in enumerate(("success", "failure")):
                    y = row * row_height
                    canvas.paste(Image.fromarray(last[key]), (0, y + header_height))
                    actual = "Success" if results[key]["replay_success"] else "Failure"
                    color = "#75df9b" if results[key]["replay_success"] else "#ff9292"
                    draw.text((12, y + 5), actual, font=font, fill=color)
                    for column, title in enumerate(("Top", "Left wrist", "Right wrist")):
                        draw.text(((column + 0.5) * width / 3, y + 5), title,
                                  font=font, fill="white", anchor="mt")
                writer.append_data(np.asarray(canvas))
    finally:
        for reader in readers.values():
            reader.close()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--render-stride", type=int, default=1,
                        help="Render every control step by default; does not change inference")
    parser.add_argument("--checkpoint", type=Path, help="Optional relocated copy of the real-only checkpoint")
    parser.add_argument("--select-only", action="store_true", help="Read summaries only; no model or GPU loading")
    parser.add_argument("--compose-only", action="store_true",
                        help="Combine an existing result's three-view videos; no inference or GPU needed")
    parser.add_argument("--exclude-worlds", type=int, nargs="+", default=(),
                        help="Skip original world indices already rendered")
    parser.add_argument("--pair-index", type=int, default=0,
                        help="Select another distinct scene pair, numbered from zero")
    parser.add_argument("--same-scene-only", action="store_true",
                        help="Require the real-only success and failure to share the exact initial scene")
    args = parser.parse_args()
    if args.render_stride < 1:
        parser.error("--render-stride must be positive")
    if args.pair_index < 0 or any(index < 0 or index >= 100 for index in args.exclude_worlds):
        parser.error("--pair-index must be nonnegative; --exclude-worlds must be original indices 0..99")
    output = args.output.resolve()
    if args.compose_only:
        if args.select_only:
            parser.error("Choose --compose-only or --select-only")
        saved = json.loads((output / "summary.json").read_text())
        comparison = comparison_video(saved["results"], output)
        print(f"Video: {comparison}", flush=True)
        return
    if output.exists() and any(p.name not in ("replay.log", "replay.pid") for p in output.iterdir()):
        raise FileExistsError(f"Use a fresh diagnostic output directory: {output}")
    report = select_cases(args.root, exclude_worlds=args.exclude_worlds,
                          pair_index=args.pair_index, same_scene_only=args.same_scene_only)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "selection.json", report)
    for label, entry in report["cases"].items():
        world = entry["world"]
        print(f"Selected real-only {label}: policy_seed={entry['config']['policy_seed']}, "
              f"world={world['world_index']:03d}, env_seed={world['world_seed']}", flush=True)
    print("Failure matched to mixed-data SUCCESS; mixed model will NOT be inferred or rendered.", flush=True)
    print("Same initial scene between the two videos:", report["same_initial_scene_between_videos"], flush=True)
    if args.select_only:
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    import torch

    checkpoint = args.checkpoint or Path(report["cases"]["failure"]["checkpoint"])
    if report["cases"]["success"]["checkpoint"] != report["cases"]["failure"]["checkpoint"]:
        raise ValueError("The two historical real-only runs used different checkpoints")
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    training = saved.get("train_config", {})
    if (saved.get("global_step") != 100000 or not saved.get("model_config", {}).get("use_cape")
            or Path(training.get("output_dir", "")).name != REAL_MODEL
            or training.get("mixture_preset") != "load_the_plates_into_the_dish_rack_real_only"
            or training.get("flow", {}).get("state_noise_snr") != 40
            or saved.get("batch_size") != 88 or saved.get("data_world") != 4):
        raise ValueError("Expected the completed original real-only wrist-CaPE training run")
    from abc_minimal.cape import validate_cape_checkpoint
    validate_cape_checkpoint(saved, ("left", "right"), "top_average")
    del saved
    if not 0 <= args.gpu_id < torch.cuda.device_count():
        raise ValueError(f"Unavailable GPU {args.gpu_id}")
    results = {}
    for label, entry in report["cases"].items():
        results[label] = run_case(label, entry, output / label, args.gpu_id,
                                  args.render_stride, checkpoint)
        write_json(output / "progress.json", results)
    scene_matches = (results["success"]["initial_hashes"] == results["failure"]["initial_hashes"]
                     if report["same_initial_scene_between_videos"] else None)
    reproduced = all(row["historical_success"] == row["replay_success"]
                     and row["same_world_seed"] and row["same_steps"] for row in results.values())
    reproduced = reproduced and scene_matches is not False
    comparison = comparison_video(results, output)
    result = dict(status="reproduced" if reproduced else "replay_mismatch", results=results,
                  checkpoint=str(checkpoint), both_videos_use_real_only=True,
                  mixed_model_used_only_as_historical_failure_filter=True,
                  same_initial_physics_between_videos=scene_matches, comparison_video=str(comparison),
                  note="New deterministic inference, checked against historical outcomes; "
                       "raw 1024-wide cameras rendered offline from recorded integration states.")
    write_json(output / "summary.json", result)
    archive = output.with_name(output.name + ".tar.gz")
    if archive.exists():
        raise FileExistsError(archive)
    with tarfile.open(archive, "w:gz", compresslevel=1) as bundle:
        bundle.add(output, arcname=output.name,
                   filter=lambda info: None if info.name.endswith(("/replay.log", "/replay.pid")) else info)
    print(f"Replay status: {result['status']}\nVideo: {comparison}\nBundle: {archive}", flush=True)
    if not reproduced:
        raise SystemExit("Replay differed from history; videos and summary label the actual outcomes.")


if __name__ == "__main__":
    main()

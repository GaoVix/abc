"""Replay one historical world with an audited sim/RobotDLSS RGB mixture.

Alpha is the original simulation RGB weight. Each branch gets its original
Pillow resize before blending, so both endpoints preserve the actual policy
pixels. RobotDLSS still converts native renders before that resize and retains
only its own official outputs in its episode memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image


def mix_rgb(sim: np.ndarray, converted: np.ndarray, alpha: float) -> np.ndarray:
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and in [0, 1]")
    if sim.shape != converted.shape or sim.dtype != np.uint8 or converted.dtype != np.uint8:
        raise ValueError("Expected matching uint8 RGB arrays")
    if alpha == 1:
        return sim
    if alpha == 0:
        return converted
    return np.rint(alpha * sim.astype(np.float32) + (1 - alpha) * converted.astype(np.float32)).clip(0, 255).astype(np.uint8)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def inference_alpha(index, initial_alpha, alpha_after=None, initial_inferences=None):
    """Zero-based real observation index; warmup calls do not advance it."""
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("index must be a nonnegative integer")
    if (alpha_after is None) != (initial_inferences is None):
        raise ValueError("alpha_after and initial_inferences must be supplied together")
    if initial_inferences is not None:
        if not isinstance(initial_inferences, int) or isinstance(initial_inferences, bool) or initial_inferences < 0:
            raise ValueError("initial_inferences must be a nonnegative integer")
        if not np.isfinite(alpha_after) or not 0 <= alpha_after <= 1:
            raise ValueError("alpha_after must be finite and in [0, 1]")
    return alpha_after if initial_inferences is not None and index >= initial_inferences else initial_alpha


class SustainedLift:
    """Require opposed finger contacts, 2 cm COM lift and 0.2 s free of support."""

    def __init__(self, seconds=0.2):
        self.seconds = seconds
        self.since = None
        self.first = None

    def update(self, time_s, *, lift_m, opposed_contact, support_contact):
        qualifies = lift_m >= 0.02 and opposed_contact and not support_contact
        if not qualifies:
            self.since = None
        elif self.since is None:
            self.since = time_s
        if qualifies and time_s - self.since >= self.seconds and self.first is None:
            self.first = dict(start_s=self.since, confirmed_s=time_s, lift_m=lift_m)
        return self.first


class GraspProbe:
    def __init__(self, native):
        from abc_sim.task_eval.dishrack import _body_subtree_ids, _geom_ids_for_bodies

        self.native = native
        model, data = native.model, native.data
        self.origin = float(data.time)
        self.plates = {}
        self.fingers = {}
        self.support = set()
        self.rows = []
        self.trajectory = []
        for geom in range(model.ngeom):
            body = int(model.geom_bodyid[geom])
            lineage = []
            while body:
                lineage.append(model.body(body).name or "")
                body = int(model.body_parentid[body])
            names = " ".join([model.geom(geom).name or "", *lineage])
            if any(word in names for word in ("table", "floor", "dishrack")):
                self.support.add(geom)
            for arm in ("left", "right"):
                for finger in ("left", "right"):
                    if f"{arm}_link_{finger}_finger" in lineage:
                        self.fingers[geom] = (arm, finger)
        for name in ("plate", "plate_1", "plate_2"):
            body = model.body(name).id
            self.plates[name] = dict(body=body, initial_z=float(data.xipos[body, 2]),
                geoms=_geom_ids_for_bodies(model, _body_subtree_ids(model, body)),
                lift=SustainedLift(), max_lift_m=0.0)
        self.sample()

    def sample(self):
        native = self.native
        data = native.data
        stamp = float(data.time) - self.origin
        values = {}
        for name, plate in self.plates.items():
            contacts, support = set(), False
            for contact in data.contact[:data.ncon]:
                if float(contact.dist) > 0.001:
                    continue
                a, b = int(contact.geom1), int(contact.geom2)
                if a not in plate["geoms"] and b not in plate["geoms"]:
                    continue
                other = b if a in plate["geoms"] else a
                if other in self.fingers:
                    contacts.add(self.fingers[other])
                support |= other in self.support
            opposed = any((arm, "left") in contacts and (arm, "right") in contacts
                          for arm in ("left", "right"))
            lift = float(data.xipos[plate["body"], 2]) - plate["initial_z"]
            plate["max_lift_m"] = max(plate["max_lift_m"], lift)
            plate["lift"].update(stamp, lift_m=lift, opposed_contact=opposed, support_contact=support)
            values[name] = dict(lift_m=lift, opposed_contact=opposed,
                                support_contact=bool(support), finger_contacts=sorted(contacts))
        self.rows.append(dict(time_s=stamp, plates=values))
        self.trajectory.append(np.concatenate([data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()]))

    def result(self):
        return dict(criterion="COM lift >= 0.02m, both opposed fingers of one hand touching, no table/floor/rack contact, continuously >= 0.2s; sampled each control step",
                    grabbed=any(p["lift"].first is not None for p in self.plates.values()),
                    plates={n: dict(max_lift_m=p["max_lift_m"], first_grasp=p["lift"].first)
                            for n, p in self.plates.items()})


def run(args):
    from abc_minimal import eval_policy
    from abc_minimal.config import RobotDLSSConfig
    from abc_minimal.sim_env import SimTaskEnv
    from scripts.render_real_only_cape_cases import replay_config
    import mujoco_warp as mjw

    historical = json.loads(args.baseline.read_text())
    world = next(w for w in historical["worlds"] if w["world_index"] == args.world)
    if world["world_seed"] != historical["config"]["seed"] + args.world:
        raise ValueError("Historical world was resampled; use its exact reset seed explicitly")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    alpha_after = getattr(args, "alpha_after", None)
    initial_inferences = getattr(args, "initial_inferences", None)
    inference_alpha(0, args.alpha, alpha_after, initial_inferences)
    scheduled = initial_inferences is not None
    cfg = replay_config(dict(config=historical["config"], checkpoint=historical["checkpoint"],
                             world=world), output / "run", args.gpu_id)
    cfg.robotdlss = RobotDLSSConfig(enabled=args.alpha < 1 or (alpha_after is not None and alpha_after < 1),
        model=str(args.models / "model"), flux=str(args.models / "flux"),
        references=str(Path(__file__).resolve().parents[1] / "assets/robotdlss/dishrack"))
    cfg.save_video, cfg.video_every_n_actions, cfg.video_fps = True, 3, 10
    write_json(output / "effective_config.json", asdict(cfg))
    write_json(output / "historical_world.json", world)
    receipt = dict(alpha_sim_weight=args.alpha, world_index=args.world,
        world_seed=world["world_seed"], policy_seed=cfg.policy_seed,
        checkpoint=cfg.checkpoint, shadows=[], observations=0,
        blend_stage="independent original Pillow resizes -> uint8 RGB blend -> original policy preprocessing",
        memory_inputs="unmixed official RobotDLSS outputs only; reset on episode start")
    if scheduled:
        receipt["alpha_schedule"] = dict(initial_alpha=args.alpha, alpha_after=alpha_after,
            initial_inferences=initial_inferences, first_after_inference=initial_inferences + 1,
            indexing="First N real inference observations use initial_alpha; inference N+1 uses alpha_after. Warmup excluded.",
            switch_observation=None)
    originals = dict(images=SimTaskEnv._camera_images, reset=SimTaskEnv.reset,
                     step=SimTaskEnv.step_one, context=mjw.create_render_context)
    state = {}
    image_metadata = {}
    inference_calls = []
    executed_actions = []
    record_actions = getattr(args, "record_actions", False)
    frames = (output / "observations.jsonl").open("w")

    def observed_context(*a, **kw):
        context = originals["context"](*a, **kw)
        actual = bool(context.use_shadows)
        receipt["shadows"].append(actual)
        if not actual:
            raise ValueError("This experiment requires the original shadows ON")
        return context

    def images(self, pixels, *, for_policy=False):
        prepared = originals["images"](self, pixels, for_policy=for_policy)
        if not for_policy:
            return prepared
        index = receipt["observations"]
        active_alpha = inference_alpha(index, args.alpha, alpha_after, initial_inferences)
        if scheduled and index == initial_inferences:
            receipt["alpha_schedule"]["switch_observation"] = dict(
                frame=index, inference_number=index + 1, time_s=float(self.env.data.time))
            write_json(output / "receipt.json", receipt)
        folder = output / "policy_observations" / f"{index:04d}"
        folder.mkdir(parents=True)
        result, hashes = {}, {}
        for name in self.camera_keys:
            sim = np.asarray(Image.fromarray(pixels[name].transpose(1, 2, 0)).resize(
                (self.width, self.height))).transpose(2, 0, 1).copy()
            mixed = mix_rgb(sim, prepared[name], active_alpha)
            result[name] = mixed
            for label, array in (("sim", sim), ("converted", prepared[name]), ("policy", mixed)):
                Image.fromarray(array.transpose(1, 2, 0)).save(folder / f"{name}_{label}.png")
            hashes[name] = {label: hashlib.sha256(array.tobytes()).hexdigest()
                           for label, array in (("sim", sim), ("converted", prepared[name]), ("policy", mixed))}
        observation = dict(frame=index, time_s=float(self.env.data.time), hashes=hashes)
        if scheduled:
            observation.update(inference_number=index + 1, alpha_sim_weight=active_alpha)
            image_metadata[id(result)] = observation
        frames.write(json.dumps(observation) + "\n")
        frames.flush()
        receipt["observations"] += 1
        return result

    def reset(self, seed, options=None):
        obs = originals["reset"](self, seed, options)
        if eval_policy.jsonable(self.randomization) != world["randomization"]:
            raise ValueError("Initial randomized scene differs from historical world")
        if eval_policy.resolved_physics(self) != historical["resolved_physics"]:
            raise ValueError("Physics differs from historical evaluation")
        state["probe"] = GraspProbe(self.env)
        receipt["same_historical_scene"] = True
        receipt["physics"] = eval_policy.resolved_physics(self)
        receipt["initial_hashes"] = {key: hashlib.sha256(np.asarray(getattr(self.env.data, key)).tobytes()).hexdigest()
                                     for key in ("qpos", "qvel", "ctrl")}
        if record_actions:
            from abc_sim.env import _GRIPPER_CTRL_MAX
            receipt["trajectory_layout"] = dict(nq=self.env.model.nq, nv=self.env.model.nv,
                nu=self.env.model.nu, control_indices=list(self.env._ctrl_indices),
                gripper_indices=list(self.env._gripper_indices), gripper_scale=_GRIPPER_CTRL_MAX)
        write_json(output / "receipt.json", receipt)
        return obs

    def step(self, action):
        if record_actions:
            executed_actions.append(np.asarray(action, dtype=np.float32).copy())
        originals["step"](self, action)
        state["probe"].sample()
        if record_actions and len(executed_actions) == 1:
            import torch
            receipt["policy_runtime"] = dict(strict=torch.are_deterministic_algorithms_enabled(),
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
                mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
                math_sdp=torch.backends.cuda.math_sdp_enabled())

    original_infer = eval_policy.DiTInferencePolicy.infer
    original_warmup = eval_policy.DiTInferencePolicy.warmup_rtc

    def recorded_infer(self, obs, *a, **kw):
        if not state.get("warming_up", False):
            observation = image_metadata[id(obs["images"])]
            assert observation["frame"] == len(inference_calls), "Observation/inference ordering changed"
            inference_calls.append({k: observation[k] for k in
                                    ("frame", "inference_number", "time_s", "alpha_sim_weight")})
        return original_infer(self, obs, *a, **kw)

    def recorded_warmup(self, *a, **kw):
        state["warming_up"] = True
        try:
            return original_warmup(self, *a, **kw)
        finally:
            state["warming_up"] = False

    try:
        with ExitStack() as stack:
            if scheduled:
                stack.enter_context(patch.object(eval_policy.DiTInferencePolicy, "infer", recorded_infer))
                stack.enter_context(patch.object(eval_policy.DiTInferencePolicy, "warmup_rtc", recorded_warmup))
            for obj, name, fn in ((mjw, "create_render_context", observed_context),
                (SimTaskEnv, "_camera_images", images), (SimTaskEnv, "reset", reset),
                (SimTaskEnv, "step_one", step), (SimTaskEnv, "step_one_vanilla", step)):
                stack.enter_context(patch.object(obj, name, fn))
            summary = eval_policy.run_eval(cfg)
        if scheduled:
            assert len(inference_calls) == receipt["observations"], "Not every observation reached inference"
            receipt["real_inference_calls"] = len(inference_calls)
        current = summary["worlds"][0]
        result = dict(alpha_sim_weight=args.alpha, success=current["success"],
                      reward=current["reward"], max_reward=current["max_reward"],
                      steps=current["steps"], historical_success=world["success"],
                      grasp=state["probe"].result(), receipt=receipt)
        write_json(output / "result.json", result)
        print("ALPHA_RESULT=" + json.dumps(result), flush=True)
        return result
    finally:
        frames.close()
        if scheduled:
            (output / "inference_calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inference_calls))
        write_json(output / "receipt.json", receipt)
        if "probe" in state:
            probe = state["probe"]
            with (output / "grasp_trace.jsonl").open("w") as stream:
                for row in probe.rows:
                    stream.write(json.dumps(row) + "\n")
            np.savez_compressed(output / "trajectory.npz", state=np.asarray(probe.trajectory),
                                time=np.asarray([row["time_s"] for row in probe.rows]))
            if record_actions:
                np.savez_compressed(output / "executed_actions.npz", action=np.asarray(executed_actions),
                                    time=np.asarray([row["time_s"] for row in probe.rows[1:]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--world", type=int, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("/data/abc_robotdlss_models"))
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--record-actions", action="store_true", help="Record executed policy actions without changing inference")
    parser.add_argument("--alpha-after", type=float, help="Sim weight after the first N real inference observations")
    parser.add_argument("--initial-inferences", type=int, help="N: inference 1..N use --alpha, inference N+1 uses --alpha-after")
    args = parser.parse_args()
    if not np.isfinite(args.alpha) or not 0 <= args.alpha <= 1:
        parser.error("alpha must be in [0, 1]")
    try:
        inference_alpha(0, args.alpha, args.alpha_after, args.initial_inferences)
    except ValueError as error:
        parser.error(str(error))
    run(args)


if __name__ == "__main__":
    main()

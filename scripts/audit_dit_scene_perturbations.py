"""Evaluate real rendered scene interventions with the selected DiT checkpoint.

These are controlled initial snapshots, not training data or closed-loop trials.
No target trajectory is available: action deltas are sensitivity, not errors.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

# Must be set before importing MuJoCo. Local CPU tests may select osmesa.
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn import functional as F

from abc_minimal.cape import AVERAGE_CAMERA_FRAMES, observation_plucker, validate_cape_checkpoint
from abc_minimal.config import ClipConfig, DiTConfig
from abc_minimal.preprocess import normalize, preset_for_backbone, resize_pad_normalize, resize_with_pad
from scripts.audit_dit_visual_shortcuts import ActionImageAttention, action_metrics, attention_metrics, js_divergence
from scripts.dit_scene_perturbations import CONDITIONS, PARAMETERS, Scene
from scripts.render_dit_attention_comparison import pixel_attention
from scripts.render_dit_libero_noise import draw_grid


def normalized_observation(obs, config, stats, device, average):
    batch = {"state": torch.from_numpy(normalize(obs["state"], stats["state"]).astype(np.float32))[None].to(device),
             "actions": torch.zeros(1, config.chunk_length, config.action_dim, device=device),
             "images": {c: resize_pad_normalize(obs["images"][c], preset=preset_for_backbone(config.vision_backbone))[None].to(device)
                        for c in config.camera_keys}}
    if config.use_cape:
        batch["plucker"] = observation_plucker(obs, config.cape_cameras, device, config.cape_reference_frame, average)
    return batch


def normalized_masks(segmentation):
    return {camera: {name: resize_with_pad(torch.from_numpy(mask.astype(np.float32))[..., None], 224, 224)[..., 0].numpy()
                     for name, mask in groups.items()} for camera, groups in segmentation.items()}


def render_report(report, output):
    metadata = json.loads((report / "metadata.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError("only render completed scene audits")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output must be new/empty")
    samples, maximum = [], 0.
    try:
        for path in sorted(report.glob("*/metrics.json")):
            arrays = np.load(path.parent / "arrays.npz", allow_pickle=False)
            masks = {c: arrays[f"{c}_valid_mask"].astype(bool) for c in metadata["model_config"]["camera_keys"]}
            sample = dict(directory=path.parent, arrays=arrays, masks=masks, record=json.loads(path.read_text()))
            samples.append(sample)
            for condition in CONDITIONS:
                for camera, mask in masks.items():
                    heat = pixel_attention(arrays[f"{condition}_{camera}_attention_cls_patches"], (224, 224))
                    maximum = max(maximum, float(heat[mask].max()))
        selected = max(samples, key=lambda s: s["record"]["variants"]["background"]["joint_delta_rms_deg"])
        output.mkdir(parents=True, exist_ok=True)
        columns = [c for c in CONDITIONS if c != "repeat"]
        labels = ["Clean", "Camera 10deg", "Layout 5cm", "Robot +/-0.1rad", "BG checker", "Light color/dir", "Language", "Gaussian s5"]
        for camera in metadata["model_config"]["camera_keys"]:
            for mode in ("relative", "shared_probability"):
                draw_grid(output / f"seven_axes_{camera}_{mode}.png", [selected], camera, columns, labels,
                          mode, maximum, preset_for_backbone(metadata["model_config"]["vision_backbone"]),
                          "Figure-4-style seven axes | RENDERED dishrack adaptation",
                          "Actual state/CaPE updated for geometry changes; BG = rendered checker + clean foreground; prefix=0")
        (output / "render_metadata.json").write_text(json.dumps(dict(
            source_report=str(report), selected_sample=selected["directory"].name,
            selection="Largest background action response among three fixed seeded initial scenes",
            shared_probability_max=maximum, parameters=PARAMETERS,
            limitation="Scene-adapted protocol, not the original LIBERO robot/assets; no target trajectory or success measurement"), indent=2))
        print(f"[scene-render] COMPLETE {output}", flush=True)
    finally:
        for sample in samples:
            sample["arrays"].close()


@torch.no_grad()
def run(args):
    from abc_minimal.determinism import configure_determinism
    from abc_minimal.dit import CLIPTextEmbedder, DiTPolicy, load_pretrained
    from abc_minimal.policy import resolve_norm_stats

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("output must be new/empty")
    source = json.loads((args.source_report / "metadata.json").read_text())
    checkpoint = args.checkpoint.resolve(strict=True)
    if source["checkpoint"] != str(checkpoint) or checkpoint.stat().st_size != source["checkpoint_size"]:
        raise ValueError("checkpoint differs from original audit")
    if checkpoint.stat().st_mtime_ns != source["checkpoint_mtime_ns"]:
        raise ValueError("checkpoint changed")
    configure_determinism(source["seed"])
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    config = DiTConfig(**ckpt["model_config"])
    if config.use_cape:
        validate_cape_checkpoint(ckpt, config.cape_cameras, config.cape_reference_frame)
    average = None
    if config.use_cape and config.cape_reference_frame in AVERAGE_CAMERA_FRAMES:
        average = torch.linalg.inv(torch.tensor(ckpt["camera_average_pose"], dtype=torch.float32, device=args.device))
    stats = resolve_norm_stats(ckpt, None)
    clip = ClipConfig(cache_dir=str(args.clip_cache_dir))
    for name in (clip.model_name, clip.bpe_name):
        if not (args.clip_cache_dir / name).is_file() or not (args.clip_cache_dir / name).stat().st_size:
            raise ValueError(f"existing CLIP asset missing: {name}")
    model = DiTPolicy(config).to(args.device).eval()
    load_pretrained(model, checkpoint)
    embedder = CLIPTextEmbedder(clip, device=args.device)
    prompt = next(json.loads(p.read_text())["prompt"] for p in sorted(args.source_report.glob("val_sim*/metrics.json")))
    metadata = dict(status="running", checkpoint=str(checkpoint), model_config=asdict(config),
                    source_report=str(args.source_report), conditions=CONDITIONS, parameters=PARAMETERS,
                    seed=source["seed"], scene_seeds=args.scene_seeds, prefix_length=0, execute_steps=15, diffusion_steps=10,
                    protocol="Initial-state snapshot inference without a GT/RTC prefix; same sampler noise per paired scene",
                    adaptations=["Dishrack/YAM scene, actual rendered cameras; checkpoint normalization and camera mean unchanged.",
                                 "Camera 10deg and joint perturbation 0.1rad follow published parameter ranges; other scene parameters adapted.",
                                 "Background uses rendered checker surfaces plus clean foreground compositing via MuJoCo segmentation.",
                                 "No action targets or closed-loop success; geometry/state interventions can require different actions.",
                                 "No claim that the Figure4 exact scene, selected severity, or numeric color normalization is reproduced."])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    def save_metadata():
        (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    save_metadata()
    try:
        for seed in args.scene_seeds:
            scene = Scene(seed, prompt)
            try:
                folder = args.output_dir / f"rendered_sim_seed{seed}"
                folder.mkdir()
                noise = torch.randn(1, config.chunk_length, config.action_dim, device=args.device,
                                    generator=torch.Generator(device=args.device).manual_seed(source["seed"] + seed))
                arrays, metrics, details = {}, {}, {}
                baseline = baseline_attention = baseline_obs = None
                for condition in CONDITIONS:
                    obs, segmentation, detail = scene.observation(condition)
                    masks = normalized_masks(segmentation)
                    valid = {c: sum(groups.values()) > .999 for c, groups in masks.items()}
                    batch = normalized_observation(obs, config, stats, args.device, average)
                    batch["task_vec_clip"] = embedder.encode([obs["prompt"]]).to(args.device)
                    def sample():
                        return model.sample_actions(batch, num_steps=10, noise=noise.clone())[0].float().cpu().numpy()
                    if condition == "clean":
                        unrecorded = sample()
                    with ActionImageAttention(model, 0, 15) as recorder:
                        actions = sample()
                    weights = recorder.result()
                    if not np.isfinite(actions).all():
                        raise ValueError("nonfinite actions")
                    if condition == "clean":
                        if not np.array_equal(actions, unrecorded):
                            raise ValueError("hooks changed actions")
                        baseline, baseline_attention, baseline_obs = actions, weights, obs
                    if condition == "repeat" and not np.array_equal(actions, baseline):
                        raise ValueError("repeat differed")
                    values = action_metrics(actions, baseline, baseline, stats["actions"], 0, 15)
                    del values["normalized_target_mse"]
                    values.update(attention_js_nats=js_divergence(baseline_attention, weights),
                                  attention_by_camera=attention_metrics(weights, {c: torch.from_numpy(m) for c, m in valid.items()}, (14, 14)))
                    for camera, groups in masks.items():
                        changed = obs["images"][camera] != baseline_obs["images"][camera]
                        foreground = ~segmentation[camera]["background"]
                        detail.setdefault("foreground_changed_channel_values", {})[camera] = int(np.count_nonzero(changed[:, foreground]))
                        if condition == "background" and np.any(changed[:, foreground]):
                            raise ValueError("background intervention changed foreground pixels")
                        values["attention_by_camera"][camera]["segmented_mass"] = {
                            name: float((weights[camera][1:].reshape(14, 14) * F.avg_pool2d(torch.from_numpy(mask)[None, None], 16, 16)[0, 0].numpy()).sum())
                            for name, mask in groups.items()}
                        arrays[f"{condition}_{camera}_normalized_rgb"] = batch["images"][camera][0].cpu().numpy()
                        arrays[f"{condition}_{camera}_attention_cls_patches"] = weights[camera]
                        arrays[f"{camera}_valid_mask"] = valid[camera]
                        for name, mask in groups.items():
                            arrays[f"{condition}_{camera}_{name}_mask"] = mask
                    arrays[f"{condition}_state"] = obs["state"]
                    arrays[f"{condition}_normalized_actions"] = actions
                    if config.use_cape:
                        for camera in config.cape_cameras:
                            arrays[f"{condition}_{camera}_plucker"] = batch["plucker"][camera][0].cpu().numpy()
                    metrics[condition], details[condition] = values, detail
                    print(f"[scene] seed={seed} {condition} RMS={values['joint_delta_rms_deg']:.4f}deg JS={values['attention_js_nats']:.6f}", flush=True)
                arrays["sampling_noise"] = noise.cpu().numpy()
                np.savez_compressed(folder / "arrays.npz", **arrays)
                record = dict(split="rendered_sim", frame=seed, prompt=prompt, variants=metrics, scene_details=details)
                (folder / "metrics.json").write_text(json.dumps(record, indent=2))
                records.append(record)
            finally:
                scene.close()
        (args.output_dir / "summary.json").write_text(json.dumps(records, indent=2))
        metadata.update(status="complete", num_samples_saved=len(records))
    except BaseException as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_metadata()
    render_report(args.output_dir, args.output_dir / "figures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--clip-cache-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scene-seeds", type=int, nargs="+", default=[0, 1, 2])
    run(parser.parse_args())

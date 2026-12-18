"""Offline attention and paired visual-perturbation audit of a trained DiT.

Uses existing validation videos, state rows and calibrated CaPE sidecars. No
training, rendering, data preparation, compiler cache changes or downloads.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
from torch.nn import functional as F

from abc_minimal.config import ClipConfig, DiTConfig
from abc_minimal.preprocess import (
    NORM_PRESETS, augment_and_normalize, normalize, preset_for_backbone,
    resize_with_pad, unnormalize,
)

JOINTS = [*range(6), *range(7, 13)]
VARIANTS = ("clean", "repeat", "darker", "brighter", "contrast", "blur", "sensor_noise")


def attention_weights(module, query, key):
    """Reconstruct QK probabilities without replacing the module's forward."""
    if (not module.batch_first or not module._qkv_same_embed_dim
            or module.bias_k is not None or module.bias_v is not None
            or module.add_zero_attn or module.training):
        raise ValueError("audit expects the existing eval-mode, batch-first DiT attention")
    dim, heads = module.embed_dim, module.num_heads
    bias = module.in_proj_bias
    q = F.linear(query.detach(), module.in_proj_weight[:dim],
                 None if bias is None else bias[:dim])
    k = F.linear(key.detach(), module.in_proj_weight[dim:2 * dim],
                 None if bias is None else bias[dim:2 * dim])
    q = q.reshape(q.shape[0], q.shape[1], heads, dim // heads).transpose(1, 2)
    k = k.reshape(k.shape[0], k.shape[1], heads, dim // heads).transpose(1, 2)
    return (q.float() @ k.float().transpose(-1, -2) / (dim // heads) ** .5).softmax(-1).mean(1)


class ActionImageAttention:
    """Record action -> camera queries -> CLS/patch attention.

    This is a composition of local attention probabilities, not full attribution:
    DINO tokens are already contextualized, and gates, values and residual paths
    also affect actions. CLS mass is retained separately from the spatial map.
    """

    def __init__(self, model, start=0, stop=15):
        self.model, self.start, self.stop = model, start, stop
        self.pool, self.action_sum, self.calls, self.handles = {}, None, 0, []

    def _pool_hook(self, camera):
        def hook(module, args, kwargs):
            self._check_masks(args, kwargs)
            weights = attention_weights(module, args[0], args[1])
            if weights.shape[0] != 1:
                raise ValueError("audit expects one observation at a time")
            self.pool[camera] = weights[0].detach().cpu()
        return hook

    @staticmethod
    def _check_masks(args, kwargs):
        if (len(args) > 3 or kwargs.get("attn_mask") is not None
                or kwargs.get("key_padding_mask") is not None or kwargs.get("is_causal", False)):
            raise ValueError("masked attention is not supported by this recorder")

    def _action_hook(self, module, args, kwargs):
        self._check_masks(args, kwargs)
        weights = attention_weights(module, args[0], args[1])
        if weights.shape[0] != 1 or not 0 <= self.start < self.stop <= weights.shape[1]:
            raise ValueError("invalid batch or action-token interval")
        values = weights[0, self.start:self.stop].mean(0).detach().cpu()
        self.action_sum = values if self.action_sum is None else self.action_sum + values
        self.calls += 1

    def __enter__(self):
        for camera in self.model.camera_keys:
            self.handles.append(self.model.apool[camera].attention.register_forward_pre_hook(
                self._pool_hook(camera), with_kwargs=True))
        for block in self.model.blocks:
            self.handles.append(block.cross_attn.register_forward_pre_hook(
                self._action_hook, with_kwargs=True))
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()

    def result(self):
        if not self.calls or set(self.pool) != set(self.model.camera_keys):
            raise ValueError("incomplete attention recording")
        action = self.action_sum / self.calls
        count = self.model.config.vision_pool_num_queries
        if len(action) != len(self.model.camera_keys) * count:
            raise ValueError("camera/query token layout differs from the recorder")
        result = {}
        for index, camera in enumerate(self.model.camera_keys):
            result[camera] = (action[index * count:(index + 1) * count] @ self.pool[camera]).numpy()
        if not np.isclose(sum(v.sum() for v in result.values()), 1., atol=2e-5):
            raise ValueError("composed attention did not conserve CLS + patch probability")
        return result


def valid_pixels(raw, size=224):
    height, width = raw.shape[-2:]
    return resize_with_pad(torch.ones(height, width, 1), size, size)[..., 0].bool()


def sample_masks(folder, raw):
    """Use recorded geometry, never guess padding by searching for black pixels."""
    from abc_minimal.camera_parameters import load_camera_directions, load_camera_parameters

    metadata = json.loads((folder / "episode_metadata.json").read_text())
    calibrated = {}
    if (folder / "camera_parameters.json").is_file():
        description, _ = load_camera_parameters(str(folder.resolve()))
        directions = load_camera_directions(str(folder.resolve()))
        calibrated = {camera: directions[index].norm(dim=0) > .5
                      for index, camera in enumerate(description["camera_keys"])}
    result = {}
    for camera, image in raw.items():
        height, width = image.shape[-2:]
        if camera in calibrated:
            mask = calibrated[camera].float()
            if mask.shape != (height, width):
                raise ValueError(f"camera directions/RGB grid differs: {folder}/{camera}")
        else:
            source = metadata.get("source_camera_resolutions", {}).get(camera)
            if source is None:
                raise ValueError(f"no recorded source size/direction mask for {folder}/{camera}; refusing to guess letterbox")
            source_w, source_h = source
            mask = resize_with_pad(torch.ones(source_h, source_w, 1), height, width)[..., 0]
        mask = resize_with_pad(mask[..., None], 224, 224)[..., 0] > .999
        if not mask.any():
            raise ValueError(f"empty camera content mask: {folder}/{camera}")
        result[camera] = mask
    return result


def perturb_images(images, masks, preset, variant, seed):
    """Photometric changes only; preserve all letterbox pixels and geometry."""
    mean, std = NORM_PRESETS[preset]
    result = {}
    for camera, image in images.items():
        x = image.detach().cpu()
        rgb = (x * (std + 1e-6) + mean).clamp(0, 1)
        if variant in ("clean", "repeat"):
            result[camera] = image.clone()
            continue
        if variant == "darker":
            changed = rgb * .8
        elif variant == "brighter":
            changed = rgb * 1.2
        elif variant == "contrast":
            center = rgb[:, masks[camera]].mean()
            changed = (rgb - center) * .8 + center
        elif variant == "blur":
            pixels = (rgb.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            changed = torch.from_numpy(np.asarray(
                Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(1.2))).copy()
            ).permute(2, 0, 1).float() / 255
        elif variant == "sensor_noise":
            camera_seed = int.from_bytes(hashlib.sha256(camera.encode()).digest()[:4], "little")
            rng = torch.Generator().manual_seed(seed + camera_seed)
            changed = rgb + torch.randn(rgb.shape, generator=rng) * .01
        else:
            raise ValueError(f"unknown perturbation {variant}")
        changed = (changed.clamp(0, 1) - mean) / (std + 1e-6)
        # Keep normalized padding bit-for-bit, including pixels affected by blur.
        result[camera] = torch.where(masks[camera][None], changed, x).to(image)
    return result


def js_divergence(clean, changed):
    p = np.concatenate(list(clean.values())).astype(np.float64)
    q = np.concatenate(list(changed.values())).astype(np.float64)
    p, q = p / p.sum(), q / q.sum()
    middle = (p + q) / 2
    return float(.5 * np.sum(p * np.log((p + 1e-30) / (middle + 1e-30)))
                 + .5 * np.sum(q * np.log((q + 1e-30) / (middle + 1e-30))))


def action_metrics(actions, baseline, target, stats, start, stop):
    pred = unnormalize(actions, stats)[start:stop]
    reference = unnormalize(baseline, stats)[start:stop]
    delta = pred - reference
    return {
        "joint_delta_rms_deg": float(np.rad2deg(np.sqrt(np.mean(delta[:, JOINTS] ** 2)))),
        "joint_delta_max_deg": float(np.rad2deg(np.abs(delta[:, JOINTS]).max())),
        "gripper_delta_rms_native": float(np.sqrt(np.mean(delta[:, [6, 13]] ** 2))),
        "normalized_action_delta_rms": float(np.sqrt(np.mean((actions[start:stop] - baseline[start:stop]) ** 2))),
        "normalized_target_mse": float(np.mean((actions[start:stop] - target[start:stop]) ** 2)),
    }


def attention_metrics(weights, masks, grid):
    result = {}
    for camera, value in weights.items():
        if len(value) != grid[0] * grid[1] + 1:
            raise ValueError("expected CLS plus the actual patch grid; refusing a guessed reshape")
        valid = F.avg_pool2d(masks[camera].float()[None, None], 16, 16)[0, 0].numpy()
        patch = value[1:].reshape(grid)
        result[camera] = {
            "camera_mass": float(value.sum()),
            "cls_mass": float(value[0]),
            "patch_mass": float(patch.sum()),
            "letterbox_mass_fractional_patch_area": float((patch * (1 - valid)).sum()),
        }
    return result


def save_sheet(path, panels, masks, preset):
    cameras = tuple(panels[0][1])
    peak = max(float(weights[c][1:].max()) for _, _, weights in panels for c in cameras)
    mean, std = NORM_PRESETS[preset]
    sheet = Image.new("RGB", (len(panels) * 224, len(cameras) * 250), "white")
    draw = ImageDraw.Draw(sheet)
    for col, (name, images, weights) in enumerate(panels):
        for row, camera in enumerate(cameras):
            rgb = (images[camera].cpu() * (std + 1e-6) + mean).clamp(0, 1).permute(1, 2, 0).numpy()
            h, w = rgb.shape[:2]
            heat = torch.from_numpy(weights[camera][1:].reshape(h // 16, w // 16))
            heat = F.interpolate(heat[None, None], (h, w), mode="bilinear", align_corners=False)[0, 0].numpy()
            intensity = np.clip(heat / max(peak, 1e-20), 0, 1)
            color = np.stack((intensity, 1 - np.abs(2 * intensity - 1), 1 - intensity), -1)
            overlay = .55 * rgb + .45 * color
            overlay[~masks[camera].numpy()] = rgb[~masks[camera].numpy()]
            pixels = Image.fromarray((overlay * 255).round().astype(np.uint8))
            sheet.paste(pixels, (col * 224, row * 250 + 26))
            draw.text((col * 224 + 4, row * 250 + 5), f"{camera}: {name}", fill="black")
    sheet.save(path)


def selected_frames(episodes, count, per_episode, seed):
    if not episodes:
        raise ValueError("no usable validation episodes")
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(episodes), size=min(count, len(episodes)), replace=False))
    for index in indices:
        episode = episodes[index]
        usable = episode[2]
        frames = np.unique(np.rint(np.linspace(.15, .85, per_episode) * (usable - 1)).astype(int))
        for frame in frames:
            yield episode, int(frame)


def validation_roots(ckpt, overrides, splits):
    config = ckpt.get("train_config", {})
    result = {}
    for split in splits:
        if split not in ("val_real", "val_sim"):
            raise ValueError("this audit only accepts val_real/val_sim")
        domain = "real" if split == "val_real" else "sim"
        root = overrides.get(domain) or config.get(f"{domain}_cache_root") or config.get("cache_root")
        if not root:
            raise ValueError(f"no saved {domain} cache root; supply --{domain}-cache-root")
        path = Path(root).expanduser() / split
        if not path.is_dir():
            raise ValueError(f"validation split is not a directory: {path}; supply its physical cache root")
        result[split] = path
    return result


def load_sample(episode, frame, config, stats, average):
    from abc_minimal.camera_parameters import episode_plucker
    from abc_minimal.dataloader import _prompt_at, decode_frame, read_state_action_rows

    folder, length, _, cameras, _, timeline = episode
    rows = read_state_action_rows(folder, frame, frame + config.chunk_length, config)
    if not np.isfinite(rows).all():
        raise ValueError(f"nonfinite retained state/actions: {folder}, frame {frame}")
    raw = decode_frame(folder, frame, length, cameras, config.camera_keys)
    rays = None
    if config.use_cape:
        rays = episode_plucker(folder, frame, rows[0, :config.state_dim], length,
                               {c: raw[c] for c in config.cape_cameras},
                               reference_frame=config.cape_reference_frame,
                               average_from_reference=average)
    processed = augment_and_normalize(raw, False, preset_for_backbone(config.vision_backbone),
                                      plucker_maps=rays)
    images, rays = processed if rays is not None else (processed, None)
    return {
        "state": torch.from_numpy(normalize(rows[0, :config.state_dim], stats["state"]).astype(np.float32)),
        "actions": torch.from_numpy(normalize(rows[:, config.state_dim:], stats["actions"]).astype(np.float32)),
        "images": images, "plucker": rays, "prompt": _prompt_at(timeline, frame),
    }, sample_masks(folder, raw)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--real-cache-root")
    result.add_argument("--sim-cache-root")
    result.add_argument("--splits", nargs="+", choices=("val_real", "val_sim"), default=["val_real", "val_sim"])
    result.add_argument("--episodes-per-split", type=int, default=4)
    result.add_argument("--frames-per-episode", type=int, default=3)
    result.add_argument("--seed", type=int, default=20261218)
    result.add_argument("--diffusion-steps", type=int, default=10)
    result.add_argument("--prefix-length", type=int, default=4)
    result.add_argument("--execute-steps", type=int, default=15)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--clip-cache-dir", type=Path, default=Path.home() / ".cache/clip")
    return result


@torch.no_grad()
def run(args):
    from abc_minimal.cape import AVERAGE_CAMERA_FRAMES, validate_cape_checkpoint
    from abc_minimal.dataloader import scan_episodes
    from abc_minimal.determinism import configure_determinism
    from abc_minimal.dit import CLIPTextEmbedder, DiTPolicy, load_pretrained
    from abc_minimal.policy import resolve_norm_stats, resolve_trained_max_prefix

    if min(args.episodes_per_split, args.frames_per_episode, args.diffusion_steps) < 1:
        raise ValueError("sample counts and diffusion steps must be positive")
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    if not checkpoint.stat().st_size:
        raise ValueError("empty checkpoint")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("output directory must be new or empty; preserve earlier audits")
    configure_determinism(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable on this node")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    saved_model = ckpt.get("model_config")
    if not isinstance(saved_model, dict):
        raise ValueError("checkpoint needs saved model_config; refusing architecture defaults")
    config = DiTConfig(**saved_model)
    if config.state_dim != 14 or config.action_dim != 14:
        raise ValueError("joint/gripper metrics require this repo's 14D bimanual layout")
    if not 0 <= args.prefix_length < args.execute_steps <= config.chunk_length:
        raise ValueError("require 0 <= prefix-length < execute-steps <= chunk_length")
    if args.prefix_length and args.prefix_length >= resolve_trained_max_prefix(ckpt):
        raise ValueError("requested prefix was not within the checkpoint's training bound")
    prompt = ckpt.get("train_config", {}).get("prompt", {})
    if prompt.get("use_subtask_as_prompt") or prompt.get("use_operator_id_as_prompt"):
        raise ValueError("this entrypoint needs task-only prompts; conditioned prompt audits need their saved label maps")
    roots = validation_roots(ckpt, {"real": args.real_cache_root, "sim": args.sim_cache_root}, args.splits)
    stats = resolve_norm_stats(ckpt, None)
    average = None
    if config.use_cape:
        validate_cape_checkpoint(ckpt, config.cape_cameras, config.cape_reference_frame)
        if config.cape_reference_frame in AVERAGE_CAMERA_FRAMES:
            average = np.linalg.inv(np.asarray(ckpt["camera_average_pose"], dtype=np.float64))
    clip = ClipConfig(cache_dir=str(args.clip_cache_dir.expanduser()))
    for name in (clip.model_name, clip.bpe_name):
        asset = Path(clip.cache_dir) / name
        if not asset.is_file() or not asset.stat().st_size:
            raise ValueError(f"existing CLIP asset required; no downloads in audit: {asset}")
    model = DiTPolicy(config).to(device).eval()
    load_pretrained(model, checkpoint)
    embedder = CLIPTextEmbedder(clip, device=device)
    preset = preset_for_backbone(config.vision_backbone)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "status": "running", "checkpoint": str(checkpoint),
        "checkpoint_size": checkpoint.stat().st_size,
        "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
        "checkpoint_step": ckpt.get("global_step", ckpt.get("step")),
        "model_config": asdict(config), "camera_average_pose": ckpt.get("camera_average_pose"),
        "roots": {k: str(v) for k, v in roots.items()}, "seed": args.seed,
        "data_manifests": {
            split: json.loads(marker.read_text())
            for split, path in roots.items()
            for marker in [path.parent / "timeoffset_experiment.json"] if marker.is_file()
        },
        "diffusion_steps": args.diffusion_steps, "prefix_length": args.prefix_length,
        "execute_steps": args.execute_steps,
        "protocol": "offline validation; fixed ground-truth action prefix, task, state, CaPE and sampling noise per pair",
        "attention": "mean over heads, non-prefix executed action tokens, all DiT layers and diffusion steps; compose with per-camera pooling",
        "limitations": [
            "Qualitative composed attention is not causal attribution; CLS and DINO tokens contain global context.",
            "Photometric perturbations are not isolated background interventions or changed-camera tests.",
            "No task-region masks, background shortcut verdict, or closed-loop success measurement.",
            "Validation clips may share a source sequence; frames are not independent statistical trials.",
        ],
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    records = []
    print(f"[audit] checkpoint={checkpoint}; offline only; sources={roots}", flush=True)
    try:
        for split, root in roots.items():
            default_task = "sim_load_the_plates_into_the_dish_rack" if split == "val_sim" else "load_the_plates_into_the_dish_rack"
            episodes = scan_episodes(root, default_task, config)
            if not episodes:
                raise ValueError(f"no usable episodes: {root}")
            for episode, frame in selected_frames(episodes, args.episodes_per_split, args.frames_per_episode, args.seed):
                sample, masks = load_sample(episode, frame, config, stats, average)
                sample_seed = args.seed + len(records)
                rng = torch.Generator(device=device).manual_seed(sample_seed)
                noise = torch.randn(1, config.chunk_length, config.action_dim, device=device, generator=rng)
                batch = {k: sample[k][None].to(device) for k in ("state", "actions")}
                batch["task_vec_clip"] = embedder.encode([sample["prompt"]]).to(device)
                if sample["plucker"] is not None:
                    batch["plucker"] = {c: v[None].to(device) for c, v in sample["plucker"].items()}
                folder = args.output_dir / f"{split}_{len(records):04d}_{episode[0].name}_f{frame:06d}"
                folder.mkdir()
                panels, arrays, metrics = [], {}, {}
                baseline = baseline_attention = None
                options = dict(num_steps=args.diffusion_steps, noise=noise.clone())
                batch["images"] = {c: v[None].to(device) for c, v in sample["images"].items()}
                if args.prefix_length:
                    unrecorded = model.sample_actions_rtc(
                        batch, batch["actions"].clone(), prefix_length=args.prefix_length, **options)
                else:
                    unrecorded = model.sample_actions(batch, **options)
                unrecorded = unrecorded[0].float().cpu().numpy()
                for variant in VARIANTS:
                    images = perturb_images(sample["images"], masks, preset, variant, sample_seed)
                    batch["images"] = {c: v[None].to(device) for c, v in images.items()}
                    options = dict(num_steps=args.diffusion_steps, noise=noise.clone())
                    with ActionImageAttention(model, args.prefix_length, args.execute_steps) as recorder:
                        if args.prefix_length:
                            actions = model.sample_actions_rtc(batch, batch["actions"].clone(),
                                                               prefix_length=args.prefix_length, **options)
                        else:
                            actions = model.sample_actions(batch, **options)
                    actions = actions[0].float().cpu().numpy()
                    weights = recorder.result()
                    if not np.isfinite(actions).all():
                        raise ValueError(f"nonfinite actions: {folder}, {variant}")
                    if baseline is None:
                        if not np.array_equal(actions, unrecorded):
                            raise RuntimeError("attention recorder changed actions; refusing this audit")
                        baseline, baseline_attention = actions, weights
                    elif variant == "repeat" and not np.array_equal(actions, baseline):
                        raise RuntimeError("identical-input repeat changed actions; paired comparison is invalid")
                    values = action_metrics(actions, baseline, sample["actions"].numpy(),
                                            stats["actions"], args.prefix_length, args.execute_steps)
                    values["attention_js_nats"] = js_divergence(baseline_attention, weights)
                    grid = tuple(size // 16 for size in next(iter(images.values())).shape[-2:])
                    values["attention_by_camera"] = attention_metrics(weights, masks, grid)
                    metrics[variant] = values
                    arrays[f"{variant}_normalized_actions"] = actions
                    for camera, value in weights.items():
                        arrays[f"{variant}_{camera}_attention_cls_patches"] = value
                        arrays[f"{variant}_{camera}_normalized_rgb"] = images[camera].cpu().numpy()
                    panels.append((variant, images, weights))
                arrays.update(state=sample["state"].numpy(), target_actions=sample["actions"].numpy(),
                              sampling_noise=noise.cpu().numpy())
                if sample["plucker"] is not None:
                    arrays.update({f"{c}_plucker": v.numpy() for c, v in sample["plucker"].items()})
                np.savez_compressed(folder / "arrays.npz", **arrays)
                save_sheet(folder / "attention.png", panels, masks, preset)
                record = dict(split=split, episode=str(episode[0]), frame=frame,
                              prompt=sample["prompt"], noise_seed=sample_seed, variants=metrics)
                (folder / "metrics.json").write_text(json.dumps(record, indent=2))
                records.append(record)
                print(f"[audit] {len(records)} samples saved: {folder}", flush=True)
        summary = {"num_samples": len(records), "by_split": {}}
        for split in roots:
            samples = [r for r in records if r["split"] == split]
            summary["by_split"][split] = {}
            for variant in VARIANTS:
                fields = ("joint_delta_rms_deg", "joint_delta_max_deg", "gripper_delta_rms_native",
                          "normalized_action_delta_rms", "normalized_target_mse", "attention_js_nats")
                summary["by_split"][split][variant] = {
                    field: {"median": float(np.median(values)), "p90": float(np.quantile(values, .9)),
                            "max": float(np.max(values))}
                    for field in fields
                    for values in [[r["variants"][variant][field] for r in samples]]
                }
        summary["interpretation"] = "Screening measurements only; no automatic shortcut/no-shortcut verdict."
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        metadata["status"] = "complete"
    except BaseException as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        metadata["num_samples_saved"] = len(records)
        (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"[audit] COMPLETE {args.output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    run(parser().parse_args())

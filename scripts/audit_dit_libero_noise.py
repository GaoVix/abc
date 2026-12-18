"""Retest saved clean DiT observations with LIBERO-Plus sensor corruptions."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from abc_minimal.config import ClipConfig, DiTConfig
from abc_minimal.preprocess import NORM_PRESETS, preset_for_backbone
from scripts.audit_dit_visual_shortcuts import ActionImageAttention, action_metrics, attention_metrics, js_divergence
from scripts.libero_plus_corruptions import FAMILIES, UPSTREAM, corrupt
from scripts.render_dit_attention_comparison import inputs


def conditions(severities):
    return ["clean", "repeat"] + [f"{family}_s{level}" for family in FAMILIES for level in severities]


def changed_images(images, masks, preset, condition, seed):
    result = {c: v.clone() for c, v in images.items()}
    if condition in ("clean", "repeat"):
        return result, {}
    family, level = condition.rsplit("_s", 1)
    mean, std = NORM_PRESETS[preset]
    x = images["top"].cpu()
    rgb = ((x * (std + 1e-6) + mean).clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    # Couple the random angle/fractal/shuffle across severities within a family.
    family_seed = (seed + int.from_bytes(hashlib.sha256(family.encode()).digest()[:4], "little")) % 2**32
    pixels, params = corrupt(rgb, family, int(level), family_seed)
    value = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float() / 255
    value = (value - mean) / (std + 1e-6)
    result["top"] = torch.where(torch.as_tensor(masks["top"])[None], value, x)
    return result, params


def summarize(records, variants):
    fields = ("joint_delta_rms_deg", "joint_delta_max_deg", "gripper_delta_rms_native",
              "normalized_action_delta_rms", "normalized_target_mse", "attention_js_nats")
    return {"num_samples": len(records), "by_split": {
        split: {v: {field: {"median": float(np.median(values)), "p90": float(np.quantile(values, .9)),
                            "max": float(np.max(values))}
                    for field in fields for values in [[r["variants"][v][field] for r in records if r["split"] == split]]}
                for v in variants} for split in sorted({r["split"] for r in records})}}


@torch.no_grad()
def run(args):
    from abc_minimal.determinism import configure_determinism
    from abc_minimal.dit import CLIPTextEmbedder, DiTPolicy, load_pretrained
    from abc_minimal.policy import resolve_norm_stats, resolve_trained_max_prefix

    previous = json.loads((args.source_report / "metadata.json").read_text())
    if previous["status"] != "complete":
        raise ValueError("source audit must be complete")
    checkpoint = args.checkpoint.resolve(strict=True)
    if str(checkpoint) != previous["checkpoint"] or checkpoint.stat().st_size != previous["checkpoint_size"]:
        raise ValueError("must use the exact checkpoint recorded in the source audit")
    if checkpoint.stat().st_mtime_ns != previous["checkpoint_mtime_ns"]:
        raise ValueError("checkpoint changed since source audit")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("output directory must be new/empty")
    configure_determinism(previous["seed"])
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    config = DiTConfig(**ckpt["model_config"])
    if asdict(config) != previous["model_config"]:
        # JSON turns tuples into lists.
        if json.loads(json.dumps(asdict(config))) != previous["model_config"]:
            raise ValueError("model config changed")
    start, stop, steps = (previous[k] for k in ("prefix_length", "execute_steps", "diffusion_steps"))
    if start and start >= resolve_trained_max_prefix(ckpt):
        raise ValueError("invalid saved action prefix")
    clip = ClipConfig(cache_dir=str(args.clip_cache_dir))
    for name in (clip.model_name, clip.bpe_name):
        if not (args.clip_cache_dir / name).is_file() or not (args.clip_cache_dir / name).stat().st_size:
            raise ValueError(f"existing CLIP asset missing: {name}")
    device = torch.device(args.device)
    model = DiTPolicy(config).to(device).eval()
    load_pretrained(model, checkpoint)
    embedder = CLIPTextEmbedder(clip, device=device)
    stats = resolve_norm_stats(ckpt, None)
    preset = preset_for_backbone(config.vision_backbone)
    variants = conditions(args.severities)
    metadata = dict(previous, status="running", source_report=str(args.source_report), conditions=variants,
                    upstream=UPSTREAM, severities=args.severities,
                    protocol="LIBERO-Plus five sensor corruptions at the policy's 224px input; top only; padding restored; all other inputs fixed",
                    adaptations=["Our third camera remains clean, alongside the wrist camera(s).",
                                 "Real exported letterbox pixels are restored after corruption.",
                                 "One local RandomState per sample/family, coupled across severities.",
                                 "ImageMagick system version can differ from upstream; Gaussian uses SciPy with skimage defaults."],
                    source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                   (Path(__file__), ROOT / "scripts/libero_plus_corruptions.py")})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    def save_metadata():
        (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    save_metadata()
    try:
        for path in sorted(args.source_report.glob("*/metrics.json")):
            source = inputs(path.parent, previous)
            record, archive, masks = source["record"], source["arrays"], source["masks"]
            images = {c: torch.from_numpy(archive[f"clean_{c}_normalized_rgb"].copy()) for c in config.camera_keys}
            batch = {"state": torch.from_numpy(archive["state"].copy())[None].to(device),
                     "actions": torch.from_numpy(archive["target_actions"].copy())[None].to(device),
                     "task_vec_clip": embedder.encode([record["prompt"]]).to(device)}
            if config.use_cape:
                batch["plucker"] = {c: torch.from_numpy(archive[f"{c}_plucker"].copy())[None].to(device) for c in config.cape_cameras}
            noise = torch.from_numpy(archive["sampling_noise"].copy()).to(device)
            def sample():
                if start:
                    return model.sample_actions_rtc(batch, batch["actions"].clone(), prefix_length=start, num_steps=steps, noise=noise.clone())
                return model.sample_actions(batch, num_steps=steps, noise=noise.clone())
            batch["images"] = {c: x[None].to(device) for c, x in images.items()}
            unrecorded = sample()[0].float().cpu().numpy()
            if not np.array_equal(unrecorded, archive["clean_normalized_actions"]):
                raise RuntimeError("saved clean inference did not reproduce exactly; refusing paired comparison")
            output = args.output_dir / path.parent.name
            output.mkdir()
            arrays = {k: archive[k].copy() for k in ("state", "target_actions", "sampling_noise")}
            arrays.update({f"{c}_valid_mask": m for c, m in masks.items()})
            metrics, parameters = {}, {}
            baseline = baseline_attention = None
            for condition in variants:
                changed, params = changed_images(images, masks, preset, condition, record["noise_seed"])
                batch["images"] = {c: x[None].to(device) for c, x in changed.items()}
                with ActionImageAttention(model, start, stop) as recorder:
                    actions = sample()[0].float().cpu().numpy()
                weights = recorder.result()
                if not np.isfinite(actions).all():
                    raise RuntimeError("nonfinite model actions")
                if condition == "clean":
                    if not np.array_equal(actions, unrecorded):
                        raise RuntimeError("attention hooks changed inference")
                    baseline, baseline_attention = actions, weights
                if condition == "repeat" and not np.array_equal(actions, baseline):
                    raise RuntimeError("identical inputs did not reproduce")
                values = action_metrics(actions, baseline, archive["target_actions"], stats["actions"], start, stop)
                values.update(attention_js_nats=js_divergence(baseline_attention, weights),
                              attention_by_camera=attention_metrics(weights, {c: torch.as_tensor(m) for c, m in masks.items()}, (14, 14)))
                metrics[condition], parameters[condition] = values, params
                arrays[f"{condition}_normalized_actions"] = actions
                for camera in config.camera_keys:
                    arrays[f"{condition}_{camera}_normalized_rgb"] = changed[camera].numpy()
                    arrays[f"{condition}_{camera}_attention_cls_patches"] = weights[camera]
                print(f"[noise] {len(records)+1}/24 {condition} RMS={values['joint_delta_rms_deg']:.4f}deg JS={values['attention_js_nats']:.6f}", flush=True)
            archive.close()
            np.savez_compressed(output / "arrays.npz", **arrays)
            record = dict(record, variants=metrics, corruption_parameters=parameters)
            (output / "metrics.json").write_text(json.dumps(record, indent=2))
            records.append(record)
            metadata["num_samples_saved"] = len(records)
            save_metadata()
        if len(records) != previous["num_samples_saved"]:
            raise ValueError("source sample count differs from its completed metadata")
        (args.output_dir / "summary.json").write_text(json.dumps(summarize(records, variants), indent=2))
        metadata["status"] = "complete"
    except BaseException as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_metadata()
    print(f"[noise] COMPLETE {args.output_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--clip-cache-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--severities", type=int, choices=range(1, 11), nargs="+", default=[1, 5, 10])
    run(parser.parse_args())

"""Render existing DiT audit arrays with explicit, reproducible color scales.

No model/checkpoint loading, inference, video decoding or downloads. The LIT
paper specifies composed action-to-image attention but does not specify the
numeric normalization of its published Figure 4. Neither output below claims
to reproduce that unknown normalization or the LIBERO-Plus perturbations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

from abc_minimal.preprocess import NORM_PRESETS, preset_for_backbone
from scripts.audit_dit_visual_shortcuts import sample_masks

CONDITIONS = ("clean", "darker", "brighter", "contrast", "blur", "sensor_noise")
LABELS = ("Clean", "RGB x0.8", "RGB x1.2", "Contrast x0.8", "Blur r=1.2px", "Noise sigma=0.01")
MODES = ("relative", "shared_probability")


def jet(values):
    """Classic blue/cyan/green/yellow/red display palette; RGB in [0,1]."""
    x = np.asarray(values)
    return np.stack([np.clip(1.5 - np.abs(4 * x - center), 0, 1)
                     for center in (3, 2, 1)], axis=-1)


def pixel_attention(vector, shape):
    height, width = shape
    grid = (height // 16, width // 16)
    vector = np.asarray(vector)
    if height % 16 or width % 16 or vector.shape != (1 + grid[0] * grid[1],):
        raise ValueError("expected one CLS token followed by the actual 16px patch grid")
    if not np.isfinite(vector).all() or (vector < 0).any():
        raise ValueError("attention probabilities must be finite and nonnegative")
    patches = torch.from_numpy(vector[1:].astype(np.float32)).reshape(1, 1, *grid)
    return F.interpolate(patches, shape, mode="bilinear", align_corners=False)[0, 0].numpy()


def scale_attention(heat, mask, mode, shared_max):
    valid = heat[np.asarray(mask, dtype=bool)]
    if not len(valid):
        raise ValueError("empty content mask")
    if mode == "relative":
        low, high = float(valid.min()), float(valid.max())
    elif mode == "shared_probability":
        low, high = 0., float(shared_max)
    else:
        raise ValueError(f"unknown scale {mode}")
    if high - low <= 1e-12:
        return np.zeros_like(heat), (low, high)
    return np.clip((heat - low) / (high - low), 0, 1), (low, high)


def overlay(rgb, heat, mask, mode, shared_max, alpha=.45):
    intensity, limits = scale_attention(heat, mask, mode, shared_max)
    mixed = (1 - alpha) * rgb + alpha * jet(intensity)
    mixed[~mask] = rgb[~mask]
    return np.clip(mixed, 0, 1), limits


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def inputs(directory, metadata):
    record = json.loads((directory / "metrics.json").read_text())
    folder = Path(record["episode"])
    episode_meta = json.loads((folder / "episode_metadata.json").read_text())
    manifest = folder / "camera_parameters.json"
    grid = json.loads(manifest.read_text())["ray_image_size"] if manifest.is_file() else None
    cameras = metadata["model_config"]["camera_keys"]
    # Recover the original exported grid from metadata. sample_masks then
    # performs the same resize/pad as the original audit, without reading RGB.
    raw = {}
    for camera in cameras:
        if grid is not None:
            height, width = grid
        else:
            width, height = episode_meta.get("camera_resolutions", {}).get(camera, (224, 224))
        raw[camera] = torch.empty(3, height, width)
    masks = {c: v.numpy() for c, v in sample_masks(folder, raw).items()}
    arrays = np.load(directory / "arrays.npz", allow_pickle=False)
    return {"directory": directory, "record": record, "arrays": arrays, "masks": masks}


def decoded_rgb(sample, camera, condition, preset):
    value = sample["arrays"][f"{condition}_{camera}_normalized_rgb"]
    mean, std = (x.numpy() for x in NORM_PRESETS[preset])
    rgb = np.clip(value * (std + 1e-6) + mean, 0, 1).transpose(1, 2, 0)
    if not np.isfinite(rgb).all():
        raise ValueError("nonfinite saved RGB")
    return rgb


def draw_figure(path, samples, camera, mode, shared_max, preset, metadata):
    side, gap, left, header = 224, 8, 175, 95
    row_height, footer = 254, 165
    width = left + len(CONDITIONS) * (side + gap) + 12
    height = header + len(samples) * 2 * row_height + footer
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 8), f"DiT state_only | {camera} camera | {mode}", font=font(22, True), fill="black")
    draw.text((12, 38), "Composed action -> camera queries -> image patches; original audit outputs", font=font(16), fill="black")
    for col, label in enumerate(LABELS):
        draw.text((left + col * (side + gap), 69), label, font=font(16), fill="black")
    limits_used = []
    for index, sample in enumerate(samples):
        record, mask = sample["record"], sample["masks"][camera]
        y0 = header + index * 2 * row_height
        label = f"{record['split']}\nf{record['frame']}"
        draw.multiline_text((10, y0 + 65), label + "\nRaw RGB", font=font(18), fill="black", spacing=5)
        draw.multiline_text((10, y0 + row_height + 65), label + "\nDiT attention", font=font(18), fill="black", spacing=5)
        for col, condition in enumerate(CONDITIONS):
            rgb = decoded_rgb(sample, camera, condition, preset)
            vector = sample["arrays"][f"{condition}_{camera}_attention_cls_patches"]
            heat = pixel_attention(vector, rgb.shape[:2])
            mixed, limits = overlay(rgb, heat, mask, mode, shared_max)
            x = left + col * (side + gap)
            for y, pixels in ((y0, rgb), (y0 + row_height, mixed)):
                picture = Image.fromarray((pixels * 255).round().astype(np.uint8))
                sheet.paste(picture, (x, y))
            mass = record["variants"][condition]["attention_by_camera"][camera]
            draw.text((x, y0 + row_height + side + 4),
                      f"cam {100 * mass['camera_mass']:.1f}% | CLS {100 * mass['cls_mass']:.1f}%",
                      font=font(13), fill="black")
            limits_used.append({"sample": sample["directory"].name, "condition": condition,
                                "camera": camera, "low": limits[0], "high": limits[1]})
    y = height - footer + 12
    if mode == "relative":
        title = "Relative within each panel: (attention - min) / (max - min), valid image pixels only"
        low, high = 0., 1.
    else:
        title = "Composed probability per image patch; ONE scale across all saved samples/cameras/conditions"
        low, high = 0., shared_max
    draw.text((12, y), title, font=font(16), fill="black")
    bar = np.tile(jet(np.linspace(0, 1, 400))[None], (18, 1, 1))
    sheet.paste(Image.fromarray((bar * 255).round().astype(np.uint8)), (180, y + 28))
    for fraction in (0, .25, .5, .75, 1):
        text = f"{low + fraction * (high - low):.4g}"
        draw.text((180 + round(fraction * 400), y + 49), text, font=font(13), fill="black")
    draw.text((12, y + 78), "CLS is nonspatial and excluded from the heatmap; padding is kept unchanged; RGB/heat blend = 55/45.", font=font(14), fill="black")
    draw.text((12, y + 99), "LIT Figure 4 exact normalization was not found in the inspected sources; absolute cross-model scales are not established.", font=font(14), fill="black")
    draw.text((12, y + 120), f"Flow steps {metadata['diffusion_steps']}; action positions {metadata['prefix_length']}..{metadata['execute_steps']-1}; mean over heads/layers/steps.", font=font(14), fill="black")
    sheet.save(path)
    return limits_used


def run(report_dir, output_dir):
    report_dir, output_dir = Path(report_dir).resolve(), Path(output_dir).resolve()
    metadata = json.loads((report_dir / "metadata.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError("only render a completed audit")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("output directory must be new or empty")
    preset = preset_for_backbone(metadata["model_config"]["vision_backbone"])
    samples = []
    try:
        for path in sorted(report_dir.glob("*/metrics.json")):
            samples.append(inputs(path.parent, metadata))
        if not samples:
            raise ValueError("no saved audit samples")
        selected = []
        for split in ("val_real", "val_sim"):
            candidates = [s for s in samples if s["record"]["split"] == split]
            if candidates:
                selected.append(max(candidates, key=lambda s: s["record"]["variants"]["blur"]["joint_delta_rms_deg"]))
        shared_max = 0.
        for sample in samples:
            for camera, mask in sample["masks"].items():
                for condition in CONDITIONS:
                    image_shape = sample["arrays"][f"{condition}_{camera}_normalized_rgb"].shape[-2:]
                    heat = pixel_attention(sample["arrays"][f"{condition}_{camera}_attention_cls_patches"], image_shape)
                    shared_max = max(shared_max, float(heat[mask].max()))
        output_dir.mkdir(parents=True, exist_ok=True)
        scales = {}
        for camera in metadata["model_config"]["camera_keys"]:
            for mode in MODES:
                name = f"figure4_{camera}_{mode}.png"
                scales[name] = draw_figure(output_dir / name, selected, camera, mode, shared_max, preset, metadata)
                print(f"[render] {output_dir / name}", flush=True)
        receipt = {
            "source_report": str(report_dir), "checkpoint": metadata["checkpoint"],
            "selection": "largest blur joint RMS per domain, explicitly a stress case",
            "selected_samples": [s["directory"].name for s in selected],
            "shared_probability_max": shared_max, "shared_scale_sample_count": len(samples),
            "normalization": {"relative": "per panel valid-pixel min/max", "shared_probability": "zero to one global valid-pixel maximum"},
            "palette": "classic jet-like RGB palette", "heat_alpha": .45,
            "paper_numeric_normalization": "not available in inspected paper/official sources; no exact-scale claim",
            "perturbations": "original mild audit; NOT claimed to match LIBERO-Plus severity or its seven axes",
            "scales": scales,
        }
        (output_dir / "render_metadata.json").write_text(json.dumps(receipt, indent=2))
        print(f"[render] COMPLETE {output_dir}", flush=True)
    finally:
        for sample in samples:
            sample["arrays"].close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.report_dir, args.output_dir)

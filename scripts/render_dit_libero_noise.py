"""Render actual completed noise-audit arrays, with explicit attention scales."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw

from abc_minimal.preprocess import preset_for_backbone
from scripts.libero_plus_corruptions import FAMILIES
from scripts.render_dit_attention_comparison import decoded_rgb, font, jet, overlay, pixel_attention


def draw_grid(path, samples, camera, conditions, labels, mode, maximum, preset, title,
              subtitle="top-only corruptions, wrist RGB / state / CaPE fixed"):
    side, left, gap, header, row_height = 224, 150, 8, 85, 259
    width, height = left + len(conditions) * (side + gap), header + len(samples) * 2 * row_height + 120
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), title, font=font(21, True), fill="black")
    draw.text((12, 36), f"state_only 100k | {camera} | {mode} | {subtitle}", font=font(14), fill="black")
    for col, label in enumerate(labels):
        draw.text((left + col * (side + gap), 62), label, font=font(16), fill="black")
    for index, sample in enumerate(samples):
        row0 = header + index * 2 * row_height
        record, mask = sample["record"], sample["masks"][camera]
        for offset, label in ((0, "Raw RGB"), (row_height, "DiT attention")):
            draw.multiline_text((8, row0 + offset + 55), f"{record['split']}\nf{record['frame']}\n{label}", font=font(17), fill="black", spacing=6)
        for col, condition in enumerate(conditions):
            rgb = decoded_rgb(sample, camera, condition, preset)
            vector = sample["arrays"][f"{condition}_{camera}_attention_cls_patches"]
            heat = pixel_attention(vector, (side, side))
            mixed, _ = overlay(rgb, heat, mask, mode, maximum)
            x = left + col * (side + gap)
            for offset, pixels in ((0, rgb), (row_height, mixed)):
                canvas.paste(Image.fromarray((pixels * 255).round().astype(np.uint8)), (x, row0 + offset))
            metric = record["variants"][condition]
            mass = metric["attention_by_camera"][camera]
            draw.text((x, row0 + side + 5), f"Action RMS delta {metric['joint_delta_rms_deg']:.2f} deg", font=font(13), fill="black")
            draw.text((x, row0 + row_height + side + 5), f"Cam {mass['camera_mass']*100:.1f}% | JS {metric['attention_js_nats']:.4f}", font=font(13), fill="black")
    y = height - 106
    text = "Per-panel valid-pixel min/max -> [0,1]" if mode == "relative" else f"One global composed per-patch probability scale: 0 .. {maximum:.6g}"
    draw.text((12, y), text, font=font(15), fill="black")
    bar = np.tile(jet(np.linspace(0, 1, 320))[None], (15, 1, 1))
    canvas.paste(Image.fromarray((bar * 255).round().astype(np.uint8)), (12, y+27))
    draw.text((12, y+45), "0", font=font(12), fill="black")
    draw.text((300, y+45), "1" if mode == "relative" else f"{maximum:.5g}", font=font(12), fill="black")
    draw.text((12, y+65), "CLS excluded spatially; padding unchanged; RGB/heat = 55/45. Attention is qualitative, not causal attribution.", font=font(13), fill="black")
    draw.text((12, y+85), "Paper Figure 4 exact numeric heatmap normalization / chosen noise severity are not published in inspected sources.", font=font(13), fill="black")
    canvas.save(path)


def run(report, output):
    metadata = json.loads((report / "metadata.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError("only render completed audits")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output must be new/empty")
    samples = []
    try:
        maximum = 0.
        for path in sorted(report.glob("*/metrics.json")):
            archive = np.load(path.parent / "arrays.npz", allow_pickle=False)
            masks = {c: archive[f"{c}_valid_mask"].astype(bool) for c in metadata["model_config"]["camera_keys"]}
            sample = dict(directory=path.parent, arrays=archive, masks=masks, record=json.loads(path.read_text()))
            samples.append(sample)
            for condition in metadata["conditions"]:
                for camera, mask in masks.items():
                    heat = pixel_attention(archive[f"{condition}_{camera}_attention_cls_patches"], (224, 224))
                    maximum = max(maximum, float(heat[mask].max()))
        if not samples:
            raise ValueError("empty audit")
        selected = [max([s for s in samples if s["record"]["split"] == split], key=lambda s: max(v["joint_delta_rms_deg"] for v in s["record"]["variants"].values())) for split in sorted({s["record"]["split"] for s in samples})]
        preset = preset_for_backbone(metadata["model_config"]["vision_backbone"])
        output.mkdir(parents=True, exist_ok=True)
        for severity in metadata["severities"]:
            conditions = ["clean"] + [f"{family}_s{severity}" for family in FAMILIES]
            for camera in metadata["model_config"]["camera_keys"]:
                for mode in ("relative", "shared_probability"):
                    path = output / f"sensor_s{severity}_{camera}_{mode}.png"
                    draw_grid(path, selected, camera, conditions, ["Clean"] + [f"{f.title()} / {severity}" for f in FAMILIES], mode, maximum, preset, "LIBERO-Plus sensor-noise parameters: paired attention test")
        # All three severities of the family producing the largest action change.
        for sample in selected:
            family = max(FAMILIES, key=lambda f: max(sample["record"]["variants"][f"{f}_s{s}"]["joint_delta_rms_deg"] for s in metadata["severities"]))
            conditions = ["clean"] + [f"{family}_s{s}" for s in metadata["severities"]]
            for mode in ("relative", "shared_probability"):
                draw_grid(output / f"sweep_{sample['record']['split']}_{family}_{mode}.png", [sample], "top", conditions, ["Clean"] + [f"{family.title()} / {s}" for s in metadata["severities"]], mode, maximum, preset, "Strongest action-response family: severity sweep")
        receipt = dict(checkpoint=metadata["checkpoint"], source_report=str(report), num_samples=len(samples),
                       selection="Largest joint RMS response over all tested corruptions within each domain; explicit stress cases",
                       selected_samples=[s["directory"].name for s in selected], shared_probability_max=maximum,
                       scales=["per-panel valid-pixel min/max", "global maximum over ALL samples/cameras/conditions"],
                       upstream=metadata["upstream"], adaptations=metadata["adaptations"])
        (output / "render_metadata.json").write_text(json.dumps(receipt, indent=2))
        print(f"[render] COMPLETE {output}", flush=True)
    finally:
        for sample in samples:
            sample["arrays"].close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.report_dir, args.output_dir)

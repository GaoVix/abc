"""Per-source real joint uncertainty, used directly as Gaussian noise sigma."""

import csv
import json
from pathlib import Path

import numpy as np


JOINT_NAMES = tuple(f"{side}_joint{joint}" for side in ("left", "right") for joint in range(1, 7))
JOINT_COLUMNS = [*range(6), *range(7, 13)]
STD_COLUMNS = tuple(f"{joint}_median_std_deg" for joint in JOINT_NAMES)


def load_uncertainty_csv(path):
    """Read marginal standard deviations, not variances or SNR multipliers.

    The max30deg cutoff belongs to the upstream uncertainty estimator. Do not
    clip the Gaussian draws or rescale these medians by trajectory variation.
    """
    path = Path(path).expanduser()
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"episode", "states_in_median", *STD_COLUMNS}
        if missing := required.difference(reader.fieldnames or ()):
            raise ValueError(f"Uncertainty CSV missing columns {sorted(missing)}: {path}")
        for line, row in enumerate(reader, 2):
            episode = row["episode"]
            if not episode or not episode.startswith("episode_") or episode != episode.strip():
                raise ValueError(f"Invalid uncertainty episode at {path}:{line}")
            if episode in result:
                raise ValueError(f"Duplicate uncertainty episode {episode}: {path}")
            try:
                count = int(row["states_in_median"])
                degrees = np.asarray([float(row[column]) for column in STD_COLUMNS])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid joint uncertainty for {episode}: {path}:{line}") from error
            if count <= 0 or not np.isfinite(degrees).all() or (degrees < 0).any():
                raise ValueError(f"Uncertainty needs sampled states and finite non-negative stds: {episode}")
            result[episode] = np.deg2rad(degrees)
    if not result:
        raise ValueError(f"Empty joint uncertainty CSV: {path}")
    return result


def sequence_uncertainty_stds(episodes, path):
    """Map IK segments to their original source UUID; gripper sigma stays zero."""
    table = load_uncertainty_csv(path)
    stds = np.zeros((len(episodes), 14), dtype=np.float64)
    sources = set()
    for index, (episode, *_) in enumerate(episodes):
        metadata_path = episode / "episode_metadata.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        conversion = metadata.get("sequence_ik")
        if conversion is not None:
            source = conversion.get("source_episode")
            if not source:
                raise ValueError(f"Missing uncertainty source_episode in {episode}")
        elif "source_frame_range" in metadata:
            raise ValueError(f"Segmented episode lacks uncertainty source identity: {episode}")
        else:
            source = episode.name
        if source not in table:
            raise ValueError(f"Joint uncertainty missing for {source} (segment {episode}); no SNR fallback")
        stds[index, JOINT_COLUMNS] = table[source]
        sources.add(source)
    return stds, len(sources)

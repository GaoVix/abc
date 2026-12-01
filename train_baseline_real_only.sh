#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"

# Follow the 2026-10-22 joint baseline, with real-only sampling and BS88.
# Dedicated variables avoid inheriting the preceding CaPE run's IK data/output.
STORAGE="${STORAGE:-/mnt/afs/L202500703/abc_storage}"
DATA_ROOT="${BASELINE_DATA_ROOT:-$STORAGE/dishrack_original_1261}"
PRETRAINED_CKPT="$REPO/cache/abc_dit_xl_200k_model.pt"
RESUME_FROM="${BASELINE_RESUME_FROM:-}"
if [[ -n "$RESUME_FROM" ]]; then
  TRAIN_OUTPUT_DIR="${BASELINE_OUTPUT_DIR:-$(dirname -- "$RESUME_FROM")}"
else
  TRAIN_OUTPUT_DIR="${BASELINE_OUTPUT_DIR:-/data/dit_joint_baseline_real_only_bs88_$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)}"
fi

# A foreground terminal can stop consuming output and block rank 0. Direct
# interactive launches therefore re-enter under nohup with regular-file output.
if [[ -t 1 || -t 2 ]]; then
  export BASELINE_OUTPUT_DIR="$TRAIN_OUTPUT_DIR"
  mkdir -p "$TRAIN_OUTPUT_DIR"
  TRAIN_LOG="$TRAIN_OUTPUT_DIR/train${RESUME_FROM:+_resume}_$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S).log"
  nohup bash "$REPO/train_baseline_real_only.sh" > "$TRAIN_LOG" 2>&1 < /dev/null &
  TRAIN_PID=$!
  printf '%s\n' "$TRAIN_PID" > "$TRAIN_OUTPUT_DIR/train.pid"
  printf 'PID=%s\nOUTPUT=%s\nLOG=%s\n' "$TRAIN_PID" "$TRAIN_OUTPUT_DIR" "$TRAIN_LOG"
  printf '查看日誌：tail -f "%s"\n' "$TRAIN_LOG"
  exit 0
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 WANDB_MODE=online
unset WANDB_RUN_ID WANDB_RESUME

train_args=(
  --policy dit
  --cache-root "$DATA_ROOT" --output-dir "$TRAIN_OUTPUT_DIR"
  --pretrained-ckpt-name "$PRETRAINED_CKPT"
  --mixture-preset load_the_plates_into_the_dish_rack_real_only
  --flow.state-noise-snr None
  --batch-size 88 --num-workers 16 --train-steps 100000
  --log-every 5 --log-wandb --wandb-project abc-dishrack
  --val-every 1000 --ckpt-every 10000
)
if [[ -n "$RESUME_FROM" ]]; then
  train_args+=(--resume-from "$RESUME_FROM")
else
  train_args+=(--load-pretrained)
fi

"$REPO/.venv/bin/python" - "${train_args[@]}" <<'PY'
import json
from dataclasses import asdict
from pathlib import Path
import sys

import tyro

from abc_minimal.config import TrainConfig, validate_train_config

config = tyro.cli(TrainConfig, args=sys.argv[1:])
root = Path(config.cache_root)
components = validate_train_config(config, root, Path(config.pretrained_ckpt_name))
assert config.load_pretrained != bool(config.resume_from)
assert not config.model.use_cape and config.flow.state_noise_snr is None
assert config.batch_size == 88 and config.train_steps == 100000
assert [component.weight for component in components] == [1.0, 0.0]
if (root / "timeoffset_experiment.json").exists():
    raise SystemExit("This baseline requires original data without time-offset alignment")
for split, expected in (("train_real", 1240), ("val_real", 21),
                        ("train_sim", 3096), ("val_sim", 157)):
    episodes = sorted(path.parent for path in (root / split).glob("episode_*/states_actions.bin"))
    if len(episodes) != expected:
        raise SystemExit(f"Original {split}: expected {expected} episodes, found {len(episodes)}")
    for episode in episodes:
        metadata_path = episode / "episode_metadata.json"
        if metadata_path.is_file() and json.loads(metadata_path.read_text()).get("sequence_ik"):
            raise SystemExit(f"Use original joints, not converted IK data: {episode}")
if config.resume_from:
    import torch

    checkpoint = torch.load(config.resume_from, map_location="cpu", mmap=True, weights_only=False)
    required = {"model", "optimizer", "scheduler", "norm_stats", "model_config", "train_config", "global_step"}
    if missing := required.difference(checkpoint):
        raise SystemExit(f"Resume checkpoint is missing training state: {sorted(missing)}")
    step = int(checkpoint["global_step"])
    if not 0 < step < config.train_steps:
        raise SystemExit(f"Resume step {step} must be below target {config.train_steps}")
    if checkpoint.get("batch_size") != 88 or checkpoint.get("data_world") != 4:
        raise SystemExit("Resume requires the original BS88/GPU and data_world=4")
    saved, requested = checkpoint["train_config"], asdict(config)
    runtime_fields = {"load_pretrained", "resume_from", "output_dir", "pretrained_ckpt_name"}
    changed = [key for key in saved if key not in runtime_fields and saved[key] != requested.get(key)]
    if changed:
        raise SystemExit(f"Resume training settings differ from the checkpoint: {changed}")
    if checkpoint["model_config"].get("use_cape"):
        raise SystemExit("This launcher resumes the RGB-only baseline")
    print(f"Resume verified at step {step}; restoring model, optimizer, scheduler and normalization.", flush=True)
elif any(Path(config.output_dir).glob("*.pt")):
    raise SystemExit(f"Choose a fresh output directory: {config.output_dir}")
print(f"Original baseline data verified: {root}", flush=True)
print("Train: real=100%, sim=0%; validation: val_real and val_sim.", flush=True)
print("No CaPE or joint-state noise; 4 GPUs, BS88/GPU; target global step 100000.", flush=True)
if not config.resume_from:
    print("Starting fresh from the official 200k parent.", flush=True)
print(f"Output: {config.output_dir}", flush=True)
PY

"$REPO/.venv/bin/wandb" login --host https://api.wandb.ai --verify
mkdir -p "$TRAIN_OUTPUT_DIR"
printf '%s\n' "$$" > "$TRAIN_OUTPUT_DIR/train.pid"
exec "$REPO/.venv/bin/torchrun" --standalone --nproc-per-node 4 train.py "${train_args[@]}"

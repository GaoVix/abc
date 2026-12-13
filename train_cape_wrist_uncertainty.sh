#!/usr/bin/env bash
# Run with bash. The public entry detaches into a separate terminal session.
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"

if [[ $# == 0 ]]; then
  command -v setsid >/dev/null
  command -v flock >/dev/null
  OUTPUT_BASE="${WRIST_UNCERTAINTY_OUTPUT_BASE:-/data}"
  mkdir -p "$OUTPUT_BASE"
  OUTPUT="$(mktemp -d "$OUTPUT_BASE/dit_three_stage_filtered_cape_wrists_topavg_uncertainty_scaled_bs88_$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)_XXXXXX")"
  nohup setsid bash "$REPO/train_cape_wrist_uncertainty.sh" --run "$OUTPUT" \
    > "$OUTPUT/train.log" 2>&1 < /dev/null &
  PID=$!
  printf '%s\n' "$PID" > "$OUTPUT/pid"
  printf 'PID=%s\nOUTPUT=%s\nLOG=%s/train.log\n' "$PID" "$OUTPUT" "$OUTPUT"
  printf '查看日誌：tail -f "%s/train.log"\n' "$OUTPUT"
  exit 0
fi
if [[ $# != 2 || "$1" != --run || ! -d "$2" ]]; then
  echo 'Usage: bash train_cape_wrist_uncertainty.sh' >&2
  exit 2
fi

export TRAIN_OUTPUT_DIR="$(cd -- "$2" && pwd)"
trap 'rc=$?; printf "%s\n" "$rc" > "$TRAIN_OUTPUT_DIR/exit_code"; printf "\nTraining process ended: exit_code=%s\n" "$rc"' EXIT
exec 9>"$(dirname -- "$TRAIN_OUTPUT_DIR")/.abc_wrist_uncertainty_train.lock"
if ! flock -n 9; then
  echo 'Another wrist uncertainty training job holds the lock.' >&2
  exit 75
fi

# Explicitly select MAIN, not the separately calibrated/retargeted sim ablation.
STORAGE="${STORAGE:-/mnt/afs/L202500703/abc_storage}"
export DATA_ROOT="${WRIST_UNCERTAINTY_DATA_ROOT:-$STORAGE/dishrack_xml_default_real_ik_raw_sim}"
export SOURCE_ROOT="$STORAGE/dishrack_original_1261"
export PRETRAINED_CKPT="$REPO/cache/abc_dit_xl_200k_model.pt"
export STATE_NOISE_UNCERTAINTY_PATH="$TRAIN_OUTPUT_DIR/joint_uncertainty.csv"
export STATE_NOISE_UNCERTAINTY_SCALE="${WRIST_UNCERTAINTY_SCALE:-0.20119797245498616}"
export BATCH_SIZE=88 MIXTURE_PRESET=load_the_plates_into_the_dish_rack
export SKIP_CAMERA_PREPARE=1 PROBE_BATCH_SIZE=0 PREPARE_ONLY=0 SIM_STATE_NOISE=0
export TMPDIR=/tmp WANDB_MODE=online WANDB_DIR="$TRAIN_OUTPUT_DIR"
unset REAL_CACHE_ROOT SIM_CACHE_ROOT TIMEOFFSET_CASE TIMEOFFSET_SAMPLING_METHOD WANDB_RUN_ID WANDB_RESUME
cp "$REPO/assets/joint_uncertainty/real_sequence_medians_max30deg.csv" "$STATE_NOISE_UNCERTAINTY_PATH"
cp "$REPO/assets/joint_uncertainty/real_sequence_medians_max30deg.summary.json" "$TRAIN_OUTPUT_DIR/joint_uncertainty.summary.json"
mkdir -p "$TRAIN_OUTPUT_DIR/wandb"

"$REPO/.venv/bin/python" - "$DATA_ROOT" "$STATE_NOISE_UNCERTAINTY_PATH" "$STATE_NOISE_UNCERTAINTY_SCALE" <<'PY'
import hashlib
import math
from pathlib import Path
import sys

from abc_minimal.camera_parameters import load_camera_average
from abc_minimal.joint_uncertainty import load_uncertainty_csv

root, table_path = map(Path, sys.argv[1:3])
scale = float(sys.argv[3])
if not math.isfinite(scale) or scale < 0:
    raise SystemExit('Uncertainty sigma scale must be finite and non-negative.')
if (root / 'timeoffset_experiment.json').exists() or (root / 'calibrated_sim_setup.json').exists():
    raise SystemExit('Use the original no-time-offset wrist-CaPE MAIN cache with original XML sim.')
table = load_uncertainty_csv(table_path)
expected = 'afe42a0686996ea458f0fe11e4336e362a781eb1fee011e2dcac5b78dd443c78'
if hashlib.sha256(table_path.read_bytes()).hexdigest() != expected or len(table) != 1261:
    raise SystemExit('Joint uncertainty CSV differs from the reviewed 1261-sequence input.')
load_camera_average(root / 'camera_average.json', camera_keys=('left', 'right'), reference_frame='top')
print('MAIN data: filtered real IK + original XML sim; real/sim sampling=0.8/0.2.', flush=True)
print(f'Keeping existing camera parameters and mean: {root / "camera_average.json"}', flush=True)
print(f'Real input noise: median_std_deg * pi/180 * {scale:.15g}; one global linear sigma scale; no SNR scaling.', flush=True)
print('Sim, grippers, actions, validation and CaPE geometry stay clean.', flush=True)
print('Fresh official 200k parent; 4 GPUs; BS88/GPU; 100k updates; original optimizer and schedule.', flush=True)
print(f'Uncertainty CSV: {table_path}; SHA256={expected}', flush=True)
PY

# Reuse the original model, optimizer, data mixture, augmentations and schedule.
bash "$REPO/train_cape_wrist_noise.sh"

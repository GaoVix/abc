#!/usr/bin/env bash
# Execute with bash, never source in the interactive web-terminal shell.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
IK_DIR="${IK_H100_DIR:-/data/abc_sim_ik_20261212}"
LAUNCHER="${IK_TRAIN_LAUNCHER:-$REPO_ROOT/train_cape_wrist_noise.sh}"
if [[ ! -f "$LAUNCHER" || ! -f "$IK_DIR/real_sim_cape_cache/calibrated_sim_setup.json" ]]; then
  printf 'Prepared data or launcher missing. Mount the same /data on this four-GPU node.\n' >&2
  exit 2
fi
command -v flock >/dev/null
command -v setsid >/dev/null
OUTPUT_BASE="${IK_TRAIN_OUTPUT_BASE:-/data}"
TRAIN_OUT="$(mktemp -d "$OUTPUT_BASE/dit_cape_calibrated_sim_topavg_noise40_real_sim_bs88_$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)_XXXXXX")"

cat > "$TRAIN_OUT/run.sh" <<'TRAIN'
#!/usr/bin/env bash
set -euo pipefail
export TZ=Asia/Taipei
export TRAIN_OUTPUT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
trap 'rc=$?; printf "%s\n" "$rc" > "$TRAIN_OUTPUT_DIR/exit_code"; printf "\nTraining process ended: exit_code=%s\n" "$rc"' EXIT
IK_DIR="$1"
TRAIN_LAUNCHER="$2"
exec 9>"$IK_DIR/formal_training.lock"
if ! flock -n 9; then
  printf 'Another formal training job holds the lock; this submission stops.\n' >&2
  exit 75
fi
printf '%s\n' "$TRAIN_OUTPUT_DIR" > "$IK_DIR/latest_training_output.txt"
printf 'Training job started (checking paths before torchrun): %s\n' "$(date -Is)"
export ABC_REPO="$3"
export DATA_ROOT="$IK_DIR/real_sim_cape_cache"
export REAL_CACHE_ROOT=/mnt/afs/L202500703/abc_storage/dishrack_xml_default_real_ik_raw_sim
export PACKAGE_ROOT="$IK_DIR/unpacked/abc_sim_ik_20261212"
export SIM_CACHE_ROOT="$PACKAGE_ROOT/dataset"
export SKIP_CAMERA_PREPARE=1 PROBE_BATCH_SIZE=0 SIM_STATE_NOISE=1
export BATCH_SIZE=88 MIXTURE_PRESET=load_the_plates_into_the_dish_rack
unset TIMEOFFSET_CASE
export TMPDIR=/tmp
export WANDB_DIR="$TRAIN_OUTPUT_DIR/wandb"
export PRETRAINED_CKPT="$ABC_REPO/cache/abc_dit_xl_200k_model.pt"
export PREPARE_ONLY=0
bash "$TRAIN_LAUNCHER"
TRAIN

nohup setsid bash "$TRAIN_OUT/run.sh" "$IK_DIR" "$LAUNCHER" "$REPO_ROOT" > "$TRAIN_OUT/train.log" 2>&1 < /dev/null &
TASK_PID=$!
printf '%s\n' "$TASK_PID" > "$TRAIN_OUT/pid"
printf '%s\n' "$TRAIN_OUT" > "$IK_DIR/latest_training_submission.txt"
printf 'Background job submitted (path checks, then formal training): PID=%s\nLog: %s/train.log\nExit code file: %s/exit_code\n' \
  "$TASK_PID" "$TRAIN_OUT" "$TRAIN_OUT"

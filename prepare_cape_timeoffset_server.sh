#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
STORAGE="${STORAGE:-/mnt/afs/L202500703/abc_storage}"
IK_WORK_DIR="${IK_WORK_DIR:-$STORAGE/cape_timeoffset_ik_results}"
DATA_PAIR_ROOT="${DATA_PAIR_ROOT:-$STORAGE/dishrack_cape_timeoffset_pair}"
SOURCE_ROOT="${SOURCE_ROOT:-$STORAGE/dishrack_original_1261}"
CALIBRATION_PATH="${CALIBRATION_PATH:-$STORAGE/cape_calibration/calibrations.json.gz}"
MODEL_DIR="${MODEL_DIR:-$STORAGE/cape_calibration/models}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
for stage in ${PREPARE_STAGES:-export cameras}; do
  "$REPO/.venv/bin/python" -m scripts.prepare_timeoffset_experiments \
    --stage "$stage" --work-dir "$IK_WORK_DIR" --source-root "$SOURCE_ROOT" \
    --sampling "${TIMEOFFSET_SAMPLING_METHOD:-cubic}" \
    --output "$DATA_PAIR_ROOT" --calibration-path "$CALIBRATION_PATH" --model-dir "$MODEL_DIR" \
    --workers "${PREPARE_WORKERS:-8}"
done
printf 'Prepared datasets: %s/both and %s/state_only\nNo training was launched.\n' \
  "$DATA_PAIR_ROOT" "$DATA_PAIR_ROOT"

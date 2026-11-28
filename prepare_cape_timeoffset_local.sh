#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
WORK_DIR="${WORK_DIR:-$REPO/outputs/cape_timeoffset_ik_$(date +%Y%m%d_%H%M%S)}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
printf 'IK work directory: %s\nNo training is launched by this script.\n' "$WORK_DIR"
for stage in ${PREPARE_STAGES:-align solve pack}; do
  "$REPO/.venv/bin/python" -m scripts.prepare_timeoffset_experiments \
    --stage "$stage" --work-dir "$WORK_DIR" \
    --workers "${PREPARE_WORKERS:-6}" --equality-workers "${EQUALITY_WORKERS:-12}" "$@"
done

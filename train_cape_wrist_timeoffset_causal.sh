#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CASE="${1:-${TIMEOFFSET_CASE:-}}"
case "$CASE" in
  state_only|both) ;;
  *) echo 'Usage: bash train_cape_wrist_timeoffset_causal.sh state_only|both' >&2; exit 1 ;;
esac
STORAGE="${STORAGE:-/mnt/afs/L202500703/abc_storage}"
export TIMEOFFSET_SAMPLING_METHOD=official_causal
export IK_WORK_DIR="${IK_WORK_DIR:-$STORAGE/cape_timeoffset_causal_ik_results}"
export DATA_PAIR_ROOT="${DATA_PAIR_ROOT:-$STORAGE/dishrack_cape_timeoffset_causal_pair}"
export TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-$STORAGE/output/dit_cape_wrists_topavg_noise40_timeoffset_causal_${CASE}_bs88_$(date +%Y%m%d_%H%M%S)}"
exec bash "$REPO/train_cape_wrist_timeoffset.sh" "$CASE"

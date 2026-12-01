#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STORAGE="${STORAGE:-/mnt/afs/L202500703/abc_storage}"
export TIMEOFFSET_SAMPLING_METHOD=official_causal
export IK_WORK_DIR="${IK_WORK_DIR:-$STORAGE/cape_timeoffset_causal_ik_results}"
export DATA_PAIR_ROOT="${DATA_PAIR_ROOT:-$STORAGE/dishrack_cape_timeoffset_causal_pair}"
exec bash "$REPO/prepare_cape_timeoffset_server.sh"

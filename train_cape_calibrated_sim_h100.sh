#!/usr/bin/env bash
# Only select prepared data; use the original training launcher and cache defaults.
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export DATA_ROOT="${DATA_ROOT:-/data/abc_sim_ik_20261212/real_sim_cape_cache}"
export REAL_CACHE_ROOT="${REAL_CACHE_ROOT:-${REAL_CACHE:-/mnt/afs/L202500703/abc_storage/dishrack_xml_default_real_ik_raw_sim}}"
export SIM_CACHE_ROOT="${SIM_CACHE_ROOT:-${SIM_CACHE:-/data/abc_sim_ik_20261212/unpacked/abc_sim_ik_20261212/dataset}}"
export SKIP_CAMERA_PREPARE=1 PROBE_BATCH_SIZE=0 SIM_STATE_NOISE=1
export BATCH_SIZE=88 MIXTURE_PRESET=load_the_plates_into_the_dish_rack
unset TIMEOFFSET_CASE
export TMPDIR=/tmp
exec bash "$REPO/train_cape_wrist_noise.sh"

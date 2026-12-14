#!/usr/bin/env bash
# One single-GPU H100 node; original eval1 seed group, full rollout.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export GPU_ID=0
export NUM_WORLDS=100
export NUM_CHUNKS=236
export ROBOTDLSS_FOREGROUND=0
export ABC_PYTHON="${ABC_PYTHON:-.venv/bin/python}"
export CHECKPOINT="${CHECKPOINT:-/data/dit_three_stage_filtered_cape_wrists_topavg_noise40_real_only_bs88_20261129_175736/100000.pt}"
export ROBOTDLSS_OUTPUT_BASE="${ROBOTDLSS_OUTPUT_BASE:-/data/abc_robotdlss_eval_real_only}"
export ROBOTDLSS_SHARED_MODELS_DIR="${ROBOTDLSS_SHARED_MODELS_DIR:-/data/abc_robotdlss_models}"

[[ -x "$ABC_PYTHON" ]] || { echo "ABC Python not found: $ABC_PYTHON" >&2; exit 1; }
"$ABC_PYTHON" scripts/check_robotdlss_eval_env.py --checkpoint "$CHECKPOINT" --gpu-id 0
bash eval_robotdlss.sh 1 "$@"

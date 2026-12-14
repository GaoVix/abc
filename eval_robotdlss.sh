#!/usr/bin/env bash
# Same seed groups and rollout recipe as eval0/1/2/3.sh, with causal RobotDLSS RGB.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

group="${1:?Usage: bash eval_robotdlss.sh 0|1|2|3 [additional eval_policy.py options]}"
shift
case "$group" in
    0) seeds=(186109139 2107183402 636244850 1004037165 1548170658) ;;
    1) seeds=(809028483 1137129688 257568292 530360079 2137946100) ;;
    2) seeds=(1719700662 320068298 1523341385 1106746985 1412186067) ;;
    3) seeds=(22373076 1815032804 796088752 1800435190 857321548) ;;
    *) echo "Expected seed group 0, 1, 2 or 3" >&2; exit 2 ;;
esac

CHECKPOINT="${CHECKPOINT:-/data/dit_three_stage_filtered_cape_wrists_topavg_noise40_real_only_bs88_20261129_175736/100000.pt}"
PYTHON="${ABC_PYTHON:-.venv/bin/python}"
EVAL_SCRIPT="${ABC_EVAL_SCRIPT:-eval_policy.py}"
GPU_ID="${GPU_ID:-0}"
[[ -s "$CHECKPOINT" ]] || { echo "Checkpoint not found: $CHECKPOINT" >&2; exit 1; }
[[ -x "$PYTHON" ]] || { echo "Python not found: $PYTHON" >&2; exit 1; }
[[ -f "$EVAL_SCRIPT" ]] || { echo "Eval entrypoint not found: $EVAL_SCRIPT" >&2; exit 1; }
if [[ -n "${ROBOTDLSS_RESUME_POLICY_SEED:-}" ]]; then
    [[ " ${seeds[*]} " == *" $ROBOTDLSS_RESUME_POLICY_SEED "* ]] || { echo "Resume seed is not in this group" >&2; exit 1; }
    [[ "${ROBOTDLSS_RESUME_FIRST_WORLD:-}" =~ ^[0-9]+$ ]] || { echo "Resume world must be an integer" >&2; exit 1; }
    (( ROBOTDLSS_RESUME_FIRST_WORLD < ${NUM_WORLDS:-100} )) || { echo "Resume world exceeds eval horizon" >&2; exit 1; }
fi

run_group() {
    printf 'POLICY_CHECKPOINT=%s\n' "$CHECKPOINT"
    printf 'EVAL_ENTRYPOINT=%s\n' "$EVAL_SCRIPT"
    if [[ -n "${ROBOTDLSS_RESUME_POLICY_SEED:-}" ]]; then
        printf 'RESUME_POLICY_SEED=%s\nRESUME_FIRST_WORLD=%s\n' "$ROBOTDLSS_RESUME_POLICY_SEED" "$ROBOTDLSS_RESUME_FIRST_WORLD"
    fi
    mkdir -p "${ROBOTDLSS_OUTPUT_BASE:-outputs}"
    local shared_model_args=()
    if [[ -n "${ROBOTDLSS_SHARED_MODELS_DIR:-}" ]]; then
        printf 'SHARED_MODELS=%s\n' "$ROBOTDLSS_SHARED_MODELS_DIR"
        "$PYTHON" -u scripts/prepare_robotdlss_models.py --root "$ROBOTDLSS_SHARED_MODELS_DIR"
        shared_model_args=(--robotdlss.model "$ROBOTDLSS_SHARED_MODELS_DIR/model"
                           --robotdlss.flux "$ROBOTDLSS_SHARED_MODELS_DIR/flux")
    fi
    local resume_waiting=0
    [[ -n "${ROBOTDLSS_RESUME_POLICY_SEED:-}" ]] && resume_waiting=1
    for seed in "${seeds[@]}"; do
        local resume_args=()
        if ((resume_waiting)) && [[ "$seed" != "$ROBOTDLSS_RESUME_POLICY_SEED" ]]; then continue; fi
        if [[ "$seed" == "${ROBOTDLSS_RESUME_POLICY_SEED:-}" ]]; then
            resume_waiting=0
            # Earlier seeds are already complete; resume only this seed's worlds.
            local remaining_worlds=()
            for ((world=ROBOTDLSS_RESUME_FIRST_WORLD; world<${NUM_WORLDS:-100}; world++)); do remaining_worlds+=("$world"); done
            resume_args=(--world-indices "${remaining_worlds[@]}")
        fi
        output=$(mktemp -d "${ROBOTDLSS_OUTPUT_BASE:-outputs}/eval_robotdlss_group${group}_pseed${seed}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
        printf 'POLICY_SEED=%s\nOUTPUT=%s\n' "$seed" "$output"
        code=0
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 \
        PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 MUJOCO_GL=egl \
        "$PYTHON" "$EVAL_SCRIPT" \
            --checkpoint "$CHECKPOINT" --policy dit \
            --model.use-cape --model.cape-camera-keys left right \
            --model.cape-reference-frame top_average \
            --task dishrack --gpu-id "$GPU_ID" \
            --num-worlds "${NUM_WORLDS:-100}" --parallel-worlds 0 \
            --camera-backend mjwarp --camera-height 168 --camera-width 224 \
            --no-fast-inference --deterministic-inference \
            --seed 20260511 --policy-seed "$seed" \
            --num-chunks "${NUM_CHUNKS:-236}" --diffusion-steps 10 --execute-chunk-dim 15 \
            --rtc --rtc-prefix-length 4 --rtc-inference-lead-steps 4 \
            --no-compensate-arm-bases \
            --randomization '{"plate_count":3,"plate_variant":"plate_0","dish_rack_variant":"dish_rack_0","randomize_variants":false,"randomize_scales":false,"randomize_arm_bases":false,"arm_base_source":"xml","arm_collision_mode":"eef_only"}' \
            --robotdlss.enabled --robotdlss.short-side 512 \
            --log-every-chunk --output-dir "$output" "$@" "${resume_args[@]}" "${shared_model_args[@]}" \
            > "$output/eval.log" 2>&1 < /dev/null || code=$?
        printf '%s\n' "$code" > "$output/exit_code"
        if ((code)); then
            tail -n 50 "$output/eval.log"
            return "$code"
        fi
    done
}

if [[ "${ROBOTDLSS_FOREGROUND:-0}" == 1 ]]; then
    # Serial seeds: each model owns substantial VRAM. No five-way model duplication.
    if [[ -n "${ROBOTDLSS_GROUP_LOG:-}" ]]; then
        trap 'code=$?; printf "%s\n" "$code" > "$ROBOTDLSS_GROUP_LOG.exit_code"' EXIT
    fi
    run_group "$@"
else
    command -v setsid > /dev/null
    mkdir -p "${ROBOTDLSS_OUTPUT_BASE:-outputs}"
    group_log=$(mktemp "${ROBOTDLSS_OUTPUT_BASE:-outputs}/robotdlss_group${group}_XXXXXX.log")
    nohup setsid env ROBOTDLSS_FOREGROUND=1 ROBOTDLSS_GROUP_LOG="$group_log" bash "$0" "$group" "$@" \
        > "$group_log" 2>&1 < /dev/null &
    pid=$!
    printf '%s\n' "$pid" > "$group_log.pid"
    printf 'PID=%s\nGROUP_LOG=%s\n' "$pid" "$group_log"
fi

#!/usr/bin/env bash
set -euo pipefail

cd /mnt/afs/L202500703/abc
unset MUJOCO_GL

TIMEOFFSET_CASE="${1:-all}"
case "$TIMEOFFSET_CASE" in
    all|state_only|both) ;;
    *) echo 'Usage: bash evala2.sh [all|state_only|both]' >&2; exit 1 ;;
esac
if [[ "$TIMEOFFSET_CASE" == all ]]; then
    SCRIPT_PATH="$PWD/$(basename -- "${BASH_SOURCE[0]}")"
    for CASE in state_only both; do
        MODEL="/data/cape_timeoffset_train_queue_20261128_151325_8EZKPs/$CASE/100000.pt"
        [[ -s "$MODEL" ]] || { echo "Checkpoint not found: $MODEL" >&2; exit 1; }
    done
    if [[ "${ABC_TIMEOFFSET_QUEUE_WORKER:-0}" != 1 ]]; then
        QUEUE_ROOT="/mnt/afs/L202500703/abc_storage/output"
        mkdir -p "$QUEUE_ROOT"
        QUEUE_DIR="$(mktemp -d "$QUEUE_ROOT/eval_timeoffset_random_$(basename -- "$SCRIPT_PATH" .sh)_$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)_XXXXXX")"
        ABC_TIMEOFFSET_QUEUE_WORKER=1 nohup bash "$SCRIPT_PATH" all \
            > "$QUEUE_DIR/queue.log" 2>&1 < /dev/null &
        QUEUE_PID=$!
        printf '%s\n' "$QUEUE_PID" > "$QUEUE_DIR/queue.pid"
        printf 'PID=%s\nQUEUE=%s\n查看日誌：tail -f "%s/queue.log"\n' \
            "$QUEUE_PID" "$QUEUE_DIR" "$QUEUE_DIR"
        exit 0
    fi
    for CASE in state_only both; do
        bash "$SCRIPT_PATH" "$CASE"
    done
    echo "Queue completed: state_only -> both"
    exit 0
fi

CHECKPOINT="/data/cape_timeoffset_train_queue_20261128_151325_8EZKPs/$TIMEOFFSET_CASE/100000.pt"
[[ -s "$CHECKPOINT" ]] || { echo "Checkpoint not found: $CHECKPOINT" >&2; exit 1; }
printf 'CASE=%s\nCHECKPOINT=%s\n' "$TIMEOFFSET_CASE" "$CHECKPOINT"

GPU_ID=0
seeds=(
    1719700662	320068298	1523341385	1106746985	1412186067
)

EVAL_PIDS=()
for seed in "${seeds[@]}"; do
    POLICY_SEED="$seed"
    EVAL_OUTPUT_DIR="/mnt/afs/L202500703/abc_storage/output/eval_cape_wrists_topavg_timeoffset_${TIMEOFFSET_CASE}_xml_random6d_slsqp_pink_init_strict_100k_highres_pseed${POLICY_SEED}_$(date +%Y%m%d_%H%M%S)"

    mkdir -p "$EVAL_OUTPUT_DIR"

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 \
    nohup .venv/bin/python eval_policy.py \
    --checkpoint "$CHECKPOINT" \
    --policy dit \
    --model.use-cape \
    --model.cape-camera-keys left right \
    --model.cape-reference-frame top_average \
    --task dishrack \
    --gpu-id "$GPU_ID" \
    --num-worlds 100 \
    --parallel-worlds 0 \
    --camera-backend mjwarp \
    --camera-height 168 \
    --camera-width 224 \
    --no-fast-inference \
    --deterministic-inference \
    --seed 20260511 \
    --policy-seed "$POLICY_SEED" \
    --num-chunks 236 \
    --diffusion-steps 10 \
    --execute-chunk-dim 15 \
    --rtc \
    --rtc-prefix-length 4 \
    --rtc-inference-lead-steps 4 \
    --compensate-arm-bases \
    --base-compensation-ik slsqp \
    --base-compensation-reference xml \
    --randomization '{"plate_count":3,"plate_variant":"plate_0","dish_rack_variant":"dish_rack_0","randomize_variants":false,"randomize_scales":false,"randomize_arm_bases":true,"arm_base_source":"training_6d","arm_collision_mode":"eef_only"}' \
    --log-every-chunk \
    --output-dir "$EVAL_OUTPUT_DIR" \
    > "$EVAL_OUTPUT_DIR/eval.log" 2>&1 < /dev/null &

    EVAL_PID=$!
    EVAL_PIDS+=("$EVAL_PID")
    echo "$EVAL_PID" > "$EVAL_OUTPUT_DIR/eval.pid"
    printf 'PID=%s\nPOLICY_SEED=%s\nLOG=%s\nOUTPUT=%s\n' \
    "$EVAL_PID" "$POLICY_SEED" "$EVAL_OUTPUT_DIR/eval.log" "$EVAL_OUTPUT_DIR"

done

# The detached all-mode worker waits for every seed before advancing models.
if [[ "${ABC_TIMEOFFSET_QUEUE_WORKER:-0}" == 1 ]]; then
    FAILED=0
    for EVAL_PID in "${EVAL_PIDS[@]}"; do
        if wait "$EVAL_PID"; then
            :
        else
            STATUS=$?
            printf 'Eval failed: case=%s pid=%s exit=%s\n' \
                "$TIMEOFFSET_CASE" "$EVAL_PID" "$STATUS" >&2
            FAILED=1
        fi
    done
    if (( FAILED )); then
        echo "Stopping queue: $TIMEOFFSET_CASE did not finish successfully." >&2
        exit 1
    fi
    printf 'Completed all 5 seeds: %s\n' "$TIMEOFFSET_CASE"
fi

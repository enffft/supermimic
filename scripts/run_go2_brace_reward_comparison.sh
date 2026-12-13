#!/usr/bin/env bash
# Run sequential matched-budget comparisons from the same actor and critic.
set -euo pipefail

backend=${1:?Specify mjwarp or mujoco}
worlds=${2:?Specify number of worlds}
updates=${3:?Specify update cap}
log_root=${4:?Specify a new log root}
checkpoint=logs/go2_mani_historical_loco_approach60_120min/checkpoint_000658.pt
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1
if [[ "$backend" == mujoco ]]; then
    export CUDA_VISIBLE_DEVICES=''
fi

run_arm() {
    local arm=$1
    shift
    python -m supermimic.push_elevator.ppo_dual_head_cli train \
        --mani-rsi brace --init-model "$checkpoint" --backend "$backend" \
        --envs "$worlds" --updates "$updates" --minutes 120 \
        --approach-progress-weight 60 --log-dir "$log_root/$arm" "$@" \
        > "$log_root/$arm.log" 2>&1
}

mkdir "$log_root"
run_arm A --near-tracking-scale 1.0 --progress-mode worst-foot --progress-weight 5
run_arm E --near-tracking-scale 0.25 --progress-mode independent-mean --progress-weight 10

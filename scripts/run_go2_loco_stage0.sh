#!/usr/bin/env bash
# Run from the repository root in the go2_unilab environment.
set -euo pipefail

stage0_source=logs/go2_ppo_dual_head_240min_fresh/checkpoint_000900.pt
stage0_run=logs/go2_ppo_loco_only_900_120min
stage0_report=docs/GO2_LOCO_ONLY_PRETRAINING_REVIEW.md
stage0_cli=supermimic.push_elevator.ppo_dual_head_cli
export PYTHONPATH="src:${PYTHONPATH:-.}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

python -m "$stage0_cli" train --loco-only --init-model "$stage0_source" \
    --envs 4096 --minutes 120 --log-dir "$stage0_run" \
    2>&1 | tee "${stage0_run}.console.log"

python scripts/evaluate_go2_loco_stage0.py "$stage0_run" --source "$stage0_source" \
    --report "$stage0_report" \
    2>&1 | tee "${stage0_run}.review.log"

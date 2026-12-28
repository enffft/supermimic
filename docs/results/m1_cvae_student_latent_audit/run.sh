#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=logs/m1_multiball
out=$1
shift
python -u scripts/audit_m1_cvae_student_latent.py \
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
  --clean "$logs/phase_replay_teacher_20261221_193804/rolled_bank" \
  --teacher "$logs/cvae_teacher_rl_20261226_143320/final/teacher.pt" \
  --student "$logs/cvae_student_expert_20261227_202544/train/best.pt" \
  --expert "$logs/cvae_student_expert_20261227_202544/expert" \
  --device cuda --seed 731 --steps 11100 --output "$out" "$@"

#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=logs/m1_multiball
out=$1
python -u scripts/m1_student_dagger.py expert \
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
  --teacher "$logs/cvae_teacher_rl_20261226_143320/final/teacher.pt" \
  --clean "$logs/phase_replay_teacher_20261221_193804/rolled_bank" \
  --device cuda --seed 731 --envs 128 --steps 11100 \
  --alignment-stride 8 --alignment-validation-per-count 5 --output "$out/expert"

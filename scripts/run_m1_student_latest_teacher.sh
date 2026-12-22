#!/usr/bin/env bash
set -euo pipefail
cd /home/yifeiy/ws_supermimic_sugarv2
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
run=${1:?Experiment directory containing the validated preflight and new pool}
logs=logs/m1_multiball
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
clean="$logs/phase_replay_teacher_20261221_193804/rolled_bank"
teacher="$logs/phase_replay_teacher_20261221_193804/teacher_2/best/teacher.pt"
source="$logs/student_dagger_formal_20261221_144416/train/best.pt"
test -f "$run/preflight/results.json"
test -f "$run/pool/manifest.json"
"$py" scripts/m1_student_dagger.py train --controller "$controller" --clean "$clean" --teacher "$teacher" \
  --warm-start "$source" --pool "$run/pool" --output "$run/train" \
  --max-minutes 120 --migration-check-minutes 6 --eval-every-minutes 15 --dev-per-count 4 \
  --envs 1024 --collect-steps 8 --updates 4 --batch 2048 --lr 3e-4 \
  --replay-capacity 131072 --grasp-fraction .10 --lift-release-fraction .05 \
  --teacher-probability 0 --device cuda > "$run/train.log" 2>&1
"$py" scripts/m1_student_dagger.py evaluate --controller "$controller" --clean "$clean" \
  --checkpoint "$run/train/best.pt" --output "$run/eval_best_test" --split test \
  --device cuda --batch 100 > "$run/eval_best_test.log" 2>&1
"$py" scripts/summarize_m1_student_dagger.py --run "$run/train" --output "$run/results"
"$py" scripts/summarize_m1_student_latest_teacher.py --run "$run"

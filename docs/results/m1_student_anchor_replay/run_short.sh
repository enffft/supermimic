#!/usr/bin/env bash
set -euo pipefail
cd /home/yifeiy/ws_supermimic_sugarv2
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
logs=logs/m1_multiball
source="$logs/student_dagger_formal_20261221_144416"
out="$(cd "$(dirname "$0")" && pwd)"
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
teacher="$logs/tracking_only_reward.yhbSXyol/C/final/teacher.pt"
clean="$logs/student_bc.VE5O70DU/demos"
pool="$source/pool"
resume="$source/train/checkpoint_00005220/state.pt"
test "$(sha256sum "$teacher" | cut -d' ' -f1)" = bb883aec855d073188b04d56907ccac6561a671304811249e9fc95b7d9439bfa
for group in A B; do
  extra=(--anchor-fraction 0.0)
  if [[ "$group" == B ]]; then extra=(--anchor-fraction 0.20 --anchor-init-from-resume); fi
  "$python" -u scripts/m1_student_dagger.py train \
    --controller "$controller" --clean "$clean" --teacher "$teacher" --pool "$pool" \
    --resume "$resume" --output "$out/group_$group" --device cuda --seed 731 \
    --envs 1024 --collect-steps 8 --updates 4 --batch 2048 --replay-capacity 131072 \
    --lr 3e-4 --teacher-probability 0 --grasp-fraction .10 --lift-release-fraction .05 \
    --max-minutes 90 --additional-blocks 131 --dev-per-count 4 --eval-every-minutes 60 \
    "${extra[@]}" > "$out/group_$group.log" 2>&1
done

#!/usr/bin/env bash
set -euo pipefail
cd /home/yifeiy/ws_supermimic_sugarv2
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
exp=${1:?Pass experiment directory}
common=(--controller logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt --clean logs/m1_multiball/student_bc.VE5O70DU/demos)
for group in A B C; do
 version=tracking_only_v1
 if [[ "$group" == A ]]; then version=baseline; fi
 "$py" scripts/audit_m1_tracking_value.py "${common[@]}" --checkpoint "$exp/$group/final" --output "$exp/value_$group" --cpus 4 6 > "$exp/value_$group.log" 2>&1
 "$py" scripts/audit_m1_posture_gradients.py "${common[@]}" --checkpoint "$exp/$group/final" --output "$exp/final_gradient_$group" --reward-version "$version" --replay-only --cpus 4 6 > "$exp/final_gradient_$group.log" 2>&1
done

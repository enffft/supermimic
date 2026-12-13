#!/usr/bin/env bash
# Run the fitted standing-residual actor through one continuous WM/RL process.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
m1_python=${M1_TEACHER_PYTHON:-python}
m1_root=${1:-logs/m1_multiball/teacher_dual_head_supervised_wm30_rl90}
m1_source=logs/m1_multiball/teacher_full_residual_dynamic_bank_240min/teacher.pt
m1_cfg=configs/m1_supermimic_dual_head_wm30_rl90.yaml

shopt -s nullglob
examples=("$m1_root"/supervision/[0-9][0-9].npz)
if [[ ${#examples[@]} != 20 ]]; then
    printf 'Expected 20 supervision shards of 50 references in %s/supervision\n' "$m1_root" >&2
    exit 1
fi

if [[ ! -f "$m1_root/standing_torque.json" ]]; then
    "$m1_python" -B scripts/calibrate_m1_standing_torque.py \
        --checkpoint "$m1_source" --cache logs/m1_dual_head_prior_cache --learning-config "$m1_cfg" \
        --output "$m1_root/standing_torque.json" > "$m1_root/standing_torque.log"
fi
if [[ ! -f "$m1_root/supervised.pt" ]]; then
    "$m1_python" -B -m supermimic.sugarv2.dynamic_supervision \
        --examples "${examples[@]}" --torque-calibration "$m1_root/standing_torque.json" \
        --device cuda:0 --batch-size 4096 --epochs 20 --patience 4 \
        --output "$m1_root/supervised.pt" > "$m1_root/pretrain.log"
fi

mkdir -p "$m1_root/eval"
fixed=()
for n in 1 2 3 4; do
    fixed+=(--bank "logs/m1_multiball/eval_$n")
done
common=(-B -m supermimic.sugarv2.dynamic_train evaluate --checkpoint "$m1_source" --learning-config "$m1_cfg")
# The fixed C1 trajectory supplies labels for the unassisted WM training distribution.
if [[ ! -f "$m1_root/eval/c1.fixed.npz" ]]; then
    "$m1_python" "${common[@]}" --dual-baseline table_a "${fixed[@]}" --cpu-ids 14 15 16 17 \
        --output "$m1_root/eval/c1.fixed.json" --trajectory "$m1_root/eval/c1.fixed.npz" \
        > "$m1_root/eval/c1.fixed.log"
fi
if [[ ! -f "$m1_root/eval/supervised.fixed.assisted.json" ]]; then
    "$m1_python" "${common[@]}" --supervised-checkpoint "$m1_root/supervised.pt" "${fixed[@]}" \
        --assist-hold --cpu-ids 14 15 16 17 --output "$m1_root/eval/supervised.fixed.assisted.json" \
        > "$m1_root/eval/supervised.fixed.assisted.log"
fi

exec "$m1_python" -B -m supermimic.sugarv2.dynamic_train train \
    --bank-from-checkpoint "$m1_source" --init-supervised "$m1_root/supervised.pt" \
    --learning-config "$m1_cfg" --wm-validation-trajectory "$m1_root/eval/c1.fixed.npz" \
    --output "$m1_root/train" --wm-only-minutes 30 --minutes 90 --device cuda:0 \
    --envs 2048 --steps 24 --online-workers 0 --bank-capacity 1000 \
    --checkpoint-every 25 --seed 42

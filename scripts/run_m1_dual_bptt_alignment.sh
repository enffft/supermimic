#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

m1_python=${M1_TEACHER_PYTHON:-"$HOME/miniconda3/envs/go2_unilab/bin/python"}
m1_old=logs/m1_multiball/teacher_dual_head_supervised_wm30_rl90
m1_root=${M1_ALIGNMENT_OUTPUT:-logs/m1_multiball/teacher_dual_head_bptt_aligned}
m1_start="$m1_old/train/wm_030min.pt"
runner=(-B -m supermimic.sugarv2.dynamic_train)
common=(--bank-from-checkpoint "$m1_start" --init-learner-from "$m1_start"
        --envs 2048 --steps 24 --bank-capacity 1000 --seed 42)

case "${1:-}" in
    critic)
        exec "$m1_python" "${runner[@]}" train "${common[@]}" --iterations 28 --checkpoint-every 7 \
            --learning-config configs/m1_supermimic_dual_head_critic_only.yaml --output "$m1_root/a_critic"
        ;;
    aligned)
        exec "$m1_python" "${runner[@]}" train "${common[@]}" --wm-only-minutes 30 --minutes "${2:-30}" \
            --checkpoint-every 10 --wm-validation-trajectory "$m1_old/eval/c1.fixed.npz" \
            --learning-config configs/m1_supermimic_dual_head_bptt_aligned.yaml --output "$m1_root/bc_aligned"
        ;;
    evaluate)
        m1_ckpt=${2:?Specify the checkpoint path}
        m1_label=${3:?Specify the output label}
        m1_split=${4:-fixed}
        m1_assist=${5:-assisted}
        read -r -a m1_cpus <<< "${M1_EVAL_CPUS:-18 19}"
        m1_random=logs/m1_multiball/teacher_full_residual_dynamic_bank_240min/eval_final.4Mudn8Jl
        banks=()
        for count in 1 2 3 4; do
            case "$m1_split" in
                fixed) banks+=(--bank "logs/m1_multiball/eval_$count");;
                random) banks+=(--bank "$m1_random/random_$count");;
                *) exit 2;;
            esac
        done
        case "$m1_assist" in
            assisted) assist=(--assist-hold);;
            unassisted) assist=(--no-assist-hold);;
            *) exit 2;;
        esac
        mkdir -p "$m1_root/eval"
        exec "$m1_python" "${runner[@]}" evaluate --checkpoint "$m1_ckpt" "${banks[@]}" "${assist[@]}" \
            --cpu-ids "${m1_cpus[@]}" --steps 11100 --output "$m1_root/eval/$m1_label.$m1_split.$m1_assist.json"
        ;;
    *)
        printf 'Usage  %s {critic|aligned [rl_minutes]|evaluate checkpoint label [fixed|random] [assisted|unassisted]}\n' "$0" >&2
        exit 2
        ;;
esac

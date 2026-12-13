#!/usr/bin/env bash
# Evaluate fixed and random layouts with the same physical rollout budget per set.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

m1_python=${M1_TEACHER_PYTHON:-python}
m1_root=${1:-logs/m1_multiball/teacher_dual_head_supervised_wm30_rl90}
m1_train=${M1_TRAIN_OUTPUT:-"$m1_root/train"}
m1_source=logs/m1_multiball/teacher_full_residual_dynamic_bank_240min/teacher.pt
m1_random="${m1_source%/*}/eval_final.4Mudn8Jl"
m1_middle=logs/m1_multiball/teacher_aligned_stability_slip_wait_60min/teacher_000513.pt
m1_cfg=configs/m1_supermimic_dual_head_wm30_rl90.yaml
read -r -a m1_eval_cpus <<< "${M1_EVAL_CPUS:-18 19}"
mkdir -p "$m1_root/paired"
shift "$(( $# > 0 ? 1 : 0 ))"
policies=("$@")
if [[ ${#policies[@]} == 0 ]]; then
    policies=(historical c1 supervised rl_030 rl_060 rl_090)
fi
for policy in "${policies[@]}"; do
    case "$policy" in
        historical) weights=(--checkpoint "$m1_middle");;
        c1) weights=(--checkpoint "$m1_source" --learning-config "$m1_cfg" --dual-baseline table_a);;
        supervised) weights=(--checkpoint "$m1_source" --learning-config "$m1_cfg"
                              --supervised-checkpoint "$m1_root/supervised.pt");;
        rl_[0-9][0-9][0-9]) weights=(--checkpoint "$m1_train/${policy}min.pt");;
        *) printf 'Unknown policy %s\n' "$policy" >&2; exit 2;;
    esac
    sets=(fixed)
    modes=(unassisted)
    if [[ "$policy" != rl_015 && "$policy" != rl_045 && "$policy" != rl_075 ]]; then
        sets+=(random)
        modes+=(assisted)
    fi
    for set in "${sets[@]}"; do
        banks=()
        for n in 1 2 3 4; do
            if [[ "$set" == fixed ]]; then
                banks+=(--bank "logs/m1_multiball/eval_$n")
            else
                banks+=(--bank "$m1_random/random_$n")
            fi
        done
        for mode in "${modes[@]}"; do
            assist=()
            [[ "$mode" != assisted ]] || assist=(--assist-hold)
            output="$m1_root/paired/$policy.$set.$mode"
            [[ ! -s "$output.json" ]] || continue
            "$m1_python" -B -m supermimic.sugarv2.dynamic_train evaluate "${weights[@]}" "${banks[@]}" \
                "${assist[@]}" --cpu-ids "${m1_eval_cpus[@]}" --steps 11100 --output "$output.json" > "$output.log"
        done
    done
done

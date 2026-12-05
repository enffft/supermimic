#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s NEW_OUTPUT_DIR\n' "$0" >&2
    exit 2
fi
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

run_dir=$1
amp_workspace=${AMP_WORKSPACE:-"$HOME/AMP-LOCO-M1"}
python_bin=${TRAIN_PYTHON:-"$HOME/miniconda3/envs/go2_unilab/bin/python"}
teacher=${INITIAL_TEACHER:-logs/m1_unilab_teacher_assisted_forty_minutes/training/teacher_best.pt}
scene=${M1_SCENE_XML:-logs/m1_unilab_physics_benchmark/scene/scene.xml}
read -r -a collector_cpus <<< "${COLLECTOR_CPUS:-0 2 4 6 8 10 12 13 14 15 16 17}"
resume_args=()
if [[ -n ${RESUME_CHECKPOINT:-} ]]; then
    resume_args=(--resume "$RESUME_CHECKPOINT")
fi

mkdir -p -- "$(dirname -- "$run_dir")"
export PYTHONPATH="$PWD/src:$amp_workspace${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

exec "$python_bin" -X faulthandler -m supermimic.sugarv2.interaction_train \
    --archive "$amp_workspace/experiments/interaction_generation" \
    --scene "$scene" --teacher "$teacher" --output-dir "$run_dir" \
    --device "${M1_TRAIN_DEVICE:-cuda:0}" --minutes "${TRAIN_MINUTES:-300}" \
    --seed 42 --steps 64 --eval-every 30 --cpu-ids "${collector_cpus[@]}" "${resume_args[@]}"

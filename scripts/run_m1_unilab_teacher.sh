#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s OUTPUT_DIR\n' "$0" >&2
    exit 2
fi
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

python_bin=${TRAIN_PYTHON:-"$HOME/miniconda3/envs/go2_unilab/bin/python"}
dataset=${DATASET_DIR:-"$HOME/AMP-LOCO-M1/experiments/ball_collection_dataset_v1"}
scene=${SCENE_XML:-logs/m1_unilab_physics_benchmark/scene/scene.xml}
assisted_scene=${ASSISTED_SCENE_XML:-logs/m1_unilab_physics_benchmark/assisted_scene/scene.xml}
resume=${RESUME_FROM:-logs/m1_assisted_ball_teacher_student_20261130/teacher/teacher_best.pt}
additional=${TEACHER_MINUTES:-40}
envs=${TRAIN_ENVS:-1024}
read -r -a collector_cpus <<< "${COLLECTOR_CPUS:-0 2 4 6 8 10 12 13 14 15 16 17}"
output=$1

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

budget=$("$python_bin" - "$resume" "$additional" <<'PY'
import math
import sys
import torch

minutes = float(sys.argv[2])
if not math.isfinite(minutes) or minutes <= 0:
    raise SystemExit("TEACHER_MINUTES must be finite and positive")
checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
print(checkpoint["elapsed_s"] / 60. + minutes)
PY
)

mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"
common=(--dataset "$dataset" --collector-cpus "${collector_cpus[@]}"
        --carry-progress reference_path --device cuda:0 --algorithm ppo)
assisted=(--unilab-scene "$assisted_scene" --assist-hold)
physical=(--unilab-scene "$scene")

evaluate_checkpoint() {
    local label=$1 checkpoint=$2
    shift 2
    printf '%s evaluating %s on the eight fixed cases\n' "$(date -Is)" "$label"
    "$python_bin" -m supermimic.sugarv2.ball_teacher "${common[@]}" "$@" \
        --output-dir "$output/$label" --evaluate-checkpoint "$checkpoint" \
        > "$output/$label.console.log" 2>&1
}

{
    evaluate_checkpoint baseline_assisted "$resume" "${assisted[@]}"
    evaluate_checkpoint baseline_physical "$resume" "${physical[@]}"

    printf '%s starting %s assisted minutes with %s CPU environments and a GPU learner\n' "$(date -Is)" "$additional" "$envs"
    "$python_bin" -m supermimic.sugarv2.ball_teacher "${common[@]}" "${assisted[@]}" \
        --output-dir "$output/training" --resume-from "$resume" --minutes "$budget" \
        --envs "$envs" --steps 64 --eval-every 10 > "$output/training.console.log" 2>&1

    "$python_bin" - "$output/training/run.json" <<'PY'
import json
import sys
from pathlib import Path

status = json.loads(Path(sys.argv[1]).read_text())["status"]
if status != "complete":
    raise SystemExit(f"Teacher exited with status {status!r}")
PY
    for checkpoint in best latest; do
        weights="$output/training/teacher_${checkpoint}.pt"
        evaluate_checkpoint "${checkpoint}_assisted" "$weights" "${assisted[@]}"
        evaluate_checkpoint "${checkpoint}_physical" "$weights" "${physical[@]}"
    done
    printf '%s training and fixed-case evaluations complete\n' "$(date -Is)"
} 2>&1 | tee "$output/pipeline.log"

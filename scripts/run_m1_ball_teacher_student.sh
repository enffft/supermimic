#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

python_bin=${TRAIN_PYTHON:-"${HOME}/miniconda3/envs/go2_unilab/bin/python"}
dataset=${DATASET_DIR:-"${HOME}/AMP-LOCO-M1/experiments/ball_collection_dataset_v1"}
scene=${SCENE_XML:-logs/m1_unilab_physics_benchmark/scene/scene.xml}
algorithm=${ALGORITHM:-ppo}
teacher_minutes=${TEACHER_MINUTES:-180}
student_minutes=${STUDENT_MINUTES:-300}
envs=${TRAIN_ENVS:-1024}
eval_every=${EVAL_EVERY:-20}
device=${TRAIN_DEVICE:-cuda:0}
output=$1
teacher_dir="$output/teacher"
student_dir="$output/student"

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

if [[ ! -f "$scene" ]]; then
    printf 'Missing UniLab scene %s. See docs/TRAINING.md for scene export.\n' "$scene" >&2
    exit 2
fi
if [[ "$algorithm" != ppo && "$algorithm" != supermimic ]]; then
    printf 'ALGORITHM must be ppo or supermimic.\n' >&2
    exit 2
fi
initialization=()
total_minutes=$teacher_minutes
if [[ -n ${INITIALIZE_FROM:-} && -n ${RESUME_FROM:-} ]]; then
    printf 'Use either INITIALIZE_FROM or RESUME_FROM.\n' >&2
    exit 2
fi
if [[ -n ${INITIALIZE_FROM:-} ]]; then
    initialization=(--initialize-from "$INITIALIZE_FROM")
elif [[ -n ${RESUME_FROM:-} ]]; then
    initialization=(--resume-from "$RESUME_FROM")
    total_minutes=$("$python_bin" - "$RESUME_FROM" "$teacher_minutes" <<'PY'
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
fi
read -r -a collector_cpus <<< "${COLLECTOR_CPUS:-}"

mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"
common=(--dataset "$dataset" --envs "$envs" --eval-every "$eval_every" --device "$device"
        --unilab-scene "$scene")
if (( ${#collector_cpus[@]} )); then
    common+=(--collector-cpus "${collector_cpus[@]}")
fi
{
    printf '%s starting UniLab %s teacher for %s minutes\n' "$(date -Is)" "$algorithm" "$teacher_minutes"
    "$python_bin" -m supermimic.sugarv2.ball_teacher "${common[@]}" \
        --output-dir "$teacher_dir" --algorithm "$algorithm" --minutes "$total_minutes" \
        --carry-progress reference_path "${initialization[@]}" > "$output/teacher.console.log" 2>&1

    "$python_bin" - "$teacher_dir" <<'PY'
import json
from pathlib import Path
import sys

teacher_dir = Path(sys.argv[1])
status = json.loads((teacher_dir / "run.json").read_text())["status"]
if status != "complete":
    raise SystemExit(f"Teacher exited with status {status!r}. Student stage requires a completed teacher run.")
if not (teacher_dir / "teacher_best.pt").is_file():
    raise SystemExit("Completed teacher run has no best checkpoint")
PY

    printf '%s starting student distillation for %s minutes\n' "$(date -Is)" "$student_minutes"
    "$python_bin" -m supermimic.sugarv2.ball_distill "${common[@]}" \
        --teacher "$teacher_dir/teacher_best.pt" --minutes "$student_minutes" \
        --output-dir "$student_dir" > "$output/student.console.log" 2>&1

    "$python_bin" - "$student_dir" <<'PY'
import json
from pathlib import Path
import sys

status = json.loads((Path(sys.argv[1]) / "run.json").read_text())["status"]
if status != "complete":
    raise SystemExit(f"Student exited with status {status!r}")
PY
    printf '%s teacher and student stages complete\n' "$(date -Is)"
} 2>&1 | tee "$output/pipeline.log"

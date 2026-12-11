#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'HELP'
Usage: scripts/play_m1_dynamic_teacher.sh [BALL_COUNT] [CHECKPOINT] [OPTIONS]

BALL_COUNT defaults to 1 (choose 1 to 4).
CHECKPOINT defaults to the newest aligned Teacher checkpoint in logs/m1_multiball.

Options:
  --assist-hold  Enable the training-time hold assistance in playback.
  --headless     Save the rollout without opening the MuJoCo viewer.
  --steps N      Limit playback to N control steps.
  --frame N      Start from a reference frame before the first contact.
  --reference ID Select a scene from the held-out bank for BALL_COUNT.

M1_TEACHER_PYTHON can override the go2_unilab Python executable.
HELP
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  usage
  exit 0
fi

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ball_count=1
if [[ -n ${1:-} && $1 != --* ]]; then
  ball_count=$1
  shift
fi
if [[ ! $ball_count =~ ^[1-4]$ ]]; then
  printf 'Choose a ball count from 1 to 4.\n' >&2
  exit 2
fi

checkpoint=
if [[ -n ${1:-} && $1 != --* ]]; then
  checkpoint=$(realpath -- "$1")
  shift
fi

cd "$repo_dir"
logs=logs/m1_multiball
if [[ -z $checkpoint && -d $logs ]]; then
  checkpoint=$(find "$logs" -mindepth 2 -maxdepth 2 \( -path '*/teacher_aligned_*/teacher.pt' -o -path '*/teacher_full_residual_*/teacher.pt' \) \
    -type f -printf '%T@ %p\n' | LC_ALL=C sort -nr | sed -n '1s/^[^ ]* //p')
fi
if [[ -z $checkpoint || ! -f $checkpoint ]]; then
  printf 'No Teacher checkpoint found. Pass its path as the second argument.\n' >&2
  exit 2
fi

bank="$logs/eval_$ball_count"
if [[ ! -f $bank/index.json ]]; then
  printf 'Held-out Motion Bank missing: %s\n' "$bank/index.json" >&2
  exit 2
fi

python_bin=${M1_TEACHER_PYTHON:-"$HOME/miniconda3/envs/go2_unilab/bin/python"}
if ! command -v "$python_bin" >/dev/null 2>&1; then
  printf 'Set M1_TEACHER_PYTHON to the Python executable in go2_unilab.\n' >&2
  exit 2
fi

viewer=(--viewer)
options=()
for arg in "$@"; do
  if [[ $arg == --headless ]]; then
    viewer=()
  else
    options+=("$arg")
  fi
done

out_dir=$(mktemp -d "$repo_dir/$logs/play.XXXXXXXX")
export PYTHONPATH="$repo_dir/src:$repo_dir:$repo_dir/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

printf 'Checkpoint %s\nRollout %s/rollout.npz\n' "$checkpoint" "$out_dir"
exec "$python_bin" -m supermimic.sugarv2.dynamic_train replay \
  --checkpoint "$checkpoint" --bank "$bank" --ball-count "$ball_count" \
  --output "$out_dir/rollout.npz" "${viewer[@]}" "${options[@]}"

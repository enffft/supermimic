#!/usr/bin/env bash
set -euo pipefail

if (( $# != 5 )); then
  printf 'Usage: %s DATASET CONVERTED_REFERENCES INITIAL_WBC RUN_DIR MINUTES\n' "$0" >&2
  exit 2
fi

dataset=$1
references=$2
initial=$3
output=$4
minutes=$5
cd "$(dirname "$0")/.."
python_bin=${SUGARV2_PYTHON:-python}
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

"$python_bin" -m supermimic.sugarv2.online \
  --dataset "$dataset" --references "$references" --initial-wbc "$initial" --output-dir "$output" \
  --minutes "$minutes" --num-envs 128 --steps 96 --action-std .05
for window in approach place; do
  "$python_bin" -m supermimic.sugarv2.evaluate \
    --dataset "$dataset" --references "$references" --controller "$output/wbc_latest.pt" \
    --window "$window" --output "$output/final_$window.json"
done

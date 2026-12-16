#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
export PYTHONPATH="src:.${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

python_exe="${TRACKER_PYTHON:-python}"
run_dir="${1:-logs/go2_unified_contact}"
output_dir="${2:-results/go2_mani_contact_tracker}"
tracker=supermimic.push_elevator.contact_tracker.cli

if (( $# >= 2 )); then shift 2; else shift "$#"; fi
"$python_exe" -u -m "$tracker" train --log-dir "$run_dir" "$@"
for action_mode in deterministic sampled; do
    options=()
    if [[ "$action_mode" == sampled ]]; then options+=(--sampled); fi
    CUDA_VISIBLE_DEVICES="" "$python_exe" -u -m "$tracker" evaluate "$run_dir/checkpoint.pt" \
        --slope 20 "${options[@]}" --output "$output_dir/unified_eval_${action_mode}.json"
done

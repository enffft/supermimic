#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
export PYTHONPATH="src:.${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

python_exe="${TRACKER_PYTHON:-python}"
run_dir="${1:-logs/go2_mani_contact_tracker}"
output_dir="${2:-results/go2_mani_contact_tracker}"
tracker=supermimic.push_elevator.contact_tracker.cli

if (( $# >= 2 )); then shift 2; else shift "$#"; fi
"$python_exe" -u -m "$tracker" train --log-dir "$run_dir" "$@"
if "$python_exe" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["state"] != "finished")' "$run_dir/status.json"; then
    CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 \
        "$python_exe" -u -m "$tracker" evaluate-run "$run_dir" --output "$output_dir"
fi

#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    printf '%s\n' 'Usage: play_go2_contact_tracker.sh [checkpoint.pt] [--sampled] [--seed N] [--node NAME]' \
        'Opens the 90-degree Go2 Contact Tracker course in the MuJoCo viewer.' \
        'Default checkpoint: logs/go2_unified_contact/checkpoint.pt (activate go2_unilab first).'
    exit 0
fi

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
checkpoint="$repo_root/logs/go2_unified_contact/checkpoint.pt"
if (( $# )) && [[ "$1" != -* ]]; then
    checkpoint="$(realpath -- "$1")"
    shift
fi
if [[ ! -f "$checkpoint" ]]; then
    printf 'Checkpoint file not found: %s\n' "$checkpoint" >&2
    exit 1
fi

cd "$repo_root"
export PYTHONPATH="src:.${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
exec "${TRACKER_PYTHON:-python}" -m supermimic.push_elevator.contact_tracker.cli \
    view "$checkpoint" --slope 90 "$@"

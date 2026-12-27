#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=logs/m1_multiball
out=$1
mode=$2
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
teacher="$logs/cvae_teacher_rl_20261226_143320/final/teacher.pt"
clean="$logs/phase_replay_teacher_20261221_193804/rolled_bank"
pool="$logs/cvae_student_20261227_165215/pool"
source="$logs/cvae_student_20261227_165215/train_to_60_20261227_175623/checkpoint_00005349"
entry=(python -u scripts/m1_student_dagger.py)
control=(--controller "$controller" --clean "$clean" --device cuda --seed 731)
max_minutes=$(python - "$source/state.pt" <<'PY'
import sys
import torch
state = torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True)
assert state["iteration"] == 5349
print(state["elapsed_s"] / 60 + 30)
PY
)
training=(--teacher "$teacher" --pool "$pool" --expert-pool "$out/expert"
          --expert-fraction .5 --envs 1024 --collect-steps 8 --updates 4 --batch 2048
          --replay-capacity 131072 --recent-fraction .5 --lr 1e-4
          --teacher-probability 0 --online-pool --dev-per-count 1
          --eval-every-minutes 5 --max-minutes "$max_minutes" --migration-check-minutes 0)
case "$mode" in
  smoke)
    "${entry[@]}" train "${control[@]}" "${training[@]}" \
      --resume "$source" --expert-init-from-resume --eval-steps 32 \
      --additional-blocks 2 --output "$out/smoke"
    "${entry[@]}" train "${control[@]}" "${training[@]}" \
      --resume "$out/smoke/latest" --eval-steps 32 \
      --additional-blocks 1 --output "$out/smoke_resume"
    python "$(dirname "$0")/verify_smoke.py" "$controller" "$clean" "$source" "$out"
    ;;
  train)
    test -f "$out/smoke_checks.json"
    "${entry[@]}" train "${control[@]}" "${training[@]}" \
      --resume "$source" --expert-init-from-resume --output "$out/train"
    ;;
  evaluate_source)
    "${entry[@]}" evaluate "${control[@]}" --checkpoint "$source/student.pt" \
      --split validation --per-count 5 --batch 20 --traces --output "$out/validation_source"
    ;;
  evaluate)
    for policy in best final; do
      "${entry[@]}" evaluate "${control[@]}" --checkpoint "$out/train/$policy.pt" \
        --split validation --per-count 5 --batch 20 --traces --output "$out/validation_$policy"
    done
    python scripts/summarize_m1_student_expert_replay.py "$out"
    ;;
esac

#!/usr/bin/env bash
set -euo pipefail
cd /home/yifeiy/ws_supermimic_sugarv2
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
run=${1:?Existing experiment root required}
logs=logs/m1_multiball
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
clean="$logs/student_bc.VE5O70DU/demos"
snapshots="$logs/alternating_formal.xxI3R155/seed"
source="$logs/tracking_only_reward.yhbSXyol/C/checkpoints/block_00027627"
common=(--controller "$controller" --device cuda --envs 2048 --steps-per-env 1 --seed 731
 --noise-si .045 1.35 .045 0 --noise-correlation .95 --compile all --transfer pageable
 --wm-micro 2048 --actor-micro 1024 --wm-batch 2048 --actor-batch 4096
 --replay-frames 512 --warmup 300 --reward-version tracking_only_v1 --actor-bootstrap-weight 0
 --iterations 100000 --selection task --eval-at-start --eval-at-end --eval-every-minutes 5
 --eval-every-steps 0 --checkpoint-keep 16 --checkpoint-every 100000 --gradient-diagnostics-every 100)
budget() {
 "$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["elapsed_s"]/60+60)' "$1/clock.json"
}
evaluate() {
 "$py" scripts/m1_supermimic_training.py evaluate --controller "$controller" --clean "$1" --checkpoint "$2" --output "$3" --split "$4" --device cuda --batch 100 "${@:5}"
}
"$py" scripts/m1_supermimic_training.py train "${common[@]}" --clean "$clean" --snapshots "$snapshots" \
 --resume "$source" --output "$run/teacher_1" --max-minutes "$(budget "$source")" > "$run/teacher_1.log" 2>&1
best_dir=$(readlink -f "$run/teacher_1/best")
best_block=${best_dir##*_}
best="$run/teacher_1/checkpoints/block_$best_block"
test -f "$best/state.pt"
evaluate "$clean" "$source" "$run/teacher_source_validation" validation --per-count 5
evaluate "$clean" "$best" "$run/teacher_1_validation" validation --per-count 5
# All heavy tasks run serially. Failures in catalogue preparation leave the
# old bank intact and use the expressly authorized continuation fallback.
prepare_bank() {
 mkdir "$run/generated" || return
 for count in 1 2 3 4; do
  "$py" -m tools.ball_collection.dynamic_bank --config experiments/m1_motion_generation/20261209_dynamic_multiball/randomization.yaml \
    --output "$run/generated/balls_$count" --ball-count "$count" --workers 4 \
    --seed "$((2026130000 + count*1000))" --count 50 --attempts 500 > "$run/generated/balls_$count.log" 2>&1 || return
 done
 evaluate "$clean" "$best" "$run/mastery" train || return
 "$py" scripts/m1_roll_motion_bank.py --clean "$clean" --generated "$run/generated" \
   --mastery "$run/mastery/results.json" --output "$run/rolled_bank" || return
 "$py" scripts/m1_student_dagger.py pool --controller "$controller" --clean "$run/rolled_bank" \
   --teacher "$best/teacher.pt" --output "$run/rolled_pool" --envs 256 --device cuda > "$run/rolled_pool.log" 2>&1 || return
}
if prepare_bank; then
  "$py" scripts/m1_supermimic_training.py train "${common[@]}" --clean "$run/rolled_bank" --snapshots "$run/rolled_pool" \
    --bank-warm-start "$best" --output "$run/teacher_2" --max-minutes "$(budget "$best")" > "$run/teacher_2.log" 2>&1
  evaluate "$clean" "$run/teacher_2/best" "$run/teacher_2_validation" validation --per-count 5
  # Evaluate only new training trajectories with a separate index.
  mkdir "$run/new_only"
  "$py" -c 'import json,sys; rows=json.load(open(sys.argv[1]))["new"]; open(sys.argv[2],"w").writelines(json.dumps(r)+"\n" for r in rows)' "$run/rolled_bank/migration.json" "$run/new_only/episodes.jsonl"
  evaluate "$run/new_only" "$best" "$run/new_before" train --per-count 5
  evaluate "$run/new_only" "$run/teacher_2/best" "$run/new_after" train --per-count 5
else
  echo "Bank preparation failed. Continuing from the selected stage-one checkpoint on its original catalogue." > "$run/bank_fallback.txt"
  "$py" scripts/m1_supermimic_training.py train "${common[@]}" --clean "$clean" --snapshots "$snapshots" \
    --resume "$best" --output "$run/teacher_2_original" --max-minutes "$(budget "$best")" > "$run/teacher_2_original.log" 2>&1
  evaluate "$clean" "$run/teacher_2_original/best" "$run/teacher_2_validation" validation --per-count 5
fi

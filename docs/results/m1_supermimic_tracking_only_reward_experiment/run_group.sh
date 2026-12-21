#!/usr/bin/env bash
set -euo pipefail
cd /home/yifeiy/ws_supermimic_sugarv2
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=4
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
exp=${2:?Pass a new experiment output directory}
run=logs/m1_multiball/supermimic_action_stability_20261220_0800.3ej3t4DI
mkdir -p "$exp"
source_ckpt="$run/train/checkpoints/block_00026368"
group=$1
output="$exp/$group"
common=(--controller logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt
 --clean logs/m1_multiball/student_bc.VE5O70DU/demos
 --snapshots logs/m1_multiball/alternating_formal.xxI3R155/seed
 --device cuda --envs 2048 --steps-per-env 1 --seed 731 --noise-si .045 1.35 .045 0
 --compile all --transfer pageable --actor-micro 1024 --wm-micro 2048
 --wm-batch 2048 --actor-batch 4096 --iterations 80000 --selection tracking
 --eval-at-start --eval-at-end --eval-every-minutes 5 --eval-every-steps 0
 --checkpoint-keep 8 --checkpoint-every 100000 --gradient-diagnostics-every 100
 --output "$output")
if [[ "$group" == A ]]; then
  minutes=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["elapsed_s"]/60+20)' "$source_ckpt/clock.json")
  exec "$py" scripts/m1_supermimic_training.py train "${common[@]}" --resume "$source_ckpt" --max-minutes "$minutes"
fi
weight=1
if [[ "$group" == C ]]; then weight=0; fi
exec "$py" scripts/m1_supermimic_training.py train "${common[@]}" --initialize "$source_ckpt" --reward-version tracking_only_v1 --actor-bootstrap-weight "$weight" --max-minutes 20

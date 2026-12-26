#!/usr/bin/env bash
set -euo pipefail

cd /home/yifeiy/ws_supermimic_sugarv2
source /home/yifeiy/miniconda3/etc/profile.d/conda.sh
conda activate go2_unilab

export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=4

logs=logs/m1_multiball
out=${1:?pass the RL output directory}
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
clean="$logs/phase_replay_teacher_20261221_193804/rolled_bank"
cvae_init="$logs/cvae_joint_pretrain_20261226_134138/best.pt"

command_file="${out}.command.txt"
training_log="${out}.training.log"
cat > "$command_file" <<EOF
cd /home/yifeiy/ws_supermimic_sugarv2
source /home/yifeiy/miniconda3/etc/profile.d/conda.sh
conda activate go2_unilab
export PYTHONPATH="$PYTHONPATH"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=4
python -u scripts/m1_supermimic_training.py train \\
  --controller "$controller" \\
  --clean "$clean" \\
  --actor-architecture cvae \\
  --cvae-init "$cvae_init" \\
  --output "$out" \\
  --device cuda \\
  --seed 731 \\
  --envs 2048 \\
  --steps-per-env 1 \\
  --replay-frames 512 \\
  --warmup 300 \\
  --wm-batch 2048 \\
  --wm-micro 2048 \\
  --actor-batch 4096 \\
  --actor-micro 1024 \\
  --actor-lr 6e-5 \\
  --actor-ramp 1000 \\
  --actor-hold 20000 \\
  --reward-version tracking_only_v1 \\
  --actor-bootstrap-weight 0 \\
  --noise-si .045 1.35 .045 0 \\
  --noise-correlation .95 \\
  --compile all \\
  --transfer pageable \\
  --selection tracking \\
  --eval-at-start \\
  --eval-at-end \\
  --eval-every-minutes 5 \\
  --checkpoint-every-minutes 30 \\
  --checkpoint-keep 16 \\
  --iterations 100000 \\
  --max-minutes 180
EOF

python -u scripts/m1_supermimic_training.py train \
  --controller "$controller" \
  --clean "$clean" \
  --actor-architecture cvae \
  --cvae-init "$cvae_init" \
  --output "$out" \
  --device cuda \
  --seed 731 \
  --envs 2048 \
  --steps-per-env 1 \
  --replay-frames 512 \
  --warmup 300 \
  --wm-batch 2048 \
  --wm-micro 2048 \
  --actor-batch 4096 \
  --actor-micro 1024 \
  --actor-lr 6e-5 \
  --actor-ramp 1000 \
  --actor-hold 20000 \
  --reward-version tracking_only_v1 \
  --actor-bootstrap-weight 0 \
  --noise-si .045 1.35 .045 0 \
  --noise-correlation .95 \
  --compile all \
  --transfer pageable \
  --selection tracking \
  --eval-at-start \
  --eval-at-end \
  --eval-every-minutes 5 \
  --checkpoint-every-minutes 30 \
  --checkpoint-keep 16 \
  --iterations 100000 \
  --max-minutes 180 \
  2>&1 | tee "$training_log"

if [[ -d "$out" ]]; then
    cp "$command_file" "$out/command.txt"
    cp "$training_log" "$out/training.log"
fi

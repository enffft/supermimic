#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4

mode=${1:?use smoke, train or resume}
out=$(realpath "${2:?pass the transfer run directory}")
logs="$PWD/logs/m1_multiball"
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
source="$logs/cvae_teacher_rl_20261226_143320/final"
old="$logs/phase_replay_teacher_20261221_193804/rolled_bank"
reconstruction=${M1_CVAE_RECON_WEIGHT:-1.0}
actor_micro=${M1_CVAE_ACTOR_MICRO:-1024}

common=(--controller "$controller" --clean "$out/catalog" --device cuda --seed 731
  --actor-architecture cvae --reward-version tracking_only_v1 --actor-bootstrap-weight 0 --actor-lr 6e-5
  --actor-ramp 1000 --actor-hold 20000 --selection task --noise-si .045 1.35 .045 0 --noise-correlation .95
  --cvae-reconstruction-weight "$reconstruction" --cvae-kl-start .0001 --cvae-kl-end .001
  --cvae-kl-warmup-updates 2000 --eval-every-steps 0 --steps-per-env 1 --replay-frames 512 --transfer pageable)

run() {
  printf '%q ' python -u scripts/m1_supermimic_training.py train "${common[@]}" "$@" > "$out/$mode.command.sh"
  printf '\n' >> "$out/$mode.command.sh"
  python -u scripts/m1_supermimic_training.py train "${common[@]}" "$@"
}

case "$mode" in
  smoke)
    if [[ ! -f "$out/smoke_repair/teacher.pt" ]]; then
      python -u scripts/m1_cvae_transfer.py repair --controller "$controller" --clean "$out/catalog" \
        --checkpoint "$source/teacher.pt" --data "$out/physical_train" --output "$out/smoke_repair" --max-updates 1000
    fi
    small=(--envs 128 --per-count 4 --warmup 1 --wm-batch 128 --wm-micro 128 --actor-batch 128
           --actor-micro 48 --compile off --max-minutes 12 --cvae-init "$out/smoke_repair/teacher.pt")
    run "${small[@]}" --cvae-transfer "$source/state.pt" --output "$out/smoke" --iterations 32
    run "${small[@]}" --resume "$out/smoke/final/state.pt" --output "$out/smoke_resume" --iterations 48
    ;;
  train)
    run --cvae-init "$out/repair/teacher.pt" --cvae-transfer "$source/state.pt" --output "$out/rl" \
      --envs 2048 --warmup 300 --wm-batch 2048 --wm-micro 2048 --actor-batch 4096 --actor-micro "$actor_micro" \
      --compile "${M1_CVAE_COMPILE:-all}" --iterations 100000 --max-minutes 180 --checkpoint-every-minutes 30 --checkpoint-keep 16
    python -u scripts/evaluate_m1_cvae_transfer.py --controller "$controller" --old-clean "$old" \
      --source "$source/teacher.pt" --run "$out"
    ;;
  resume)
    checkpoint=${3:?pass the full checkpoint}
    destination=${4:?pass a new RL output directory}
    run --cvae-init "$out/repair/teacher.pt" --resume "$checkpoint" --output "$destination" \
      --envs 2048 --warmup 300 --wm-batch 2048 --wm-micro 2048 --actor-batch 4096 --actor-micro "$actor_micro" \
      --compile "${M1_CVAE_COMPILE:-all}" --iterations 100000 --max-minutes 180 --checkpoint-every-minutes 30 --checkpoint-keep 16
    python -u scripts/evaluate_m1_cvae_transfer.py --controller "$controller" --old-clean "$old" \
      --source "$source/teacher.pt" --run "$out" --rl "$destination"
    ;;
  *) exit 2 ;;
esac

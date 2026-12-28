#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=logs/m1_multiball
out=$1
mode=$2
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
clean="$logs/phase_replay_teacher_20261221_193804/rolled_bank"
teacher="$logs/cvae_teacher_rl_20261226_143320/final/teacher.pt"
student="$logs/cvae_student_expert_20261227_202544/train/best.pt"
pool="$logs/cvae_student_20261227_165215/pool/pool.pt"
expert="$logs/cvae_student_expert_20261227_202544/expert"
audit="$logs/cvae_student_latent_audit_20261228_084712"
joint="$logs/cvae_joint_pretrain_20261226_134138/best.pt"
base=(--controller "$controller" --teacher "$teacher" --student "$student" --clean "$clean" --device cuda --seed 731)
case "$mode" in
  collect)
    python -u scripts/m1_cvae_collect_corrections.py "${base[@]}" --pool "$pool" --output "$out/data" \
      --envs 192 --steps 11100 --rsi-steps 128 --stride 2
    ;;
  coverage)
    python -u scripts/m1_cvae_evaluate_fixed_prior.py "${base[@]}" --data "$out/data" --output "$out/coverage"
    ;;
  fit)
    python -u scripts/m1_cvae_fit_fixed_prior.py "${base[@]}" --data "$out/data" --expert "$expert" --output "$out/fit" \
      --steps 3000 --small-steps 800 --small-count 6144 --batch 2048 --lr 1e-4 --eval-every 200
    ;;
  evaluate)
    python -u scripts/m1_cvae_evaluate_fixed_prior.py "${base[@]}" --audit "$audit" \
      --prior "$out/fit/mixed/best.pt" --output "$out/evaluation"
    ;;
  standard)
    for name in best final; do
      python -u scripts/m1_student_dagger.py evaluate --controller "$controller" --clean "$clean" \
        --checkpoint "$out/fit/mixed/$name.pt" --device cuda --cpus 0 2 --split validation \
        --per-count 5 --seed 731 --batch 20 --output "$out/standard_$name"
    done
    ;;
  representation)
    python -u scripts/audit_m1_cvae_motion_representation.py "${base[@]}" --audit "$audit" --joint "$joint" \
      --data "$out/data" --output "$out/representation" --probe-rows 180000 --steps 1500
    ;;
  transition)
    python -u scripts/analyze_m1_cvae_transitions.py --controller "$controller" --clean "$clean" --audit "$audit" \
      --output "$out/transition"
    ;;
  neighbors)
    python -u scripts/analyze_m1_cvae_transitions.py --controller "$controller" --clean "$clean" --audit "$audit" \
      --features "$out/representation/neighbor_inputs.pt" --output "$out/transition"
    ;;
  summarize)
    python -u scripts/summarize_m1_cvae_fixed_prior.py --audit "$audit" --training "$out/fit" \
      --evaluation "$out/evaluation" --data "$out/data" --output "$out/summary" --videos
    ;;
esac

# M1 CVAE Student 复现命令

使用仓库根目录和 `go2_unilab`。以下命令把新产物写入独立目录，原实验目录为 `logs/m1_multiball/cvae_student_20261227_165215`。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

logs=logs/m1_multiball
out="$(mktemp -d "$logs/cvae_student_recheck.XXXXXXXX")"
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
teacher="$logs/cvae_teacher_rl_20261226_143320/final/teacher.pt"
clean="$logs/phase_replay_teacher_20261221_193804/rolled_bank"
entry=(python -u scripts/m1_student_dagger.py)
control=(--controller "$controller" --clean "$clean" --device cuda --seed 731)
rollout=(--teacher "$teacher" --pool "$out/pool"
         --collect-steps 8 --updates 4 --recent-fraction .5 --lr 1e-4
         --teacher-probability 0 --online-pool --dev-per-count 1)
alignment=(--teacher "$teacher" --data "$out/pool/alignment"
           --batch 2048 --lr 1e-4 --eval-every 100)
full=(--envs 1024 --batch 2048 --replay-capacity 131072 --eval-every-minutes 5)

"${entry[@]}" pool "${control[@]}" --teacher "$teacher" --envs 128 --steps 11100 \
  --alignment-stride 8 --alignment-validation-per-count 5 --output "$out/pool"
"${entry[@]}" align "${control[@]}" "${alignment[@]}" --steps 2000 --output "$out/alignment"

"${entry[@]}" train "${control[@]}" "${rollout[@]}" --warm-start "$out/alignment/best.pt" \
  --envs 32 --batch 256 --replay-capacity 8192 --max-minutes 8 \
  --additional-blocks 24 --eval-steps 600 --output "$out/smoke"
"${entry[@]}" train "${control[@]}" "${rollout[@]}" --resume "$out/smoke/latest" \
  --envs 32 --batch 256 --replay-capacity 8192 --max-minutes 8 \
  --additional-blocks 2 --eval-steps 600 --output "$out/smoke_resume"

"${entry[@]}" train "${control[@]}" "${rollout[@]}" --warm-start "$out/alignment/best.pt" \
  --envs 128 --batch 2048 --replay-capacity 131072 --max-minutes 5 \
  --eval-every-minutes 1 --additional-blocks 500 --output "$out/alignment_correction"
"${entry[@]}" align "${control[@]}" "${alignment[@]}" \
  --warm-start "$out/alignment_correction/best.pt" \
  --replay-checkpoint "$out/alignment_correction/latest" \
  --steps 1000 --output "$out/alignment_mixed"

"${entry[@]}" train "${control[@]}" "${rollout[@]}" --warm-start "$out/alignment_mixed/best.pt" \
  --envs 32 --batch 256 --replay-capacity 8192 --max-minutes 8 \
  --additional-blocks 24 --output "$out/smoke_refined"

# 第一段训练在这项五分钟检查触发后退出。
"${entry[@]}" train "${control[@]}" "${rollout[@]}" "${full[@]}" \
  --warm-start "$out/alignment_mixed/best.pt" --max-minutes 60 \
  --migration-check-minutes 5 --output "$out/train"

# 同一训练累计 60 分钟。latest 是第一段的完整保存点。
"${entry[@]}" train "${control[@]}" "${rollout[@]}" "${full[@]}" \
  --resume "$out/train/latest" --max-minutes 60 \
  --migration-check-minutes 0 --output "$out/train_to_60"

for checkpoint in best final; do
  "${entry[@]}" evaluate "${control[@]}" --checkpoint "$out/train_to_60/$checkpoint.pt" \
    --split validation --per-count 5 --traces --output "$out/validation_$checkpoint"
done

"${entry[@]}" play "${control[@]}" --checkpoint "$out/train_to_60/best.pt" \
  --split validation --episode-id 740
"${entry[@]}" play "${control[@]}" --checkpoint "$out/train_to_60/final.pt" \
  --split validation --episode-id 541
```

五分钟分段结果使用 `train/best.pt`、`train/checkpoint_00000535/student.pt` 和 `student_dagger_formal_20261221_144416/train/best.pt`，依次替换评估命令中的 `--checkpoint`。参考 Teacher 的固定 20 场对照使用原 [Teacher 流程](../../m1_cvae_teacher_training.md)。原始完整保存点和权重文件的路径及哈希见 [检查点清单](checkpoints.json)。

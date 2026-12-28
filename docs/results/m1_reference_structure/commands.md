# 配对参考与审核运行命令

使用仓库根目录和 `go2_unilab`。原实验目录为 `logs/m1_multiball/reference_structure_audit_20261228_094532`。复跑时使用一个新的目录。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

logs=logs/m1_multiball
out="$(mktemp -d "$logs/reference_structure_audit.XXXXXXXX")"
bank="$logs/phase_replay_teacher_20261221_193804/rolled_bank"
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
teacher="$logs/cvae_teacher_rl_20261226_143320/final/teacher.pt"

python -u scripts/audit_m1_reference_structure.py --bank "$bank" --seed 731 \
  --groups A --workers 8 --output "$out/baseline" > "$out/baseline.log" 2>&1
python -u scripts/audit_m1_reference_structure.py --bank "$bank" --seed 731 \
  --groups B C --workers 7 --output "$out/paired" > "$out/paired.log" 2>&1
python -u scripts/summarize_m1_reference_structure.py --run "$out" \
  --output "$out/analysis_complete" --controller "$controller" --teacher "$teacher"
python docs/results/m1_reference_structure/locate_rejections.py "$out"
python -u scripts/render_m1_reference_structure.py --run "$out" --output "$out/videos" \
  --episodes 588 387

python -m tools.ball_collection.dynamic_bank \
  --config experiments/m1_motion_generation/20261228_causal_multiball/causal.yaml \
  --output "$out/public_cli" --workers 1 --ball-count 2 --seed 410650 --attempts 1 --count 1

python -m pytest -q tests/test_m1_causal_reference.py tests/test_m1_dynamic_multiball.py \
  tests/test_m1_command_latent.py tests/test_m1_cvae_command_latent.py tests/test_m1_tracking_validity.py
```

原运行先用含目标布局的五场短测检查 B/C，再固定最终代码跑 40 场配对。A 的首次运行在对布局 53 的 seed 重采样比较时中断，已完成的 39 条保留，改用相同归档场景和参数后用相同 A 命令加 `--resume --workers 1` 补跑缺少的一场。最终 40 条 A 的底盘位置、腿关节及臂关节数组均与归档逐项一致。

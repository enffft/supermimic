# 固定专家池续训的运行命令

在仓库根目录执行。原运行输出目录为 `logs/m1_multiball/cvae_student_expert_20261227_202544`，以下使用独立目录复跑。脚本中列出完整 Python 参数和原始 Teacher、Controller、Motion Bank、RSI Pool、Best5349 路径。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

scripts=docs/results/m1_cvae_student_expert_replay
out="$(mktemp -d logs/m1_multiball/cvae_student_expert_recheck.XXXXXXXX)"
bash "$scripts/collect.sh" "$out" > "$out/collect.log" 2>&1
bash "$scripts/run.sh" "$out" evaluate_source > "$out/evaluate_source.log" 2>&1
bash "$scripts/run.sh" "$out" smoke > "$out/smoke.log" 2>&1
bash "$scripts/run.sh" "$out" train > "$out/train.log" 2>&1
bash "$scripts/run.sh" "$out" evaluate > "$out/evaluate.log" 2>&1
MUJOCO_GL=egl python "$scripts/render_comparison.py" "$out"
```

短测记录来自 1024 环境的两次完整恢复及总计三个 collection block。使用与正式训练相同的恢复合同，并将短测开发集限制为 32 步。正式续训重新从 Best5349 开始。累计时间上限由源 `elapsed_s` 加 30 分钟计算。正常混采恢复以新 `state.pt` 为 `--resume`，使用相同的 `--expert-pool` 和 `--expert-fraction .5`，迁移参数 `--expert-init-from-resume` 仅用于首次添加专家池。

[专家采集脚本](collect.sh) · [实际训练与验证参数](run.sh) · [恢复检查](verify_smoke.py) · [视频渲染](render_comparison.py)

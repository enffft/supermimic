# 固定纠偏实验复现

在仓库根目录执行。脚本列出实际的模型、RSI、专家池、旧接管快照和 Motion Bank 路径。以下使用新输出目录复跑。

```bash
conda activate go2_unilab
out="$(mktemp -d logs/m1_multiball/cvae_student_fixed_correction_recheck.XXXXXXXX)"
runner=docs/results/m1_cvae_student_fixed_correction/run.sh
for stage in collect transition coverage fit evaluate representation neighbors summarize standard; do
  bash "$runner" "$out" "$stage" > "$out/$stage.log" 2>&1
done
```

收集、拟合与运动重建只使用脚本中各自定义的输入。拟合阶段本身不执行 MuJoCo 控制，闭环数据和评估权重分别保存在 `data`、`fit`、`evaluation`。

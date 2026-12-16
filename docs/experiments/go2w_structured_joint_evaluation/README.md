# Go2W Blind 105k → 130k 针对性能力评测

主对照为 105k。正式续训按用户指示在 130k 落盘后停止，共新增 25,000 次有效 Actor 更新。本评测覆盖本机实际保存的五个新 Checkpoint。135k 在图中标为缺失。

- [结论与代表性对比](evaluation_report.md)
- [训练摘要](data/training_summary.json) · [Checkpoint 筛选](data/checkpoint_selection.csv)
- [平地跟踪](data/flat_tracking.csv) · [累计运动与启停](data/motion_tracking.csv) · [地形](data/terrain_tracking.csv)
- [生效配置、模型哈希与选模规则](data/evaluation_manifest.json)

## 复现

在开发分支仓库根目录执行。初筛将同地形下的命令和多个 Actor 放进并行 MJLab world。`report_structured_joint.py` 生成下一阶段的模型列表。脚本固定评测种子为 2026，历史地形生成种子为 0。

```bash
base=/home/yifeiy/ws_go2_unilab
artifact="$base/artifacts/go2w_reference_reproduction"
run="$artifact/training/structured_precision_joint_20261216T053000_seed0"
out=$(mktemp -d "$artifact/eval/structured_joint_XXXXXXXX")
py="$artifact/venv/bin/python"
eval_tool=tools/go2w_reference/evaluate_structured_joint.py
report_tool=tools/go2w_reference/report_structured_joint.py
base_actor="$artifact/release/v8_latest_105000/model.pt"
models=("$run"/model_{11600,16600,21600,26600,31600}.pt)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl

"$py" "$eval_tool" --reference "$base/go2w-supermimic-reference" --suite flat \
  --output "$out/flat.json" --checkpoints "$base_actor" \
  "$artifact/release/v8_best_flat_90000/model.pt" \
  "$artifact/release/v8_best_longitudinal_65000/model.pt" "${models[@]}"
"$py" "$eval_tool" --reference "$base/go2w-supermimic-reference" --suite core \
  --output "$out/core.json" --checkpoints "$base_actor" "${models[@]}"
"$py" "$report_tool" --raw "$out"
mapfile -t chosen < <("$py" -c 'import json, sys; print(*json.load(open(sys.argv[1]))["advanced_checkpoint_paths"], sep="\n")' "$out/selection.json")
for suite in extra_flat harder; do
  "$py" "$eval_tool" --reference "$base/go2w-supermimic-reference" --suite "$suite" \
    --output "$out/$suite.json" --checkpoints "${chosen[@]}"
done
"$py" "$report_tool" --raw "$out" --training "$run" --report /path/to/new/report
```

复查单个现象可加 `--cases CASE_NAME`。此模式把紧凑轨迹写入本地 NPZ。列为模拟时间、相对课程原点的三轴位置、body-frame `vx/vy/wz` 和真实 heading。Git 中的 CSV 和 JSON 保留评测汇总。

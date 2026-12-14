# Go2W Blind 精细速度与复杂地形基线评测

使用从随机初始化训练至 60,000 轮的 Go2W Blind 策略。训练项目提交为 `4e68f21ba275c4dd99d9330e7671e6b6e36f3c51`，固定参考源码为 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。评测沿用对应的 MJLab/MuJoCo Warp 机器人资产、FP32 Actor、245 维机身系观测、模型内部 RunningNorm、200 Hz 物理与 50 Hz 控制。所有测试禁用探索噪声。 [基线报告](../go2w_reference_reproduction/long_run_evaluation.md) · [实验配置](experiment_config.json)

## 复现

在项目工作区根目录设置下面的变量。引用的 checkpoint 必须匹配配置中的 SHA-256。原有评测目录可在新输出目录之外保留。批量默认从已验证的 RTX 4070 SUPER 12 GB 设置 240 环境开始。每个完成的 shard 以独立压缩 NPZ 和经过哈希校验的 JSON 保存。用同一输出、配置和参数重复执行会恢复未完成的 shard。

```bash
base=/home/yifeiy/ws_go2_unilab
artifact="$base/artifacts/go2w_reference_reproduction"
reference="$base/go2w-supermimic-reference"
python="$artifact/venv/bin/python"
checkpoint="$artifact/training/blind_locomotion_20261214-020000_seed0/model_60000.pt"
cfg=docs/experiments/go2w_precision_benchmark/experiment_config.json
out="$(mktemp -d "$artifact/precision-benchmark-XXXXXXXX")"

export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl WARP_CACHE_PATH="$artifact/cache/warp"
unset CUDA_LAUNCH_BLOCKING

"$python" -B tools/go2w_reference/evaluate.py --aligned --reference "$reference" \
  --checkpoint "$checkpoint" --device cuda:0 --execution queued --output "$out/fixed" \
  --select stop forward_+0.30 backward_-0.30 lateral_+0.20 lateral_-0.20 yaw_+0.40 yaw_-0.40 up_L5 down_L5

"$python" -B tools/go2w_reference/benchmark_tracking.py --reference "$reference" \
  --checkpoint "$checkpoint" --config "$cfg" --output "$out/telemetry" \
  --suite flat stairs aux robust --smoke

"$python" -B tools/go2w_reference/benchmark_tracking.py --reference "$reference" \
  --checkpoint "$checkpoint" --config "$cfg" --output "$out/telemetry" \
  --suite flat stairs aux robust --batch-size 240

"$python" -B tools/go2w_reference/analyze_tracking.py --raw "$out/telemetry" \
  --output "$out/data" --config "$cfg"

"$python" -B tools/go2w_reference/plot_tracking.py --raw "$out/telemetry" \
  --data "$out/data" --figures "$out/figures" --config "$cfg"

"$python" -B tools/go2w_reference/render_tracking.py --reference "$reference" \
  --checkpoint "$checkpoint" --traces "$out/data/representative_traces.npz" --output "$out/videos"
```

初次平地与地形回归可运行 `"$python" -m pytest -q tests/tools/test_go2w_tracking_benchmark.py`。分析和出图需要 NumPy、pandas 及 Matplotlib。视频脚本额外使用 mediapy 和 EGL，回放已记录的机身和腿关节姿态，轮关节角度由原始轮速积分近似重建，默认 2 倍速。

以上命令覆盖完整计划。本次实际完成全部平地网格，地形使用 [实际执行范围](executed_scope.json)。复现本次范围时，正式收集命令只运行 `--suite flat`，再接下面的缩减版地形收集和分析。每个几何批次保留各试验的独立时限。

```bash
scope=docs/experiments/go2w_precision_benchmark/executed_scope.json
for label in up down aux robust; do
  mapfile -t spec < <("$python" -c 'import json,sys; b=next(x for x in json.load(open(sys.argv[1]))["terrain"]["batches"] if x["label"]==sys.argv[2]); print(b["suite"],*b["conditions"],sep="\n")' "$scope" "$label")
  "$python" -B tools/go2w_reference/benchmark_tracking.py --reference "$reference" \
    --checkpoint "$checkpoint" --config "$cfg" --output "$out/compact/$label" \
    --suite "${spec[0]}" --pack-terrain-speeds --batch-size 48 --first-seed 2026 --trials 3 \
    --conditions "${spec[@]:1}"
  mv "$out/compact/$label/${spec[0]}" "$out/telemetry/quick_$label"
done

"$python" -B tools/go2w_reference/analyze_tracking.py --raw "$out/telemetry" \
  --output "$out/data" --config "$cfg" --suites flat quick_up quick_down quick_aux quick_robust
```

本次平地因批量调整分为 `flat` 和 `flat_continuation`，分析时同时传入两个套件会严格校验条件和种子无遗漏或重叠。 [平地报告](precision_tracking_report.md) · [地形报告](terrain_tracking_report.md) · [研究问题](research_findings.md) · [原始数据索引](manifest.json)

## 数据定义

每个 NPZ 包含 `trace[T,B,F]`、各回合有效样本数 `lengths[B]`、首次通过时的控制步 `crossed[B]` 和终止原因位掩码 `reasons[B]`。逐步时间为 `(t + 1) * control_dt_s`。对应的 JSON 保存逐行试验条件、初始姿态、种子、实测摩擦参数和动态时限。各套件的 `plan.json` 保存字段布局、代码/权重校验值、随机种子及完整计划。仅前 `lengths[b]` 条是该回合的原始样本，失败后 padding 不参与统计。回合终止前的最后一步保留。

误差使用机身系 `[vx, vy, wz]`。位置使用地形原点坐标，朝向用 `wxyz` 四元数。另存世界系线速度、机身系角速度和轮地净接触力向量。腿轮力矩为 MuJoCo `qfrc_actuator`，不含关节外部碰撞力。每轮以受力最大轮地接触点的世界系坐标和法向估计相对滑移，计算 `v_point = v_wheel + ω_wheel × (p_contact - p_wheel)`，再去除法向分量。只使用有接触样本，这个瞬时指标不代表同一轮全部接触点的滑移。

单轴和双轴命令处在训练末期各轴数值范围内。双轴面和连续变化指令的采样权重另受原训练混合命令机制影响。原源码对楼梯有 80% 的专门直行采样，主要覆盖 0.20–0.60 m/s 的绝对速度，0.05、0.10、0.15、0.80 m/s 的结果应按楼梯低覆盖区看待。

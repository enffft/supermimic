# 基线选择与平地侧移单变量实验

## 选择

以参考项目 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2` 的 Blind V7 第 40,000 轮 PT 为起点。它保留可部署的本体历史，直行、偏航和高台阶的证据比现有 TGI 强。采用作者 MJLab/Warp 作为参考复评入口，原生 MuJoCo 作为部署一致性与跨项目对照。保留公开 PT 和原始仓库，实验代码与报告放在本项目的独立 `experiment/go2w-reference-reproduction` 分支。 [复现报告](reference_reproduction.md) · [差异与证据](comparative_analysis.md)

## 实际实验设计

公开 V7 保存课程在 stage 1，平地纯侧移训练范围为 ±0.40 m/s。候选组只在平地、纯侧移指令模式下按比例缩至 ±0.30 m/s，保留符号与分布形状。对照组保持原采样。采样改动限定在本项目的训练包装器，参考工作区源码未改。优先检查 ±0.10 和 ±0.20 m/s 的全程误差、漂移和启动响应，并检查原有前后直行、偏航和越障是否退化。

原 4,096 环境续训在 MuJoCo Warp 的凸体碰撞内存分配阶段显存不足。两个正式实验都从同一份 V7 PT 派生 2,048 个环境的课程状态，仅等间距抽取 `terrain_state.levels/types`，保留 Actor、WM、两个 Critic、优化器、归一化、控制、课程阶段和计数。原 checkpoint 与派生 checkpoint 哈希记录在数据中。 [派生过程](data/v7_40000_env2048.json)

两组均从相同权重和训练种子 0 开始，H32、Actor batch 2048、WM batch 2048，每轮 4 次 WM 更新，Critic 5×4。计划均为 450 轮，其中前 300 轮重建 Replay 后再更新 Actor，各组新增 921,600 条真实转移。原作者保存格式不含 Replay，续训重新采集。训练目录为本机的 `artifacts/go2w_reference_reproduction/training/v7_2048_continuation_{control,lateral_cap}/`。 [记录和 resolved config](data/local_training.json)

## 结果与决策

两组均完成 450 轮，分别保存了完整的 `model_40450.pt`，各进行 150 次 Actor 更新、1,772 次 WM 更新和 3,000 次 Critic minibatch 更新。采样探针中对照组平地纯侧移最大幅值 0.395 m/s，候选组 0.299 m/s，采样干预已生效。

| 原生 MuJoCo 固定评测 | 对照 | 侧移幅值上限 0.30 m/s |
| --- | ---: | ---: |
| 平地总计 | 50/81 | 51/81 |
| 纯侧移 | 0/24 | 1/24 |
| ±0.20 m/s 侧移目标轴 RMSE | +侧 0.066 / −侧 0.067 m/s | +侧 0.077 / −侧 0.088 m/s |
| 偏航 | 18/18 | 17/18 |
| 耦合 | 5/9 | 6/9 |
| 全部地形 | 104/108 | 104/108 |
| 20 cm 连续上楼 / 下楼 | 各 3/3 | 各 3/3 |

作者 MJLab 路径的追加评测按收尾要求结束于中途。共同完成的 +0.10 m/s 三种初始偏航两组均 3/3。其余 MJLab 指令缺少完整的配对结果。 [原生对照](data/ab_control_native.json) · [原生候选](data/ab_lateral_cap_native.json) · [MJLab 已完成场次](data/ab_mjlab_side.json)

保留公开 V7 为实验基线。候选只增加一个低速通过例，±0.20 m/s 的原生 MuJoCo 侧移误差反而上升，偏航丢掉一个通过例，本次不切换默认模型。进一步实验优先配对验证两套后端在侧移起步、支撑切换时的动作响应，再据此测试低速指令覆盖或物理控制的单变量变化。20 cm 结果持续作为回归门槛。

## 复现

从参考仓库根目录执行，`tool` 指向本项目的 `tools/go2w_reference/train.py`。使用新的输出目录。

```bash
"$py" "$tool" --reference "$ref" --profile "$run/profile.json" \
  --profile-every 25 --lateral-cap 0.30 -- \
  --terrain --terrain-revision 7 --num-envs 2048 --iterations 40450 \
  --buffer-len 512 --wm-batch 2048 --wm-window 8 --wm-updates 4 \
  --imag-batch 2048 --horizon 32 --warmup 300 --critic-epochs 5 \
  --critic-minibatches 4 --compile-imagination --prioritized-replay \
  --command-curriculum --actor-hold-iterations 20000 --lr-decay-iterations 20000 \
  --lr-final-frac 0.2 --seed 0 --log-interval 50 --save-interval 150 \
  --resume "$out/training/v7_40000_env2048.pt" --output "$run"
```

复现对照组时省略 `--lateral-cap 0.30`。共同台阶测评入口为 `tools/go2w_reference/evaluate_common_steps.py`。本机完整模型与原始轨迹保存在实验目录，GitHub 发布源码、轻量实验数据和图表。

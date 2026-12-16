# 验证报告

## 数学和状态更新

CPU 数学验证通过：观测及动作左右镜像连续应用两次恢复原值；左右命令/角速度/重力符号正确；低速 0.01m/s、0.02rad/s 不会落入静止类别；双尺度 Huber 在两个分段点连续可微，误差范围内梯度有限。地形速度倍率、τ/α、无衰减和 zero-command 特例、姿态倍率及 rolling gate 均按配置返回预期值。

人工零速漂移测试从位置 0 开始，每秒注入 0.002m 位移，累计 60s；误差持续增加并在现有限幅处达到 −0.10m，停车参考没有逐帧重建，积分损失仍继续计算。运动→停车、持续停车、停车→运动、方向反转和 Episode reset 状态切换均通过。

## 配置和 Checkpoint 恢复

源 Checkpoint 为 `artifacts/go2w_reference_reproduction/training/structured_precision_joint_20261216T053000_seed0/model_31600.pt`；manifest 中 `logical_actor_iteration=130000`。恢复验证保留 Actor、WM、Critic、Target Critic、三组优化器状态、terrain state 和 `(6,10,4)` curriculum state。Actor 输入/输出和 WM/Critic 维度保持不变；新 12 技能状态从旧 10 技能状态迁移；用相同观测检查的 Actor 输出与源 Checkpoint 完全一致。

## 真实环境与想象 Reward 对齐

固定状态覆盖平地纵移、平地低速侧移、纯旋转、静止、斜坡、低台阶侧移、高台阶前进和平台。真实物理与 WM 想象逐项最大绝对差：线/角速度、upright、轮速、姿态均为 0；运动状态约 `5.59e-9`，累计运动 loss 约 `1.49e-8`。共享 terrain 编码顺序、命令倍率、零速状态切换、dt 缩放和终止 mask。Critic 沿用原状态/value 输入，不增维。

## 训练链路

| 阶段 | 环境 | 有效 Actor 更新 | 结果 |
|---|---:|---:|---|
| Replay / 维度 smoke | 128 | 25 | 通过；无跳过更新；稀疏技能时采样按设计回退 |
| 独立正式规模 smoke | 2048 | 100 | 通过；Actor/WM/Critic 更新；跳过更新 0；非法 reset 0 |

2048 smoke 从 130k 源 Checkpoint 独立恢复，训练范围 local step 31600→32000，Actor optimizer update 25000→25100。H8 WM、H32 imagination、4096 imagination batch、1024 microbatch、queued FP32 均正常。镜像样本占首个 Actor batch 10.35%；权重 0.1 的镜像梯度比例实测 3.18%。最终配置改为 0.2 后预估 6.36%，此权重需要在正式训练日志中复核。

50/50 uniform/adaptive 在 2048 更新中实际记录为 0.5/0.5，回退比例为 0；每技能自适应概率上限 30%。正负技能在短 Actor Replay 样本中均出现，但平地侧移为 205/16、yaw 为 14/216，明显偏斜；环境侧符号采集相对平衡。正式训练应继续检查这项分布，不能仅凭 100 次更新认定采样充分。动态启停在最后 50 步记录 25 次停车事件，其中 10 次位于非平地起伏。

Replay 速度损失探针最大线/角损失 6.06/3.28，均值 0.475/0.270；对应负速度回报比例 1.75%/0.75%。Actor/WM/Critic 最终 loss 为 −8.63/4.88/0.026。价值目标已变化，旧 Critic 的适应性还需要后续观察。

GPU 为 RTX 4070 SUPER。此前阶段约 3371 transitions/s；本次 warmup 约 3272 transitions/s，第一次 H32 编译更新区间约 1110，编译后最后一个 50 步区间约 2108 transitions/s，较旧吞吐低约 37.5%。首次 compiled imagination 更新耗时包含冷编译；短训只有一个编译后测量窗口，所以稳定吞吐仍需长一点运行确认。驱动报告为 12.2，CUDA graph capture 不可用警告出现，但 queued FP32 与训练继续正常。

## 下一阶段命令

正式配置安排从源 130k 状态恢复，warmup 300 步后执行 20k 次有效 Actor 更新；目标 logical Actor iteration 150k。启动前如有另一个 GPU 任务，应等待其完成。命令从仓库根目录运行：

```bash
base=/home/yifeiy/ws_go2_unilab
artifact="$base/artifacts/go2w_reference_reproduction"
run="$artifact/training/omni_precision_joint_20261216_seed0"
"$artifact/venv/bin/python" tools/go2w_reference/train.py \
  --reference "$base/go2w-supermimic-reference" --aligned \
  --config tools/go2w_reference/precision_omnidirectional_training_config.json \
  --profile "$run/profile.json" --profile-every 0 \
  --execution queued --precision fp32 \
  --compile-learning imagination \
  --optimization-config tools/go2w_reference/precision_optimization_config.json \
  --imagination compiled --
```

本轮未启动长程训练；命令所指输出目录尚未创建。短训只验证实现和训练链路，不据此宣称运动死区、复杂地形启停或楼梯越障已经解决。

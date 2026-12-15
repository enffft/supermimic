# Go2W Blind 结构化 WM / Critic 预训练阶段报告

日期：2026-12-15
分支：`experiment/go2w-reference-reproduction`
起始提交：`93b9d1d76039b47887df08fa8d1a6a6bef29eb81`
固定参考源码：`9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`

## 结论

本阶段没有产出可用于联合训练的 Checkpoint。2048 环境 WM 预热只运行到第 8 个环境步；首次 WM 更新尝试中的 4 个更新都因非有限梯度被安全拒绝，成功 WM 更新为 0。按 2048 环境计，这次尝试记录了 16,384 条真实 transition。未启动正式 Critic 预训练；这是按用户最新指示停止的。Actor 未更新。

后续任务重新开启后，已在保留的原始 Batch 上确认了编译梯度故障，并完成 eager 回退的2048环境端到端 smoke：16环境步、36次成功 WM optimizer 更新、0次拒绝、Actor/Critic 更新均为0。该 smoke 的 Actor state 与105k Release逐位一致。正式 WM 预训练即将使用同一2048配置及 eager WM 路径开始；此 smoke 不等于充分预训练或质量验收。

因此，当前不具备正式联合训练条件。不要从这次预热目录恢复训练，也不要把 128 环境 Critic smoke 或 evaluator smoke 当成验收通过。此次没有创建 `release/structured_pretrained/model.pt`，也没有运行正式 Actor 训练。

## 代码审计与修复

| 问题或调整 | 修改位置 | 结果 |
|---|---|---|
| 监督目标 `dv = v_body,next - v_body,current` 是两个不同姿态下的机身坐标分量差；旧积分在当前姿态内直接插值，转弯/倾斜时会与世界位移不一致。 | `tools/go2w_reference/post_training.patch`，目标模块 `go2w_supermimic/core/terrain_world_model.py`，`encode_targets()` / `integrate()`（约 patch 行 1378–1451） | 改为把当前与下一时刻机身速度端点分别旋到世界系后插值，再积分位移。非零 roll/pitch/yaw 和角速度的合成往返测试残差为 0，SO(3) 正交误差约 `1e-7`。这是数值契约测试，不是完整真实轨迹质量验证。 |
| 零角速度处用 `sqrt(norm²)` 再做轴角归一化可能形成不稳定梯度。 | 同一 patch 的 `terrain_world_model.py::_rotate_gravity()`（约 patch 行 1283 起） | 改成小角度稳定 Rodrigues 系数。零旋转、极小旋转以及常规角速度范围的 double 梯度检查均有限且非零；重力模长误差低于 `1e-12`。 |
| 编译的 WM 步骤曾对 rank-1 `ground_base` 使用面向 rank-2 数据的行掩码。 | `tools/go2w_reference/training_acceleration.py:91–119` | 修为共享未掩码的地面高度，并只在需要时对状态/预测目标做行掩码；128 环境 eager/compiled 小型对拍通过。 |
| 高程基准高度及轮几何会在同一预测状态重复查询。 | `post_training.patch` 中 `TerrainField.scan_with_base()/features()/wheel_geometry()` 及 `training_acceleration.py:96–110` | 同一步共享 base-height 和地形特征；预测到新 pose 后仍重新查询，不跨时间步复用失效几何。固定机器人几何张量改为缓存。未改变地形输入维度或动力学语义。 |
| 旧评测主要使用 reset 附近数据，开放环终止样本和困难接触覆盖不足。 | `tools/go2w_reference/evaluate_world_model.py:105` 起，尤其约 285–380 | 改为先运行冻结 Actor 再采集窗口，报告 H1/H8/H32、按场景指标、轴向 MAE/RMSE/bias；碰撞标签有效掩码独立于动力学掩码并保留首次终止转移。8 环境 evaluator smoke 证明路径可运行，但 phase 和碰撞样本覆盖不足。 |
| 非有限更新后诊断曾因尝试把 NaN 写入严格 JSON 而二次崩溃。 | `tools/go2w_reference/wm_diagnostics.py:62–73, 99–105, 217–230` | 改为在检测到拒绝更新时写出有限值安全的失败记录并立即停止。 |
| `torch.compile` 编译整段结构化 WM BPTT 时，真实 Replay Batch 的 atlas 边缘行会在输入状态/位姿反向传播时出现 NaN。 | `tools/go2w_reference/train.py` 编译配置入口；新增 `tools/go2w_reference/diagnose_wm_compile_gradients.py` | 将合法的混合模式开放为 `compile-learning=imagination`：WM loss/BPTT 与 Critic loss 在 eager 执行，H32 imagined step 仍按配置编译。没有 detach、屏蔽梯度或关闭安全检查。原始 Batch 复放及2048环境完整 WM smoke 已通过；准确的 Torch/几何底层算子仍未唯一定位。 |
| 预训练中的 Actor 冻结需要包含恢复后的 Actor 基准、参数、归一化与 optimizer 计数。 | `wm_diagnostics.py:26–50`；`post_training.patch` 中 `core/train.py::improve()` 与计数器（约 patch 行 1643–1749） | 128 环境 Critic smoke 的 Actor 参数逐位相同、Actor optimizer steps 为 0、policy updates 为 0。2048 失败尝试的 Actor optimizer steps 也是 0；由于没有产出 checkpoint，未能进行该次运行的结束态逐位比较。 |

动态轮地 FK 对拍覆盖站姿、前腿抬升、后腿抬升、机身 roll/pitch/yaw 以及台阶边缘五类状态；轮碰撞中心最大差约 `6.1e-10 m`，轮底差小于 `4.2e-8 m`。这是针对所选 MuJoCo 快照的几何对拍，不代表所有随机化几何均已覆盖。保留了现有 281 维地形输入。

奖励与 Critic-only 路径在小型 smoke 中可以执行；Critic smoke 的 40 个 minibatch 更新和 2 次 Target Critic 更新证明了更新路径可到达，但不能证明完整 H32 目标或价值估计质量。没有发现需要引入新奖励、网络结构或左右对称约束的理由。

## WM 训练故障与梯度

训练采用要求的 2048 环境、8 步 WM window、batch/microbatch 2048、每轮 4 次 WM 更新、FP32、queued、`compile_learning=all`；从 `v8_latest_105000/model.pt` 初始化 Actor，SHA-256 为 `9628fdfc80c7a60e221ed6345f6f23b1acaf8e8eb1b89847e483cba281e0d517`。兼容的 128 环境 WM checkpoint 未通过普通 resume 加载；本次按参数级迁移复杂度判断选择重新初始化 WM。

在捕获的真实 Replay batch 上，已复现完整 compiled H8 WM loss 的前向值与 eager 接近（绝对差 `1.53e-5`），但 compiled 反向的16行输入状态/位姿梯度非有限（状态576个值、位姿48个值），并有8个参数张量出现非有限梯度；同一初始模型、同一Batch的 eager 多步 BPTT 梯度全部有限、非零，真实 Adam 更新成功。故障可以归因到当前 Torch Compile 对该组合几何/地形反向链路的兼容问题，但仍**未定位到唯一底层算子**。不使用 detach、`nan_to_num` 或跳过必要 BPTT；通过局部 eager WM 回退规避。

新增的复放证据见 `data/wm_compile_gradient_replay.json`。最终训练模式为 queued + FP32 + `compile-learning=imagination`：World Model 的多步损失及 Critic loss 使用 eager；配置允许的 compiled H32 imagined step 保留。2048 smoke 运行16步、采集32,768条真实 transition，执行36次成功 WM 更新，Actor/Critic/Target Critic 更新和跳过更新均为0，非法 reset 为0；Actor state 与105k Release逐位一致。证据摘要见 `data/wm_execution_mode_smoke.json`。该 smoke 没有验证 H32 compiled Actor 梯度，最终释放 Actor 前仍需完成规定的全尺寸 H32 反传门槛。

本次 4 次更新均被安全检查拒绝，优化器权重和状态未更新；WM optimizer steps=0、Actor=0、Critic=0、Target Critic=0。第 8 环境步时记录约 16,384 条 transition。没有有效 2048 训练 checkpoint，故本候选模型 H1/H8/H32 误差、动作响应、碰撞质量都属于**未测**，不能从训练 Loss 推断。

### evaluator smoke（只验证工具，不是候选模型）

固定 seed 2026、8 环境、每场景 1 个环境、每个窗口 H32；checkpoint 是 `audits/gpu_component_profile_128_fixed/run/model_16.pt`，不是失败的 2048 预热结果。该 debug checkpoint 的开放环汇总如下，数值仅用于显示 evaluator 确实输出分轴指标：

| 地平线 | vx MAE | vy MAE | wz MAE | 平面位置欧氏 MAE | 轮速角速度 MAE（四轮） |
|---|---:|---:|---:|---:|---|
| H1 / 20 ms | 0.00795 m/s | 0.00443 m/s | 0.0215 rad/s | 0.000176 m | 0.30–0.56 rad/s |
| H8 / 160 ms | 0.0524 m/s | 0.0122 m/s | 0.0405 rad/s | 0.00515 m | 0.67–1.56 rad/s |
| H32 / 640 ms | 0.1690 m/s | 0.0351 m/s | 0.1085 rad/s | 0.0588 m | 2.37–5.43 rad/s |

该小样本中 H32 误差明显累积，且每场景仅 4 个窗口。轻触和严重碰撞分类各自均为 0 个正例、1,352 个负例；precision/recall 未定义，BCE 不能证明碰撞头有效。所有八类场景至少有一个关键接触阶段欠覆盖。因此碰撞预测和困难接触质量仍未得到充分验证。完整逐轴、姿态、关节、接触以及覆盖信息见 `data/wm_prediction_comparison.json`。

## 性能

本次停止运行没有稳定训练计时样本（0 个稳定轮次），所以没有可报告的 WM-only 或 WM+Critic 吞吐，也没有“优化前后”有效对比。当前运行峰值 Torch 显存为 allocated `2470 MiB` / reserved `2568 MiB`，但取自短故障运行。历史 V8 完整训练报告约 `4049 transitions/s`、`7055 MiB`；另一个 2048 WM smoke 报告约 `2992 transitions/s`、迭代中位数 `684.5 ms`，仅 4 个稳定样本。工作负载不同，不据此判断本次优化的吞吐回归或提升。

对真实 batch 的隔离 eager CUDA-event profile 为：地形扫描 `0.439 ms`、轮 FK/净空 `0.848 ms`、合并地形特征 `1.114 ms`、target 编码 `0.995 ms`、结构化积分 `1.359 ms`、完整 WM forward `46.63 ms`、backward `60.33 ms`、optimizer step `0.127 ms`。这些子项有重叠，不能相加。已识别的主要成本是完整 WM 前向和反向及每窗重复的结构化 target/integration/terrain 运算；但由于没有 100 轮稳定 profile，不将其外推为全程瓶颈结论。

## Critic、Actor 与联合训练验收

正式 Critic 预训练未启动，故没有 1000 轮价值误差趋势、固定想象起点对比、TD error、explained variance 或 critic readiness 结论。已有 128 环境 Critic-only debug smoke：26 步 / 3,328 条 transition，24 次 WM 更新、40 次 Critic minibatch optimizer 更新、2 次 Target Critic 更新；Actor 逐位未变且更新计数为 0。这个规模仅用于入口和冻结路径检查，adaptive sampler 在该短 smoke 中退回 uniform fallback，未验证其最终技能比例。

| 验收项 | 状态 |
|---|---|
| 新候选 WM 的 H1/H8/H32 | 未测（无有效候选 checkpoint） |
| 新候选碰撞正例/严重碰撞质量 | 未测；另一个 evaluator smoke 的正例为 0 |
| 动作正负扰动响应方向 | 未测 |
| 1000 轮 Critic 预训练 | 按最新用户指示未启动 |
| 正式配置 H32 Actor 梯度试算 | 未测 |
| Actor 是否曾由本次 WM/Critic 更新 | 未更新；失败运行 optimizer 计数为 0，debug Critic smoke 的参数冻结检查通过 |
| 独立完整联合训练 checkpoint | 未生成 |
| 可以正式释放 Actor 联合训练 | **否** |

当前正式联合训练候选命令为**无**：缺少有效 WM 与 Critic checkpoint，先不要启动正式 Actor 训练。完成编译 eager/compiled H8 BPTT 梯度一致性修复，并在固定评测轨迹上重新通过 WM 和碰撞质量门槛后，才能恢复预训练。Actor 学习率 ramp 起点必须从将来实际释放 Actor 的 iteration 开始，不能在 WM、Critic 或 Replay 重建期间递增。

## 产物

- 本阶段计划配置：`tools/go2w_reference/wm_pretraining_config.json`。
- 当前 2048 失败运行的日志、batch、profile 和 resolved config 保留在外部 artifact 目录：`artifacts/go2w_reference_reproduction/training/structured_wm_pretraining_20261215T0953Z/`（不纳入 Git）。
- 聚合机器可读结果见本目录下 `data/wm_pretraining_summary.json`、`data/wm_prediction_comparison.json`、`data/critic_pretraining_summary.json`、`data/pretraining_performance.json`、`data/joint_readiness.json`。
- 没有删除训练日志、评测结果或原始 checkpoint；没有覆盖已有 release checkpoint。没有整理 `release/structured_pretrained/`，因为本次没有合格完整 checkpoint。

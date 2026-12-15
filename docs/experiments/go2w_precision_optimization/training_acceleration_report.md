# Go2W Blind 结构化联合训练吞吐与梯度验收

2026-12-15，RTX 4070 SUPER，queued FP32。所有全量基准从同一结构化预训练 Release 和 seed 0 恢复，在各自目录重建 Replay。配置为 2048 环境、4×H8 WM 更新（每批 2048）、H32 Actor（4096，microbatch 1024）、每轮 20 次 Critic 更新。基准中的权重更新留在实验目录。固定参考源码是 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。

## 吞吐为什么下降

- `93b9d1d` 引入结构化积分、轮地几何与碰撞分类。多步训练增加了逐状态的高度图查询、轮子 FK、姿态旋转和反向计算。此前已实现的同状态高程与扫描复用继续生效。
- `f2c0861` 为规避真实 H8 batch 的非有限梯度回退到 eager WM。原有组合开关同时关闭了 Critic Loss 和 Lambda Returns 编译。Eager WM 每步的动态布尔索引、`any()` 转 Python 条件、状态拷贝和散写增加了同步及 CUDA 调度。前向 loss 接近并不能发现此反向故障。
- 预训练的 2,311 transitions/s 来自冻结 Actor 的 WM+Critic 阶段。完整 H32 解冻试算发现，原 compiled imagination 在三批各 105,168 个 Actor 梯度值上全部非有限。可以执行有效更新的 eager 版本每轮 Actor 耗时约 2.04 s。
- 有梯度的 WM 和 imagination 图使用 Inductor 的 `emulate_precision_casts=True` 保留 eager 舍入。当前 Torch/Triton 组合借此关闭这些图内的浮点乘加融合。在原模型、原归一化统计和历史故障 batch 上，修复前的 576 个 state 与 48 个 pose 非有限梯度值都恢复有限。已确认故障与编译融合有关，尚未将故障归因于单一底层算子。

## 同配置复测

稳态吞吐为完整轮次的真实 transition 数除以总墙钟时间。各基准做完 300 轮 Replay warmup，排除最初两轮学习与首次编译后，保留 117 个完整轮次。阶段中位数来自每 35 轮的低频同步采样，计时边界有重叠。

| 方案 | 真实 transition/s | 每轮中位 ms | WM 每次 ms | Actor 每轮 ms | Critic 阶段 ms | GPU 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|
| Dynamic Eager，Actor/Critic/Lambda Eager | 723 | 2818.8 | 114.0 | 2041.1 | 73.6 | 7,676 |
| Fixed Shape Eager，Actor/Critic/Lambda Compile | 2,187 | 930.2 | 88.3 | 263.8 | 63.9 | 7,382 |
| Fixed Shape Compile，Actor/Critic/Lambda Compile | 3,070 | 660.3 | 17.7 | 276.7 | 64.7 | 7,398 |

固定 Shape Eager 的 WM 中位耗时较动态 Eager 降低约 23%。完整编译较全 Eager 基线吞吐提升约 325%。Dynamic Eager 加独立编译的附加对照在用户要求结束量化后停止，最后保存点验证了 50 次有效 Actor 更新。
GPU 峰值是设备总用量，含桌面进程。额外的回报编译与扫描复用试验已停止，立项的正式版本采用已实测组合。

最终采用固定 Shape 编译 WM、编译 H32 imagination、编译 Critic Loss、编译 Lambda Returns。完整编译基准冷启动首轮 policy 约 40.3 秒，计入启动时间。稳态 imagined throughput 为 196,477 transitions/s，采样 GPU 利用率从 54.4% 升至 73.6%。历史 V8 的 4,049 transitions/s 对应旧动力学与旧奖励，仅作背景对照。

当前完整编译在每次 WM 更新花费约 17.7 ms，前向 8.10 ms、反向 7.68 ms、优化器阶段 0.70 ms。H32 Actor 每轮约 277 ms，每个 1024 样本 microbatch 的 rollout 前向约 33.5 ms、反向 34.2 ms。Critic 阶段约 64.7 ms，含 minibatch 准备。物理环境步进约 245 ms，其中 reward 与 observation 约 14.7 和 1.9 ms。WM Replay 采样约 2.55 ms/次，Actor Replay 采样约 1.91 ms/轮。保留了有效样本清理和 optimizer 非有限梯度检查涉及的同步。当前主要支出为环境步进和 H32 Actor 反向。

## 正确性

- WM 固定 Shape eager 与 compiled 均覆盖原始故障 batch、有效前缀、首次严重终止、全无效窗口和 Atlas 边界。全无效动力学窗口沿用动态正确路径，保留第一次碰撞监督和未参与损失的参数梯度语义。部分终止样本在屏蔽后注入非有限尾部数据，未污染有效梯度。连续两步 Adam 对比通过。用 Release 权重时，compiled WM 最大 loss 差 `2.86e-6`，参数/state/pose 梯度最大相对 L2 分别为 `1.54e-6 / 3.20e-6 / 2.71e-6`，参数更新最大相对 L2 为 `5.55e-6`。
- Critic 使用同 batch、目标、minibatch 索引和已恢复的 Adam moments。Loss 差为 0，参数梯度相对 L2 为 `7.37e-8`，参数更新相对 L2 为 `2.19e-6`。H32 Lambda Returns 分别覆盖连续轨迹、部分提前终止和分级碰撞存活概率。奖励、存活概率和 bootstrap 梯度的最大绝对差为 `7.63e-6`。
- H32 Actor 在三批真实 Replay 起点上做了无 optimizer.step 的 4096/1024 梯度试算。每批全部 105,168 个梯度有限且非零。梯度范数约 7.67–10.54，绝对最大梯度约 0.75–1.09，超过 0.1 元素阈值的原始梯度比例约 0.60–0.87%。与相同 1024 microbatch eager 比较，最大梯度相对 L2 为 0.40%，最小方向余弦为 0.999993。独立 512 microbatch 累计复核的最大梯度相对 L2 为 0.43%，loss 差小于 `1.5e-6`。两条 eager 参考采用相同 Replay 抽样和噪声。
- 两个 Release 的 SHA-256 与记录一致。105k Actor 和结构化 Release 的全部 Actor 参数及归一化 state 逐位一致。通过 learner 实际加载路径复核，WM、Critic、Target Critic、所有 normalizer、三个 optimizer、RNG、自适应采样、课程和地形状态都与结构化 Release 一致。
- 120 轮隔离联训完成 120 次 Actor 更新、2,400 次 Critic 更新、120 次 Target Critic 更新。全程 1,652 次 WM 更新，其中 480 次发生在 Actor 解冻后。跳过更新和无效环境重置均为 0。另对比了基准末尾 checkpoint，四个网络均为有限值且参数实际发生更新。100 次 Actor 更新处学习率为 `3e-6`。自适应模块照常采样，没有回退到全均匀采样。

## 动作响应与碰撞

扩展诊断包含两向纵移、两向侧移、两向旋转与不同台阶接触状态。32 步持续脉冲下，前进、后退主轴符号分别为 12/12、12/12，yaw 为 21/24。台阶主轴符号为 10/12。侧移在 H8 的主轴符号为 16/23，但响应中位幅值仅约真实值的 4%。H32 侧移接近零，主轴符号为 12/24。H1 测得多类脉冲短时方向误差，尤其侧移和轮驱动起步。长时纵向和转向方向保留，侧移与短时响应仍需关注。

修正了旧评测中按时间展开的碰撞 logits 与标签重排错位。独立 512 和 1024 环境困难工况有 26 和 50 个真实严重碰撞正例。在 1024 环境中，严重碰撞 AUROC 为 0.706，正例平均概率 0.000665，负例平均概率 0.000177，0.5 分类阈值下召回 0/50。训练使用连续碰撞概率，现有头保留有限排序信号，绝对概率仍明显低估。正式保留原预训练 Release、现有监督和 10N/60N 物理判定。

机器可读数据见 [性能对照](data/acceleration_comparison.json)、[梯度与初始化复核](data/gradient_equivalence_validation.json) 和 [联合训练验收](data/joint_readiness.json)。

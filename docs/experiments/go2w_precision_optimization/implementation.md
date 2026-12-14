# 实现记录

## 范围和基线

- 项目分支：`experiment/go2w-reference-reproduction`
- 开发基点：`970871fe3f461ba3ad27ecea413985aa7df690fd`
- 固定参考源码：`9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`
- 基线权重：`model_60000.pt`，SHA-256 为 `f022f648f436b02232adfb76844df09096470c275e7535fa23d309284f802769`
- 新配置仅在显式指定 `--optimization-config tools/go2w_reference/precision_optimization_config.json` 时应用；V7 默认配置和参考源码 clone 不被改写。

训练适配由 [post_training.patch](../../../tools/go2w_reference/post_training.patch) 实现，且只在 aligned + queued 路径中应用。它在对齐、梯度累积和现有加速 patch 之后加载。参考 clone 只读使用固定 commit archive。

## 奖励与状态

- 保留 V7 粗尺度线速度与角速度跟踪项。新增精细线速度/角速度项，默认 sigma 分别为 `0.05 m/s`、`0.10 rad/s`，权重均为 `0.5`。
- 精细项将连续的局部高程起伏/坡度门控与地形类别系数组合：平地 `1.0`，楼梯和平台 `0.05`，斜坡 `0.35`，粗糙地形 `0.20`。这会在坡坎边缘随扫描变化连续衰减，也会抑制平坦高台上的精细 shaping。
- 平地纯前后向轮速项默认 sigma `0.03 m/s`、权重 `0.3`。它使用仿真/WM 的实际轮速、四轮接触概率、机身纵向跟踪门控、局部高程门控和纯直行命令门控；还要求地形类别为平地。轮速符号使用已保存的 `vx=+0.30 m/s` 原始评测轨迹校准，四轮均为 `+1`，详见 [baseline_wheel_audit.json](data/baseline_wheel_audit.json)。
- 累计误差维护二维平面位置和航向误差。状态按实际机身航向表示，目标位移按参考航向（实际航向加航向误差）更新，实际位姿增量与目标增量在统一世界平面计算，再变换到新的实际机身航向。误差状态使用 `tau=1 s` 遗忘并限幅到 `±0.10 m / ±0.20 rad`；损失使用限幅前的归一化 Smooth L1，权重 `0.3`，使超限时仍保留梯度。
- 零速命令会在当前动作和 Critic 输入之前清零状态。检测到线速度方向反转时清除平面误差；角速度反转时清除航向误差。Episode 终止、超时和异常恢复会清零状态，Replay 保存各训练窗口起始误差。该状态不进入 Actor；它扩展 Critic 输入 3 维。迁移 V7 Critic 时复制旧输入权重、将新增列置零、归一化均值置零/方差置一；Critic 优化器重新初始化，Actor 和 WM 参数、归一化及优化器状态继承，WM 继续训练。
- Rolling Gate 释放尺度为侧移 `0.05 m/s`、偏航 `0.10 rad/s`，仍保留轮抬高、腿部动作、力矩及安全代价。`obstacle_progress` 对有效非零平移连续生效，以机身速度投影归一化并截断，不奖励轮子空转或超速；零平移不激活。

算法开关在 `precision_optimization_config.json` 中：每项新增 reward 有独立 `enabled`；Rolling Gate、普通地形低速采样、障碍低速采样、扩展楼梯、扩展平台、低速超时和低速障碍推进各有独立开关。

## 命令与课程

- 固定 Stage 1，关闭自动命令阶段晋级：`vx [-0.5,1.0] m/s`、`vy [-0.4,0.4] m/s`、`wz [-1,1] rad/s`。
- 普通非静止命令中 30% 进入低速分支。非零纵向、侧移、偏航幅值分别直接从 `[0.01,0.15]`、`[0.05,0.15]`、`[0.02,0.20]` 采样；正负符号均衡。全范围分支同样排除对应死区，不通过 clip 堆积到边界。
- 楼梯/平台原 80% 专门直行样本拆为 40% 低速 `[0.05,0.20]`、40% 常速 `[0.20,0.60]`、20% 原一般命令。低速样本一半从 `0.05/0.10/0.15/0.20 m/s` 锚点采样，另一半连续采样。常速负向样本根据 Stage 1 的 `vx` 下界生成，避免 `-0.5` 边界裁剪堆积。
- V8 新增楼梯 `22/25 cm` 和平台 `25/30/35/40 cm`。原 Level 0–5 的楼梯、平台、粗糙地面高度及斜坡几何/坡度定义保持不变。10 行 Atlas 中楼梯各自最多到 Level 7，平台到 Level 9，粗糙地面和斜坡到 Level 5，平地固定 Level 0。V6 实验性 `wheel_obstacle_clearance` 不启用。
- 平台通过判据记录全轮同时位于平台面且机身越过平台高度，再要求机身通过课程末端且不跌倒；上/下楼仍使用原严格高度、姿态和轮地接触判据，并且只对纯纵向 traversal 记成功。非轮碰撞继续按 V7 termination 处理。
- 特殊课程按每个环境的 `max(35, 2D/|vx| + 5)` 秒终止，默认 `D=5.4 m`，例如 `0.05 m/s` 为 `221 s`、`0.10 m/s` 为 `113 s`、`0.20 m/s` 为 `59 s`、`0.50 m/s` 为 `35 s`。普通地形仍为 35 秒。课程采样统计写入训练 `metrics.jsonl`。

## 后训练配置

[precision_post_training_config.json](../../../tools/go2w_reference/precision_post_training_config.json) 设定从全局 step 60000 续训至 80000，保存间隔 1000，Replay 重新采集/预热 300 轮；保持 `2048 envs`、`WM 2048 × 4`、`Actor effective batch 4096 / micro 1024 / H32`、`Critic 5 × 4`。使用 queued、FP32、compile-learning all。学习率为 `1e-4`，Actor scale `0.3`，从 step 60000 开始做 1000 轮预热并在新增 20000 轮内衰减。

这些数值尚未经过学习稳定性、GPU 负载或能力评测验证；仅是待用户后续启动的独立实验配置。

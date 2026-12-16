# 开发报告

## 范围与保持不变的部分

从固定参考源码 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2` 构建训练材料，叠加本仓库对齐、训练元数据、执行模式和本轮优化补丁。网络尺寸没有改变：Actor 为 245→256→128→64→16，包含 5 帧原始本体历史；12 个腿部关节位置动作加 4 个轮速动作。World Model 为 358→512→512→512，保留结构化动力学积分、H8 训练窗口和 H32 想象；Critic 为 340→256→128→64→1。控制频率保持 50Hz。

没有增加 Actor 观测、递归网络、技能网络、步态网络或额外训练目标网络。镜像损失直接作用于同一个 Actor 的确定性输出。

## 代码改动

- `tools/go2w_reference/post_training.patch`：新增共享 `precision_optimization` 数学模块；接入物理环境及 WM 想象奖励、状态和命令处理；配置地形相关速度/姿态倍率、rolling gate、课程任务、动态启停和 Replay 技能采样。
- `tools/go2w_reference/training_accumulation.py`：在 Actor microbatch 累积中加入原始观测镜像损失。对有效样本全局计数后归一化，诊断首个 Actor 更新的原始/加权镜像梯度。
- `tools/go2w_reference/precision_optimization_config.json`：固定本轮奖励、地形、积分、命令和自适应采样参数。镜像权重根据 smoke 实测单次调整为 0.2。
- `tools/go2w_reference/precision_omnidirectional_training_config.json`：写明下一阶段从 130k 完整 Checkpoint 恢复、预热 300 步后训练 20k 次 Actor 更新的配置。
- 新增 `docs/experiments/go2w_omnidirectional_precision/` 的报告、曲线和 JSON 验证摘要。

原训练加速链路继续由现有 `training_acceleration.py` 和 `execution_modes.patch` 提供：queued FP32、compiled imagination、固定 Replay/WM 形状、microbatch、非有限梯度处理等保持启用。没有改写 World Model 预训练流程。

## Checkpoint 状态迁移

从 `model_31600.pt` 恢复时，Actor/归一化统计、WM/归一化统计、Critic、Target Critic、优化器及地形/课程状态均保留。新采样器将旧 10 类状态扩为 12 类，并把旧侧移、旋转状态复制给各自正负方向类别；其它技能状态按对应索引迁移。Actor 输入/输出和 WM/Critic 维度不变。CPU 恢复验证中 Actor 输出与源 Checkpoint 相同，优化器状态可加载。Replay 按既有行为在 warmup 中重建。

## 课程与采样

- 低难度斜坡按真实坡角 8° 分段；台阶/平台按实际高度 8cm、16cm 分层。命令比例依复杂度从 40/20/20/20 逐步改为 60/15/15/10、80/5/5/10 和 90/0/0/10。
- 平地极低速范围为 vx 0.01–0.15m/s、vy 0.02–0.15m/s、wz 0.02–0.20rad/s，低速总采样比例维持 30%。复杂地形低等级侧移、旋转使用较大命令幅度。
- 动态启停占选定粗糙地形、斜坡和低台阶任务的 20%，移动和停车时间均为 2–5s。课程成功率只使用带纵向穿越标记的 Episode。
- Replay 自适应采样由 70/30 调为 50/50；静止只用 `1e-6` 全命令零速容差；侧移和 yaw 分正、负技能。保留 EMA、best、deficit/forgetting、priority clamp、30% 自适应单技能上限及有效样本回退。

## 运行产物

GPU smoke 目录在仓库外的 artifact 路径。模型、profile 和逐步日志未加入 Git。

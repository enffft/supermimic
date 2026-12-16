# Go2W 复杂地形精确全向运动优化

本轮沿既定主线开展：在不改变 Actor、World Model、Critic 结构和输入输出契约的前提下，优化平地精确全向运动、复杂地形启停和连续越障的训练目标、物理约束与任务分布。

## 交付

- [开发报告](development_report.md)：代码改动和状态迁移。
- [奖励设计](reward_design.md)：双尺度速度损失、地形倍率、积分、姿态和滚动门控。
- [验证报告](validation_report.md)：数学测试、Checkpoint 恢复、真实/想象对齐及 GPU smoke。
- [训练配置](../../../tools/go2w_reference/precision_optimization_config.json)：本轮优化参数。
- [下一阶段训练配置](../../../tools/go2w_reference/precision_omnidirectional_training_config.json)：从 130k 完整状态启动的建议配置。

## 主要结论

- Actor 输入仍为 245 维、5 帧历史，输出仍为 16 维；World Model 输入仍为 358 维、H8 训练窗口，想象时域 H32。
- 共享真实环境与 World Model 的双尺度 Huber 速度损失；零命令时积分状态不再每帧清零。
- 加入纯侧移/纯旋转、仅平地、确定性 Actor 的镜像约束。短训权重 0.1 的镜像梯度比例为 3.18%；最终配置单次调整为 0.2，按同批未加权梯度线性估算为 6.36%，没有为此另跑一次优化更新。
- 2048 环境完成 100 次 Actor 更新，Actor、WM、Critic 均更新，未跳过更新。编译完成后的最后 50 步约 2.1k transitions/s，低于上一阶段约 3.37k；首次 H32 编译区间显著变慢。
- 这些短训只验证实现和训练链路，不证明运动精度、启停或楼梯能力已经解决。

数据文件和曲线位于 `data/` 与 `figures/`。

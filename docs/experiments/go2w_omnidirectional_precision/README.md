# Go2W 复杂地形精确全向运动优化

本轮围绕平地及粗糙地形的精确全向运动、复杂地形稳定启停和连续越障，修改训练损失、轮腿约束、课程采样及 Replay 技能采样。Actor、World Model、Critic 的网络结构与输入输出契约保持不变。

## 交付

- [开发报告](development_report.md)：改动范围、修复审计项及 130k 状态迁移。
- [奖励设计](reward_design.md)：双尺度 Huber、地形倍率、SE(2)误差、Rolling Gate 和姿态约束。
- [验证报告](validation_report.md)：数学与状态验证、真实/想象奖励对齐、2048 环境 GPU 短训。
- [150k续训准备与最终验收](final_training_readiness.md)：16cm任务分布、物理启停时序、镜像FK和24项训练准备检查。
- [训练配置](../../../tools/go2w_reference/precision_optimization_config.json)：本轮优化参数。
- [下一阶段训练配置](../../../tools/go2w_reference/precision_omnidirectional_training_config.json)：从 130k 完整 Checkpoint 启动的 20k Actor 更新建议配置。

## 本轮结果

- 双尺度 Huber 替换原四项速度跟踪奖励；零速期间 SE(2) 累计误差继续积分并保持既有状态限幅。
- 平地纯侧移/纯旋转使用原始观测镜像约束。最终权重 0.2 在短训实测的镜像梯度范数为基础 Actor 梯度的 4.99%，有效镜像样本占 13.55%。
- 地形命令分层、低等级障碍进入前缀和动态启停均在真实环境中获得覆盖；12 类 Replay 技能实际按 50/50 Uniform/Adaptive 采样。
- 2048 环境独立短训从逻辑 130000 到 130140，Actor 更新 140 次；fixed-shape WM、H32 imagination、Critic Loss、Lambda Returns 均确认走编译路径，FP32 queued。未观察到跳过或被拒绝的更新。
- 稳态吞吐均值为 3214 transitions/s，对比上一阶段约 3371 transitions/s 低约 4.7%。短训只验证实现和训练链路，不证明运动问题已经解决。

短训摘要、命令分布、地形接触和数学检查均记录在 `data/`；奖励与梯度曲线位于 `figures/`。模型及运行日志保存在仓库外的 artifacts 路径。

## 最终续训准备

本轮将12–16cm障碍全向命令与动态启停纳入课程，详细物理接触覆盖、部分覆盖限制、积分时序trace及130k→150k启动配置见[最终准备报告](final_training_readiness.md)。正式长训尚未启动。

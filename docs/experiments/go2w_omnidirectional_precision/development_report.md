# 开发报告

## 范围与结构

以固定参考源码 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2` 为基础。Actor 保持 245 维、5 帧历史输入，隐藏层 256/128/64，16 维输出（12 个腿部关节位置动作、4 个轮速动作）；World Model 保持 358 维输入、512/512/512 隐藏层、结构化动力学积分、H8 训练窗口；Critic 保持 256/128/64；控制频率 50Hz，Actor 想象 H32。

没有加入新 Actor 观测、递归网络、技能/步态网络、判别器、前馈轮速动作或 World Model 预训练目标。镜像损失只作用于原 Actor。

## 代码改动

- `tools/go2w_reference/post_training.patch` 统一包含本轮奖励、运动误差、观测/动作镜像、任务采样、课程统计、接触指标及 Replay 技能适配代码；移除了重复叠加的旧分层补丁。
- `tools/go2w_reference/training_accumulation.py` 在 Actor microbatch 中使用真实 Replay 起点的原始观测，按有效样本总数正确归一化镜像 Loss，并在首个有效更新记录基础与加权镜像梯度。
- `tools/go2w_reference/training_acceleration.py` 保留 FP32 queued、fixed-shape WM、compiled imagination、Critic Loss、Lambda Returns、microbatch 与非有限梯度检查；修正执行模式配置，使完整训练路径实际启用这些编译阶段。
- `tools/go2w_reference/reference_source.py`、`train.py` 维护固定上游对齐与补丁指纹；`precision_optimization_config.json` 和 `precision_omnidirectional_training_config.json` 分别固定优化参数与下一阶段运行参数。

奖励主体抽到共享纯函数，由物理环境和 WM 想象过程复用。Replay 计数保持整数，低候选技能门槛设为 16；稀疏类别回退逻辑继续保留。

## 130k Checkpoint 恢复

源文件为 `artifacts/go2w_reference_reproduction/training/structured_precision_joint_20261216T053000_seed0/model_31600.pt`；manifest 的 `logical_actor_iteration` 为 130000。Actor/归一化统计、WM/归一化统计、Critic、Target Critic、优化器及地形/课程状态均保留。Actor 输入输出和 Critic/WM 维度未变化；同观测下，更新前 Actor 输出与源 Checkpoint 相同。

采样器从 10 类扩为 12 类：旧侧移和旋转 EMA/best 状态分别复制到正、负方向；其它类别按索引映射，课程状态保持。Replay 按既有流程在 300 步 warmup 中重建。CPU 加载检查及 2048 环境独立短训均通过。

## 任务分布与审计修正

- 坡度等级按真实坡角分层，低坡上限 8°；阶梯/平台按 8cm 与 16cm 的实际高度分层。39 个实际地形等级组合均核对过生成配置。
- 普通地形任务比例为纵向/侧移/旋转/混合 40/20/20/20；低、高难度斜坡和障碍依次使用 60/15/15/10、80/5/5/10、90/0/0/10。普通混合命令保留完整 vx/vy/wz 范围；只对低等级复杂地形的小幅修正分量限幅。
- 平地低速命令改为 vx 0.01–0.15m/s、vy 0.02–0.15m/s、wz 0.02–0.20rad/s，总低速任务比例保持 30%。正负方向均采样。
- 低等级台阶/平台全向任务先以 0.4m/s 纵向运行 4 秒进入真实障碍接触区，再恢复侧移/旋转任务命令。短训记录 37 次开始、37 次完成；接触覆盖数据在 `data/complex_contact_coverage.json`。
- 约 20% 被选中的碎石、斜坡和低等级台阶任务执行 2–5 秒运动、2–5 秒停车及重新启动。182 次停车事件中，92 次处在非平地起伏区域。
- 修正了 Replay 候选技能计数的浮点/整数类型冲突；另修正混合命令范围被低等级复杂地形限幅覆盖的问题。此类问题由端到端采样和训练短训暴露，已纳入统一补丁及回归数据。
- 越障课程成功率、timeout 和 obstacle progress 只对带纵向穿越标记的任务统计；侧移、旋转、静止及启停任务不作为楼梯穿越失败。

## 运行产物

配置与文档提交在当前实验分支。Checkpoint、profile 和原始训练日志保存在仓库外的 artifacts 目录；Git 不包含模型二进制或大体积日志。

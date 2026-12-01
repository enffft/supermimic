# M1 开发上下文

## 当前工作线

- 开发分支为 `feat/sugarv2-m1-student`。UniLab CPU MuJoCo 用于抓球教师和学生采样，CUDA 用于常规训练更新。教师保留 PPO 与 SuperMimic 两个入口。旧 mjlab 的 G1、Go2 和 M1 独立 WBC 用于历史结果复现。 [训练命令](TRAINING.md)
- 当前任务将四球场景拆成单球操作片段。按原始场景划分训练、验证与测试，同一场景的球保持在同一划分。教师使用未来参考和电机参考，学生使用仿真物体状态及上一动作。22 个轮腿及机械臂控制量加一个夹爪开度构成策略动作，双指共享开度。 [任务与评测](M1_SUGAR_EVALUATION.md)
- 以纯物理固定回放衡量抓起、持球运输、合法释放和稳定落框。辅助约束可用于 PPO 教师训练，应按场景说明引用辅助成绩。 [训练报告](M1_UNILAB_TRAINING_REPORT.md) · [教师纯物理复测](M1_UNILAB_TEACHER_EVALUATION.md)

## 2026-12-01

- 合并独立 UniLab 报告分支，原报告和原始数据保留。旧方案、审计及 G1/Go2 复现入口集中至历史目录。 [报告](M1_UNILAB_TRAINING_REPORT.md) · [原始数据](results/m1_unilab_training.json) · [历史资料](archive/README.md)
- 用同一纯物理 MJCF，在 8 个 UniLab CPU 环境和 CUDA 学习器上分别验证 PPO 和 SuperMimic 更新，确认两者的 actor 权重均有变化。SuperMimic 完成了世界模型拟合和 BPTT，再从新检查点续训 77 次更新，确认采样和旧批次的世界模型更新可以重叠。也验证了旧辅助 PPO 检查点续训、两种算法教师到学生的蒸馏及固定评测。正式的两算法等预算对照仍待完成。
- 历史 UniLab PPO 辅助续训在 40 分钟采集 65,011,712 个 transitions。此前报告中的纯物理落框仍是未解决问题。后续对照需使用同一纯物理场景、种子、参考划分和固定评测，记录实际墙钟和样本量。 [40 分钟续训原始报告](M1_UNILAB_TEACHER_EVALUATION.md)

新增工作在此按日期记录结论、运行条件和仍待验证的事项。长报告单独放在 `docs/`，在 [索引](README.md) 中链接。

# V8 后训练报告

## 训练完成

2026-12-15 05:00 按计划从 V8 model_61000 续训，11:10:37 在保存点退出。新增 44000 轮，最终全局 step 105000；时间预算 21600 秒，训练器按既有语义在预算后的首个 5000 全局步保存点停止，墙钟约 6:10:37。保存点为 65000、70000、75000、80000、85000、90000、95000、100000、105000。

- 2048 环境；Actor effective batch 4096 / micro 1024 / H32；WM 2048 / micro 2048 / 4 updates；Critic 5×4。
- queued、FP32、compile-learning all；Actor Replay 预热 300 轮。
- 实际 optimizer steps：WM 175972、Actor 43700、Critic 874000；跳过更新 0。
- 29 次无效环境恢复记录；训练日志未见 CUDA/Warp 异常或 traceback。fall 是累计 episode 终止事件计数，不能解释为独立机器人失败率。
- 61000→105000 新增真实交互 90,112,000 transitions。

模型：/home/yifeiy/ws_go2_unilab/artifacts/go2w_reference_reproduction/training/precision_optimization_scheduled_20261215-050000_seed0/model_105000.pt
SHA-256：9628fdfc80c7a60e221ed6345f6f23b1acaf8e8eb1b89847e483cba281e0d517。模型及原始日志不入 Git。

## 性能与资源

稳态 43697 个 iteration 样本，中位每轮 505.79 ms：4049.1 真实 transitions/s、259142.7 imagined transitions/s、均值 1.974 iterations/s。相比本机既有 4251.1 transitions/s 对照低约 4.8%，本次没有获得吞吐提升。驱动 535.230.02 / CUDA 12.2，物理 CUDA Graph 未启用。

峰值：整卡显存 7055 MiB；Torch allocated/reserved 3328/3404 MiB；Warp pool 2791 MiB；进程非 Torch GPU 3058 MiB；RSS 2842 MiB。稳态 GPU 利用率 78.6%，CPU 99.4%。

## 命令采样与训练信号

低速命令占实际环境步：vx 38.90%、vy 12.34%、wz 7.75%；想象起始样本分别为 38.91%、12.34%、7.75%；零命令约 11.06%。低速样本加权 MAE 为 vx 0.0831 m/s、vy 0.0708 m/s、wz 0.1411 rad/s。

WM loss 中位数 0.3033，末值 0.2797；Actor/Critic 末值 -9.5659 / 0.00780。训练末轮累计运动误差加权项约 -0.269，原粗尺度线/角速度项约 1.838 / 1.887；轮速奖励末值极小（约 1.65e-6），说明该项实际触发频率或有效贡献仍需复查。课程最高观测到楼梯 Level 7（25 cm）、平台 Level 7（30 cm）；Level 8/9（35/40 cm）没有达到，最高等级上的环境数量较少，不代表已证明对应能力。

机器可读配置、资源、更新计数、采样统计及原始文件 SHA 见 [scheduled_training_summary.json](data/scheduled_training_summary.json)。完整 metrics/profile/log 留在 JSON 记录的本机路径。

## 复测结论

单种子固定工况 9/9 通过；低速配对 10/14 对比基线 7/14。正负方向指标不一致，见 [evaluation_report.md](evaluation_report.md)。单种子只用于快速诊断，不提供置信区间，也不足以证明长期鲁棒性。

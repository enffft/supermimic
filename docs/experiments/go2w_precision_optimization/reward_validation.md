# V8 奖励与课程 GPU 验收

## 环境和方法

在参考训练 venv 中使用 CUDA:0 建立 8 环境真实 MJLab/Warp 仿真，control dt 0.02 s、physics dt 0.005 s。执行 reset 与控制步，再对同一状态/动作计算真实 Manager 与 World Model 想象奖励的新增项。另以固定张量检查符号单调性、terrain 门控、课程几何和时间预算。环境及源码版本记录于 data/post_training_validation.json。

## 奖励符号与真实/想象对拍

累计误差 Manager 权重为 -0.3。固定其余条件，误差为 0.2 m 时未加权 Huber 损失 0.0032、加权奖励 -0.00096；误差为 0.4 m 时损失 0.0128、加权奖励 -0.00384。因此误差增大时奖励严格下降。

新增奖励真实环境与想象环境的加权 rate 最大绝对差：fine linear 7.35e-19、fine angular 2.75e-5、wheel velocity 0、accumulated motion 1.48e-7。检查了状态/奖励有限性，采样 keys 含 course；非平地 wheel gate 为零，理想平地 wheel reward 为 1。差异最大的角速度精细项约 2.8e-5，作为 GPU 算子顺序/浮点差异保留记录。

本项是控制步上的奖励数值对拍；累计误差状态变换、坐标系和控制 dt 来自同一实现路径。它不等价于整段 H32 逐时刻 reward/gradient 的 eager 对拍，也不证明长期学习收益。

## 课程和低速超时

GPU 环境检查未终止且状态有限。低速越障预算：楼梯 0.05 m/s 为 221 s，下楼 0.10 m/s 为 113 s，平台 0.20 m/s 为 59 s；普通平地 0.05 m/s 仍为 35 s。V8 生成器实测楼梯 Level 7 单级 0.25 m、总升高 1.25 m；平台 Level 9 顶面 0.40 m。短训课程实际最高达到 Level 6；不能据此声称训练已验证通过 25 cm 楼梯或 40 cm 平台。

## 迁移及续训

V7→V8 GPU 加载：原 Critic 输入宽度 337；新增三列为零；Actor/WM optimizer 状态载入，Critic optimizer 全新；旧课程等级最大 5 保留，新增课程统计重置。V8 61000→V8 GPU 恢复：三个 optimizer 状态均载入，课程统计形状 [6,10,4] 且逐元素相同，命令阶段为 1，地形等级状态恢复至最大 6。

## 全尺寸梯度与微批更新

固定 Replay CUDA 对拍记录（[WM 2048×H8](../go2w_reference_reproduction/data/acceleration_debug_full_wm.json)、[Actor 4096/1024×H32](../go2w_reference_reproduction/data/acceleration_debug_full_actor.json)）通过 FP32 门限；梯度对照使用公开 V7 40000 checkpoint，60000 checkpoint 则用于本次迁移和实际后训练。WM 连续 40 次更新的最大梯度相对 L2 为 7.57e-5，最小余弦相似度 0.9999999979；每次比较覆盖一次 Adam 更新。Actor 原始/裁剪后梯度相对 L2 分别为 4.85e-5/4.86e-5，余弦均大于 0.99999999；TD(λ) target 相对 L2 为 3.01e-7。一次固定训练轮对比的更新计数为 WM 1、Actor 1、Critic 20、Target Critic 1，4,096 有效 Actor Batch 以 1,024 微批累积。

Critic 完成 20 次更新且 TD target 一致；Critic 最终参数相对 L2 为 1.08e-4，参数更新增量相对误差为 8.58e-3（小更新量上的相对值）。Target Critic 最终参数相对 L2 为 2.16e-6。训练更新和微批路径通过；Critic 更新增量的相对差异保留记录，不将其表述为逐元素完全相同。上述差分检查使用固定 Replay 与 V7 公开 checkpoint，另有本次 V7→V8 的迁移和 1000 轮实际更新验证。

## 限制

上述验证覆盖实际 GPU 环境运行、奖励逐项对拍、短训中的 H32 Actor/WM/Critic 更新和 V8 checkpoint 恢复。没有在固定 Replay 上对照 eager 与 compiled 的 H32 全梯度余弦/相对误差，也没有做 25 cm 楼梯或 40 cm 平台策略能力宣称。长期能力结论需完成余下训练和配对评测。

# 因果参考相位与共享运动回报

## 参考条件与回报

真实物理历史仍由 `PhysicalPhaseWindows` 按连续块匹配，同参考片段内允许有限纠偏。计数到可用的完整块才更新相位提示，物理 episode reset 清除提示。Replay 提示对应第一帧后继状态。想象 rollout 用这个提示反推当前相位，并在恒速段逐步推进。在周期边界回卷到同一参考周期。启停、零速和缺少合法相位提示时，沿原命令包络取未移相的参考帧。这个回报只依赖当前参考游标与当前、上一帧物理状态。训练侧 Critic 追加轮腿目标、相位正余弦及一个周期有效标记，Actor 继续接收原本的本体历史、Estimator 和速度命令。[因果目标实现](../../../tools/go2w_reference/phase_invariant_tracking.py) · [旧相位与回报分析](../go2w_had_reference_tracking/reward_objective_analysis.md)

令 `c_motion,t` 为腿位置、腿变化量和有效轮速的加权代价，沿用 `0.25 / 0.15 / 0.05` 和旧归一化尺度。每步轮腿奖励为 `−dt · c_motion,t`。腿变化量同时使用该步和上一步的状态及对应参考。第一步可以使用真实 Replay 的前驱误差，因此比旧 H32 损失多一个合法的变化量样本。去掉这个前驱、固定相位及有效帧后，加权逐步代价与旧窗口归约一致。滚动遇到同周期相位回卷，启停以参考包络进行区分。提前失败后无效的想象行会从因果 Critic 拟合中屏蔽。[逐步代价](../../../tools/go2w_reference/phase_invariant_tracking.py) · [折扣、掩码与 TD 目标](../../../tools/go2w_reference/had_gradient.patch)

| 配置 | Actor 即时目标 | Critic 回报 | 相位来源 |
| --- | --- | --- | --- |
| `window` | 机身、安全和原 H32 轮腿损失 | 机身与安全 | 当前 H32 预测匹配 |
| `causal_body` | 机身、安全和逐步轮腿代价 | 机身与安全 | 历史提示及递推 |
| `causal_shared` | 机身、安全和逐步轮腿代价 | 机身、轮腿与安全 | 历史提示及递推 |

两个因果配置即时目标一致，轮腿代价对 Actor 都只计一次。`causal_shared` 将这项逐步代价交给 Critic 的 TD(λ)；`causal_body` 保留机身、安全回报作为对照。`window` 可用于单独检查相位匹配方式改变的影响。合成测试固定对齐和末端价值，检查两个因果配置的 Actor 即时损失相同，共享 Critic 的回报等于 Actor 的折扣和，并检查两组的终止屏蔽一致。[回归测试](../../../tools/go2w_reference/test_reference_tracking.py)

## Critic 初始化与预热

两组从原始 `model_21673.pt` 出发。原输入列及归一化统计迁入扩展网络，23 列新输入权重初始化为零，Target Critic 和在线 Critic 从同一份迁移值初始化。扩展 Critic 使用新 Adam，Actor Adam 从同一原始 checkpoint 恢复。预热期间冻结 Actor 参数和其运行归一化，Critic 的逐步 TD 拟合保留独立的批内留出样本，记录拟合前后 MSE、价值均值与 TD 目标均值。留出 TD 仍依赖目标网络的 bootstrap，原版物理上的长期回报校准属于正式训练前的后续验证。[迁移和预热](../../../tools/go2w_reference/had_gradient.patch)

工程入口支持零更新的 GPU 前后向验证。实际 Critic 预热和共享回报训练由 Phase A 验收条件决定，状态和命令见[训练报告](training_results.md)。

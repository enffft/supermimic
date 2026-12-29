# H32 前向与分段 BPTT

`--had-bptt-segment 4|8|16|32` 控制反向传播的时间范围。参考匹配和物理前向均为 H32，窗口只选一次参考起点，仍在第 32 步取 Critic bootstrap。`32` 走无分段边界的原计算路径。[HAD rollout](../../../tools/go2w_reference/had_training.py) · [训练接入](../../../tools/go2w_reference/had_gradient.patch)

每个分段边界保留求解器 warmstart、仿真时间和外力的前向值，将 `qpos`、`qvel`、canonical state、上一动作、Actor 历史、机身位姿、地形扫描、Estimator recurrent、累计运动误差和 Reference SE(2) error 从上一段计算图中分离。折扣、存活门控、参考索引和有效帧沿用同一窗口。边界后的 Actor 重新计算动作，仍能向共享参数贡献梯度。[分段实现](../../../tools/go2w_reference/had_training.py)

还有一条绕开物理状态的梯度路径。关节运动损失以相邻帧姿态误差作差，因此边界处的当前帧会直接向上一段最后一帧传梯度。实现只分离边界前一帧在该差分项中的梯度，保留差分值及较早帧自己的损失。固定轨迹测试逐位检查标量代价，并分别检查边界两侧梯度。[轮腿差分](../../../tools/go2w_reference/phase_invariant_tracking.py) · [回归测试](../../../tools/go2w_reference/test_reference_tracking.py)

真实 Replay 验证会先重复 H32，得到同后端数值重复性的证据，再比较每种分段的 qpos、qvel、动作、同一窗口匹配和 Critic 目标。默认 Warp 排序下，同一 H32 的重复差异超过容差。稳定约束排序后，三个分段长度的物理轨迹、选相和损失均与 H32 逐位相同。分项反传检查窗口末端 bootstrap 及最后一段轮腿代价是否对早期段动作产生梯度，同时计算每段对动作的梯度范数。有限差分固定分段的恢复快照与相位，对应截断计算图。用整条轨迹自由演化的有限差分衡量闭环变化时，其导数定义不同。[验证结果](gradient_audit.md) · [原版 MJLab 优化对照](training_results.md)

## 复现

```bash
"$STOCK" tools/go2w_reference/test_reference_tracking.py --reference "$REF" -q
had_train replay_audit --iterations 22050 --rollout-gradient-audit
had_train full_batch_h8 --iterations 22050 --had-bptt-segment 8 --rollout-preflight
```

命令使用[复现环境](training_results.md#复现)。两个 GPU 入口均记录零优化器更新。完整 H32 前向仍执行 128 个物理子步，分段可以改变依赖范围和部分张量生命周期，实际耗时需由运行记录判断。

# M1 CVAE Teacher 新参考库迁移与联合强化学习

[正式训练与 Student Encoder 替换结果](m1_cvae_teacher_transfer_results.md)

迁移使用原 CVAE Final Teacher 和新 C 组 1,000 条参考。新库按球数固定分层，训练 960 场、验证 20 场、保留测试 20 场。原 Motion Bank 的 20 场固定验证用于对照。World Model 预热与 Critic 校准完成后开始正式计时，每 30 分钟保存完整恢复点。训练结束后才运行完整闭环评估、选 Best 和渲染视频。

## 初始化与梯度合同

- 原 Teacher 的 Posterior、Conditional Prior、Motion Decoder 和 Action Decoder 全部继承。表征修复冻结 Posterior 和 Action Decoder，使用新库上的真实 MuJoCo 样本拟合 Prior 和 Motion Decoder。收集以双方共享的早期辅助抓取与 reference jaw 协议执行。模型输入按当前真实物理状态和参考时钟计算。每段丢弃最初九步，使保存的 History 含十个真实观测。
- `--cvae-transfer` 逐项验证源 Controller、动作接口、归一化及 World Model 合同，核对整场恢复点和 Teacher 导出的 Actor 张量。移植已修复的 Actor 与原 World Model 权重，重新建立物理环境、Replay、优化器和 Critic。旧物理状态及参考帧索引不跨库恢复。迁移来源、SHA-256 和新库身份见运行目录的 `rl/migration.json`。
- 联合强化学习从真实 Replay 起点重建 Task、Command 和未来参考。过程回报、分组重建、Gaussian KL 的梯度在同一个 Actor 优化器内累积，按完整 batch 加权后裁剪。过程回报更新 Posterior 和 Action Decoder，重建更新 Posterior 和 Motion Decoder，KL 更新 Posterior 和 Prior。辅助目标不反传到 World Model 或 Critic。执行和辅助重建使用 `tanh(mu_posterior)`。
- 128 环境端到端短测完成一次 Actor 更新，恢复后完成第二次更新。首轮测得 Posterior 的过程回报、加权重建和加权 KL 梯度范数为 5.100、0.172 和 0.021。其他三个模块的梯度来源符合上述合同。短测用先修复 1,000 步的独立权重验证完整链路。
- 2048 环境容量短测使用 WM batch 2048、Actor batch 4096、Actor micro-batch 1024 和完整编译路径，完成首次联合更新。缩小参考库与 CPU Replay 的容量短测峰值 CUDA 分配约 1,389 MiB。54 项定向回归通过。

## 运行与评估

在仓库根目录激活 `go2_unilab`。运行目录包含由 `scripts/m1_cvae_transfer.py split` 生成的 `catalog`，以及由 `collect`、`repair` 生成的 `physical_train` 和 `repair`。实际数据准备命令保存在 `prepare.sh`。

```bash
bash scripts/run_m1_cvae_transfer.sh smoke "$run"
bash scripts/run_m1_cvae_transfer.sh train "$run"
bash scripts/run_m1_cvae_transfer.sh resume "$run" "$run/rl/latest/state.pt" "$run/rl_resume"
```

联合阶段为 2048 环境、512 帧 Replay、H8 World Model 与 H32 imagination，World Model batch 2048，Actor batch 4096。使用原 `tracking_only_v1` 奖励和零 Actor bootstrap。Actor LR 从原 `6e-5` 的调度启动，辅助目标从重建权重 1 和 `1e-4` 至 `1e-3` 的 KL 调度开始。实际有效 micro-batch、训练参数和完整命令见运行目录的 `train.command.sh`。

`scripts/evaluate_m1_cvae_transfer.py` 在正式训练返回后统一评测。在新 20 场上按完整多球任务、投放和后续跟踪指标选择 Best，并用旧 20 场进行对照。固定真实输入上的重建、KL、动作误差及第二球附近近邻由同一份源 Teacher 物理样本计算。Prior 闭环采用相同的动作解码器、PD 和 reference jaw；保留任务与命令的现行仿真信息来源。评估输出位于运行目录的 `evaluation/`，包括 Markdown 报告、汇总数据、训练曲线和运动回放。

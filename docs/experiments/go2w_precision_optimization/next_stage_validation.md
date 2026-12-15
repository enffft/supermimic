# Go2W Blind 下一阶段验证记录

日期：2026-12-15

分支：`experiment/go2w-reference-reproduction`

上游参考源码：`9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`

## 结论

结构化地形 World Model、碰撞标签、Huber 速度奖励、轮子探索噪声和自适应采样代码已实现，并完成 CPU 数值回归、已有短程 GPU 运行和固定 Actor 地形评测。Actor 与 Actor 归一化统计在 WM warm-start 中保持不变。300 步检查点的 H1/H8 结果仍不足以放开 Actor 联合更新；当前没有启动正式训练。GPU 阶段验证已按用户要求暂停。

## 代码和数值验证

- CPU 回归确认地形特征为 273 维扫描加 8 维轮地特征；WM 输入为 358 维。轮底净空相对 MJCF 几何的最大误差为 `1.42e-8m`。结构积分、旋转恢复、Huber 正负误差梯度、真实/想象奖励一致性、严重碰撞标签跨 reset 保留、Replay 稀缺样本回退、H8/H32 imagination 梯度均通过。完整数字见 [`data/structured_wm_validation.json`](data/structured_wm_validation.json)、[`data/huber_reward_validation.json`](data/huber_reward_validation.json) 和 [`data/adaptive_sampling_validation.json`](data/adaptive_sampling_validation.json)。
- 300 步、128 环境 Actor-frozen WM warm-start 共执行 1,172 次 WM 更新，无 Actor/Critic 更新、无跳过更新或非法环境重置；Actor 权重与 V8 105000 检查点逐位相同。WM 记录损失由 351.6 降至 39.3。它只是短 warm-start，不代表 WM 已收敛。
- 同一检查点的开放环 H1/H8 预测全部有限，但 H8 轮速 MAE 仍为 `8.14rad/s`、接触力 MAE 为 `19.77N`；严重碰撞标签样本稀少，BCE 接近零不能证明碰撞预测有效。数据完整见 [`data/gpu_smoke_summary.json`](data/gpu_smoke_summary.json)。因此代码不会把这个模型标为可联合训练。
- 修正后的固定 Actor 评测中，关闭两个前置传感器碰撞体后，20cm 楼梯、25cm 楼梯以及 30cm 平台工况通过。保留碰撞时观测到两个传感器附件会先于轮子与障碍物接触。接触力是非轮传感器汇总值，并非单个接触对的力。见 [`data/collision_geometry_audit.json`](data/collision_geometry_audit.json)。
- 固定平地回归：停止漂移、`vx=±0.30m/s`、`vx=+0.05m/s`、`vy=±0.10m/s` 及 `wz=-0.10rad/s` 通过；`wz=+0.10rad/s` 仍明显失败（实测约 `+0.0082rad/s`）。本阶段没有加入左右对称性损失。

## 吞吐和资源

2048 环境、16 迭代的短 WM-only smoke 保留原 batch、4 次 WM 更新/迭代和 H32 配置，测得 4 个稳态样本中位迭代时间 `684.5ms`、吞吐约 `2992 transitions/s`。同步阶段计时显示物理步中位数约 `230ms`，单次 WM 更新约 `108ms`，每轮 4 次 WM 更新约占 `432ms`。这指向 World Model 更新为主要高开销阶段；当前没有算子级 trace，不能把额外耗时归因到特定算子。与 `4049 transitions/s` 旧基线的粗略差异约为 `26%`，但本次 WM-only 不运行 Actor/Critic，只有 4 个稳态样本，工作负载并不等价，不能据此作正式回归判定。显存峰值约 `2.44GiB` Torch allocated / `2.50GiB` reserved，采样到的进程 GPU 总占用峰值约 `5.89GiB`。

另有 2048 环境单步初始化 smoke：物理步约 `0.30s`，无非法重置；该步未执行优化器更新。详细配置与数据留在本机 `artifacts/go2w_reference_reproduction/audits/`，不会提交模型二进制。

## 尚未完成的运行验证

- 新增的 `--critic-warm-start-only` 会在 WM warm-start 后冻结 Actor 参数和 Actor 归一化统计，只训练 Critic；实现已静态检查并纳入 patch，但按用户要求暂停了训练，尚未做 GPU Critic-only 运行验证。它是候选过渡阶段，不是已验证训练结果。
- 吞吐只有短 WM-only 测量，且暂无算子级 trace。下一次如需继续优化性能，应先对一次 WM 更新做 profiler trace，重点检查反复计算的地形/轮地特征和 WM 前后向，再决定如何保持 2048 batch 与每轮 4 次更新。
- 没有启动正式长程训练，也没有发布新策略权重。

## 可复现入口

使用 wrapper 的 `--aligned --optimization-config tools/go2w_reference/precision_optimization_config.json` 加载固定上游源码及隔离 patch。300 步 WM warm-start、H1/H8 检查、碰撞配对评测和吞吐 smoke 的历史命令及输出均记录在本机 artifacts 的各自 `resolved_config.json`、profile 和结果 JSON 中。提交的 `release_manifest.json` 给出四个原始 Release checkpoint 的校验和及评测入口；权重本身保留在本机。

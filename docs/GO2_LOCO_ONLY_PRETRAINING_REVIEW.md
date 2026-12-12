# Go2 Stage 0 纯 Loco 两小时训练复盘

## 训练配置

以 Update 900 启动 PPO 微调。从同一个 checkpoint 恢复 235D Actor 主干、Loco Head、Critic、Loco Value 和两头探索参数，Adam 从空状态开始。Stage 0 训练时只启用平地和 Loco Head。Actor、Critic 共享层以及 Loco Head、Loco Value、Loco log std 可以更新。Mani Head、Mani Value 和 Mani log std 冻结并从 optimizer 排除。保持原动作解码、力矩限位、50 Hz 控制与 2 ms 物理步长。使用独立 [Stage 0 配置](../configs/push_elevator/ppo_loco_only.yaml)。

| 项目 | 实际配置 |
|---|---|
| 初始化来源 | `logs/go2_ppo_dual_head_240min_fresh/checkpoint_000900.pt` |
| 来源 SHA256 | `d6bed20f23a2e571fdb0dbb4a1ea4eca8b381ad95b967e6dfd3e8d4cbaa706d0` |
| 后端与环境数 | MuJoCo Warp，4096 个纯平地 |
| 预算 | 累计 120 分钟 PPO 更新 |
| PPO | 32 步 rollout、3 epochs、4096 minibatch，正式学习率 5e-6 |
| 微调保护 | minibatch KL 超过 0.03 或非有限时回滚该次整轮参数和 Adam，并将 LR 减半 |
| 命令范围 | 前后 [-0.50, 1.00] m/s，侧移 ±0.40 m/s，转向 ±1.00 rad/s，含混合和站立 |
| 保存 | 第 0 次、每 25 次、30/60/90/120 分钟最近节点及实际最后一次更新 |

先复测 900 的实际 optimizer 学习率 1e-5，再做一次 5e-6 的同条件短测。正式训练采用 5e-6。方向采样沿用原采样器，命令范围系数从第一步起始终为 1.0。GPU 训练随机采样动作，CPU 节点评估使用确定性策略。

## 启动前的实测

下表为首轮 1e-5 短测。

| 检查 | 128 环境 | 4096 环境 |
|---|---:|---:|
| 完整更新数 | 5 | 3 |
| 更新累计耗时 | 8.15 s | 31.91 s |
| 最高更新平均 KL | 0.00163 | 0.00576 |
| 保护器观测的最高 minibatch KL | 0.00812 | 0.00715 |
| 最高更新平均 clip fraction | 1.15% | 6.54% |
| Mani 样本与接触溢出计数 | 0 | 0 |
| 十组命令 XY/Yaw RMSE | 0.07084/0.14467 | 0.06882/0.14711 |
| 十组命令跌倒 | 0/80 | 0/80 |

Update 900 的固定指令基线为 0/80 跌倒、0.07003 m/s XY RMSE、0.15022 rad/s Yaw RMSE。同输入下加载前后动作、解码后的实际关节目标和 Loco log std 逐元素一致。两套短测中 Actor 主干、Loco Head、Critic 主干、Loco Value、Loco log std 均更新。Mani 的全部参数逐元素不变。128 环境严格恢复通过，Update 5 → 6。

4096 环境短测中命令样本占比为前进 20.8%、后退 15.3%、左移 9.5%、右移 10.6%、左转 10.1%、右转 9.4%、混合 19.6%、站立 4.6%。后退 XY RMSE 从 0.175 变为 0.162 m/s，左/右转 Yaw RMSE 为 0.449/0.456 rad/s，双方仍有明显提升空间。短测权重仅用于验证，正式训练从 Update 900 重新初始化。

### 正式学习率复验

| 权重 | 固定 XY/Yaw RMSE | 固定跌倒 / 80 | 随机跌倒 / 32 | 连续变速跌倒 / 24 |
|---|---:|---:|---:|---:|
| Update 900 | 0.07003 / 0.15022 | 0 | 2 | 4 |
| 4096 × 3，1e-5 | 0.06882 / 0.14711 | 0 | 2 | 7 |
| 4096 × 3，5e-6 | 0.07261 / 0.14175 | 0 | 1 | 2 |

5e-6 复验分别完成 128 环境的 5 次和 4096 环境的 3 次更新。两组再次确认 Mani 样本为零、Mani 参数逐元素相等、活动层更新且无溢出或回滚。两组最高更新平均 KL 为 0.00041 / 0.00440，最高 minibatch KL 为 0.00221 / 0.00555，最高 clip fraction 为 0.049% / 4.08%。以跌倒优先的统一标准选定 5e-6，从 900 权重重开。四套相关回归测试合计 33 项通过。短测权重已经验证 Loco Head 复制和旧 Mani Head 继承两种初始化，复制路径的相同 latent 动作误差在 2e-6 以内。

## 执行与产物

在仓库根目录进入 `go2_unilab` 后运行。当前独立会话执行同一脚本，PPO 结束后自动评估和更新本报告。这个快照只记录启动前已经完成的实测。

```bash
bash scripts/run_go2_loco_stage0.sh
```

训练目录为 `logs/go2_ppo_loco_only_900_120min`，控制台与评估输出分别在同名前缀的 `.console.log` 和 `.review.log`。按 0、30、60、90、120 分钟、最终权重和 Update 900 进行同起点同命令评估。每个权重包含 80 个历史固定指令回合、32 个独立随机命令回合、24 个连续变速回合。完整数据包含轴向 RMSE、跌倒、滑移、目标步差、饱和率、接触占空比、触地频率、对角支撑比例和零命令位移。权重筛选将依据实际回放表现。

## 后续 Mani 初始化

独立验证程序只构建 CPU Mani RSI 训练器并加载权重，校验冻结及相同 latent 条件下动作一致性。它不会开始 Mani 训练。本轮已经对短测权重验证过复制方式，正式节点的迁移验证由训练后的评估脚本完成。

后续选择 Stage 0 权重，显式传入 `--mani-head-init loco` 会将新 Loco Head 的 512D 权重与后续层复制到 Mani，新增 45 列清零。Mani 独立 log std 仍取源 checkpoint 的 Mani 项。保留默认 `--mani-head-init inherit` 供匹配对照，两种方式都重新初始化优化器。

```bash
export PYTHONPATH=src
stage0_run=logs/go2_ppo_loco_only_900_120min
selected=$(python -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["runs"][d["best_stage0"]]["checkpoint"])' "$stage0_run/review/evaluation.json")
python -m supermimic.push_elevator.ppo_dual_head_cli train --mani-rsi brace \
    --init-model "$selected" --mani-head-init loco \
    --log-dir logs/go2_mani_rsi_from_stage0
```

<!-- stage0-results-start -->

正式结果将在两小时完成且自动评估后填入。

<!-- stage0-results-end -->

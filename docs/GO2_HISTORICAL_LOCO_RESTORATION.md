# Go2 历史 SuperMimic Loco 恢复与 Dual-Head 迁移

恢复后的 Dual-Head Loco 在 136 个平地回放中零跌倒。它与已有 UniLab 历史策略入口的指标完全一致。在 24 个连续变速世界的逐帧对照里，实际施加的 12 个 PD 目标、上一动作历史和物理状态均逐元素相同。

## 权重来源与代码

- 历史来源为 `/home/yifeiy/ws_supermimic/logs/phase3_training/go2_velocity_diagonal_slip_3072_2p5h_20261103/ckpt_0034000.pt`。
- 源 SHA256 为 `0b3d8e4bb26173d13a6ce0b99d5eecf43005927a8ab2e01947c4d0311009487a`。权重为从 Update 17000 继续训练所保存的 Update 34000。累计 Actor 训练 4.29410 h，含 World Model 来源 4.54592 h。
- 原始环境在已存在的 `ws_supermimic` 中回放，HEAD 为 `5d59b4e`，含历史工作区原有本地修改。没有执行 checkout 或覆盖原工作区文件。历史 UniLab 分支 `experiment/go2-velocity-unilab` 为 `bc4d172`。
- 同时核实了历史训练记账、机器人模型标识、完整配置、12 月 9 日的迁移与本次 PPO 对照。复用 `teacher.load_historical_actor` 的源配置校验和 213→222 扩维，复用 `terrain_training.restore_actor` 与 `terrain_cli.policy_loader` 的平地回放入口。新代码只增加 Dual-Head 参数拆分、独立 Loco 动作契约和复现入口。

[11 月原评估](GO2_FINAL_EVALUATION_20261103.md) · [策略来源与步态](GO2_POLICY_PROVENANCE_AND_GAIT_20261106.md) · [训练计时](M1_SATURATION_AND_GO2_TRAINING_HISTORY_20261106.md) · [源配置](group_meeting_20261106/data/go2_old_34000_checkpoint_config.json) · [12 月 UniLab 验证](GO2_PUSH_ELEVATOR_TERRAIN_GROUNDED_SUPERMIMIC.md) · [Stage 0](GO2_LOCO_ONLY_PRETRAINING_REVIEW.md) · [Mani RSI](GO2_PUSH_ELEVATOR_MANI_RSI.md)

## 观测和动作契约

| 项目 | 历史 SuperMimic | 恢复后的 Dual-Head |
|---|---|---|
| Actor | 213→2048→1024→512→256→12 | 235→2048→1024→512，Loco 512→256→12，Mani 557→256→12 |
| 输入对应 | 210D 历史 + 3D 速度命令 | 前 213 列原样继承，其余 22 列权重清零。45D Mani 特权信息仍直连 Mani Head |
| 历史布局 | 五帧 term-major，按关节角、关节速度、机身角速度、投影重力、上一动作排列，每组内部由旧到新 | `teacher.flatten_history` 同样按 12/12/3/3/12 分组并独立展开五帧 |
| 输入乘数 | 关节角残差 1、关节速度 0.2、机身角速度 0.5、投影重力 1、上一动作 1 | 旧 Actor buffer 原样继承，关节角仍相对默认姿态 |
| 速度命令 | 机身坐标 `vx, vy, wz`，线速度 m/s、角速度 rad/s，乘数均为 1 | 在 210:213 区间对齐，Mani 仍给原有虚拟命令 |
| 关节顺序 | FL、FR、RL、RR，每腿 hip、thigh、calf | 用权重元数据和模型关节名共同校验 |
| 默认姿态 | `[.1,.8,-1.5,-.1,.8,-1.5,.1,1,-1.5,-.1,1,-1.5]` rad，平地 reset 高度 0.42 m | 相同 |
| 激活 | 隐层 SiLU，输出 tanh | 相同，前三个隐藏层是 Shared Backbone，最后两个线性层是 Loco Head |
| 动作反馈 | 五帧内保存无噪声的历史归一化动作，站立 reset 时为零 | Loco 保存执行的历史归一化动作，无执行噪声时完全等价。Mani 保存其原有完整关节范围内的归一化动作 |

**固定物理映射。** 恢复版始终按任务选择 Head。Loco 执行 `q_default + 0.25 * clip(a, -1, 1)`，复用 UniLab 历史软限位，默认姿态的 ±0.25 rad 区间完全位于软限位内。Mani 保持 `q_mid + q_scale * clip(a, -1, 1)`，每关节尺度由机械与执行限位决定。动作变化代价继续作用于实际 q_des 的弧度步差。Mani 的奖励、RSI 状态库和按键判定沿用当前实现。新 checkpoint 合同显式记录历史映射，只允许固定路由。

A、B、C 控制周期均为 20 ms，平地默认物理步长为 5 ms。原生及 UniLab 模型实测 Kp40、Kd1，髋和大腿限矩 23.7 N·m，小腿 35.55 N·m。对照模型的求解迭代上限为 10，线搜索 20，足端和平地的滑动摩擦系数均为 1.0。A 为本机原始 SuperMimic 环境中的 CPU Warp（MuJoCo 3.16.0），B、C 为 UniLab CPU MuJoCo 3.11.0。Mani 继续使用 2 ms。A 与 B 的细小轨迹差异未进一步归因到单一求解器参数。

## 数值等价性与冻结

| 检查 | 实测最大差 |
|---|---:|
| 原 213D latent → 恢复后 512D 主干输出 | 1.91e-6 |
| 原 213D Actor → 恢复后的归一化动作 | 7.15e-7 |
| 已扩维的 222D Actor → 恢复后的归一化动作 | 0 |
| 同输入旧 213D 与恢复版的 q_des | 1.49e-7 rad |
| B 与 C，24 世界 × 500 帧的动作、实际控制目标、状态、完整历史和上一动作 | 各项均为 0 |

同输入测试覆盖 64 个观测，包含非零命令和额外特权通道。物理复验从完整 reset 开始，核查了 B 与 C 的首帧状态、首帧历史，以及每一控制步的目标和历史反馈。

以恢复文件通过正式 CLI 初始化 32 个 CPU Mani RSI 环境，执行 **1 次兼容性 PPO 更新**。1,024 条样本全部来自 Mani Head。12 个冻结张量逐元素相同，Loco 动作与物理关节目标最大差均为 0。45D 直连权重梯度最大 0.00274，Mani Value 的参数最大变化 9.03e-6。未出现回滚或接触溢出。相关回归测试 35 项通过。

## 真实物理回放

每份权重均使用 10 个固定指令，每指令 8 个相同名义起点各回放 5 秒。另用独立种子的 32 个随机指令回放 5 秒，以及 24 个连续变速序列回放 10 秒。全部使用确定性动作、关闭评估噪声。初始基座及关节姿态相同，固定指令的重复世界不构成独立初态样本。

| 组 | 策略与环境 | 固定 XY/Yaw RMSE | 随机 XY/Yaw RMSE | 变速 XY/Yaw RMSE | 跌倒，固定 / 随机 / 变速 |
|---|---|---:|---:|---:|---:|
| A | 原 Actor + 原环境，5 ms | 0.054 / 0.046 | 0.048 / 0.061 | 0.049 / 0.036 | 0/80 · 0/32 · 0/24 |
| B | 原 Actor + 已有 UniLab 迁移，5 ms | 0.055 / 0.046 | 0.049 / 0.060 | 0.049 / 0.037 | 0/80 · 0/32 · 0/24 |
| C | 恢复后 Dual-Head，5 ms | 0.055 / 0.046 | 0.049 / 0.060 | 0.049 / 0.037 | 0/80 · 0/32 · 0/24 |
| 对照 | PPO Update 900，原评估 2 ms | 0.070 / 0.150 | 0.081 / 0.230 | 0.088 / 0.181 | 0/80 · 2/32 · 4/24 |
| 对照 | 纯 Loco 终点 Update 687，原评估 2 ms | 0.092 / 0.180 | 0.121 / 0.252 | 0.197 / 0.505 | 8/80 · 5/32 · 17/24 |

XY 单位为 m/s，Yaw 单位为 rad/s。采用同物理步长进一步复核后，C 改用 2 ms 仍为 0/136，固定 XY/Yaw RMSE 为 0.054/0.047。两个 PPO 对照改用 5 ms 后，固定 XY/Yaw 分别为 0.067/0.150、0.087/0.168，三套合计跌倒为 7/136 和 28/136。恢复版的优势在这组物理步长对照中依然存在。

| 重点指标 | C 恢复后 Dual-Head | PPO 900 | PPO 687 |
|---|---:|---:|---:|
| 后退 0.30 m/s 的 XY RMSE | 0.061 | 0.175 | 0.379 |
| 原地左转 0.50 rad/s 的 Yaw RMSE | 0.076 | 0.455 | 0.479 |
| 原地右转 0.50 rad/s 的 Yaw RMSE | 0.082 | 0.457 | 0.424 |
| 站立 5 秒最大水平漂移 | 58 mm | 5 mm | 52 mm |
| 固定命令平均滑移估计 m/s | 0.134 | 0.235 | 0.223 |
| 固定命令平均关节目标步差 rad | 0.033 | 0.041 | 0.039 |
| 固定命令平均动作饱和率 | 0.020% | 0% | 0% |
| 固定命令平均对角支撑帧比例 | 27.7% | 4.3% | 5.3% |

跨环境滑移和步态评估采用统一的足底高度代理。高度低于 15 mm 估为支撑，排除初始 1 秒落地过程，滑移为近地足端球心水平速度。饱和率按 `abs(action) >= 1 - 1e-6` 计算。表中步态比例与实际接触力可能不同，视频用于进一步观察。恢复版在后退、转向和变速方面更稳定，零命令下的静止精度仍弱于 PPO 900。

[全部逐指令数据](../results/go2_historical_loco/evaluation.json) · [数值与冻结审计](../results/go2_historical_loco/audit.json) · [原生模型物理参数](../results/go2_historical_loco/A_physics.json)

[后退](../results/go2_historical_loco/C_backward.mp4) · [右转](../results/go2_historical_loco/C_yaw_right.mp4) · [前进](../results/go2_historical_loco/C_forward_05.mp4) · [连续变速](../results/go2_historical_loco/C_variable.mp4)

## 复现、播放和后续初始化

恢复权重位于 `logs/go2_historical_loco_34000/historical_loco_mani_rsi_init.pt`，SHA256 为 `950c4213557d6477c458887043ac73e6bb0fce0746cf083c38c6f55905d32c68`。该文件以 Phase A Update 25 为 Mani Head、Critic 和 PPO 探索参数模板，保留原 Mani 的机械限位映射。仅写入初始化所需的 Actor 和 Critic，支持 `--init-model`。

在当前仓库根目录的 `go2_unilab` 环境执行。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1
source_ck=/home/yifeiy/ws_supermimic/logs/phase3_training/go2_velocity_diagonal_slip_3072_2p5h_20261103/ckpt_0034000.pt
restored=logs/go2_historical_loco_34000/historical_loco_mani_rsi_init.pt

# 复核 B 与 C，使用独立输出路径。
python scripts/evaluate_go2_historical_loco.py "$source_ck" --mode unilab --output logs/verify_loco_B.json
python scripts/evaluate_go2_historical_loco.py "$restored" --mode dual_head --output logs/verify_loco_C.json
python -m supermimic.push_elevator.ppo_dual_head_cli evaluate "$restored" --loco --case backward --envs 8 --seconds 5

# 打开交互窗口播放后退，从相同起点运行真实物理。
python scripts/evaluate_go2_historical_loco.py "$restored" \
  --mode dual_head --case backward --interactive --output logs/verify_loco_play.json

# 在无显示器时导出实际 Loco 变速回放。
MUJOCO_GL=egl python scripts/evaluate_go2_historical_loco.py "$restored" \
  --mode dual_head --case variable --video logs/verify_loco_variable.mp4 --output logs/verify_loco_variable.json

# 计划中的后续 Mani 训练入口，本轮只执行了 CPU 单更新兼容性检查。
python -m supermimic.push_elevator.ppo_dual_head_cli train --mani-rsi brace \
  --init-model "$restored" --log-dir logs/go2_mani_rsi_from_historical_loco
```

如需重新导出，运行 `scripts/restore_go2_historical_loco.py SOURCE --template TEMPLATE --output NEW.pt`。导出命令拒绝覆盖已有文件。原环境的 A 组在 `/home/yifeiy/ws_supermimic` 根目录、`supermimic` conda 环境和 `PYTHONPATH=src:.` 下运行当前工作区的 `scripts/evaluate_go2_historical_loco.py` 绝对路径，传入历史权重、`--mode native` 和输出文件。

### 验证边界

历史 Loco 的步态通过了平地测试。Mani 仍读取现有完整关节范围的归一化动作历史，Mani Head 模板面对的是替换后的共享特征，搭墙和按键能力尚待训练验证。两头物理映射有差异，恢复入口禁用直接用 Loco Head 复制初始化 Mani。验证范围包含数值等价、平地运动及一次 Mani PPO 冻结检查。本轮没有启动长程训练或改变 RSI 状态库。

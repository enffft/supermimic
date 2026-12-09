# Go2 接近引导与双前腿搭墙训练

## 坡度课程更新

固定 30° 的首段运行在第 48 次更新、累计 16.65 分钟保存并正常停止。新课程从该 checkpoint 接续，改为从 **30° → 40° → 50° → 60° → 70° → 80° → 90°** 的训练课程。各 Mani 世界独立记录成功次数，只有从普通或墙前站立开始、真实到达接近区、满足原双足承载与 1 秒保持、且本回合无跌倒、误触或非预期碰撞的终止结果才计数。累计两次成功后在下一次 reset 进入下一坡度。失败保留已取得的次数，预搭墙 reset 不计数，90° 后不再晋级。各坡度继续使用沿面 1.00 m 的名义构型，按钮任务仍关闭。

电梯原训练目录保留。一次性 `--brace-curriculum-from` 入口用于将固定 30° checkpoint 接续到课程目录 `logs/go2_terrain_brace_curriculum`。它校验与旧运行的环境、超参数及模型契约，保留三个模型、优化器、累计训练时间和扩幅计数，只扩展坡度统计表并重建真实场景及 Replay。新运行继续使用同一 120 分钟总预算。从课程 checkpoint 恢复时使用严格的 `--resume`。

各坡度的 Goal A 继续由已有构型和坡脚几何计算，限制在坡脚后 0.50–0.65 m。七个坡度的 MuJoCo 墙前起始位姿通过机器人与支撑面余量检查。mjwarp 回归测试覆盖两次成功晋级、失败保留次数、排除预搭墙与碰撞、真实几何行随 reset 更新及 90° 封顶。接近、Terrain 和 UniLab 回归共 52 项通过。迁移源 checkpoint 未记录稳定搭墙成功，到达更高坡度仍取决于真实闭环完成搭墙的次数。

## 实现与训练契约

- 设计版本为 `approach-brace/1`。基线 `7a342fb66d61468b570d0599de21f485c1d4798c`，正式训练代码 `1f86caa907a67e2aa2af0204c521d32fbbc94927`。提交和训练均使用 `feat/push-elevator`。此前完整按钮任务和跌倒证据仍可追溯。[跌倒分析](GO2_PUSH_ELEVATOR_TERRAIN_FALL_ANALYSIS.md) · [初版 Terrain-Grounded 实现](GO2_PUSH_ELEVATOR_TERRAIN_GROUNDED_SUPERMIMIC.md)
- 从 `logs/go2_terrain_teacher_150m_120m/loco_checkpoint.pt` 直接进入新混合任务。实测 SHA256 `a5f22b5cfc184b0902476a69c161b29b31d49b8c4228ae2f9721230227e91a5c`，源纯运控第 403 次更新。严格验证机器人、构型库、场景、仿真时步、WM 宽度和响应秩。继承 Actor、WM 及归一化、Critic 权重、Actor 和 WM 优化器。Critic 优化器从零开始，因为输入中一个任务进度通道和回报语义改变。混合时间、幅度计数、课程统计、仿真和 Replay 从新运行开始。
- 初版验证使用名义 30°、按钮沿面 1.00 m、左前腿标记。3072 世界中 922 个为 Loco，2150 个为 Mani。真实按钮仍参与碰撞与误触判定。该阶段关闭按钮位移、对位、成功及恢复奖励，并保持双前足支撑约束。按钮基线入口保持可用。
- 使用原有 UniLab + mjwarp、8 步 WM 预测、32 步可微想象和 BPTT。网络与 Actor 的 222 维输入保持兼容。物理步长为 2 ms，控制周期为 20 ms。普通 Loco 使用原来的速度分布、奖励和精确窄动作映射。

## 两个几何目标

**Goal A** 通过有限坡面上表面的低端点、其水平向上坡方向和最终搭墙 Root 位姿确定。沿上坡轴向后退 0.80 m，再将结果限制在坡脚后的可抬升区域。横向坐标来自 Brace Root，Yaw 指向坡面，目标不监督 Base Z 或关节。名义 30° 时，世界坐标为 `(-0.549, -0.088) m`，Yaw 0，普通站立 Root Z 为 0.324 m。

采用真实 Go2 碰撞体，在 Goal A 的横移 ±0.15 m、Yaw ±10° 上检查。站立以及机身朝坡面仰起 10°、20°、30° 的几何探针均无机器人与坡面接触。使用世界 X 方向的保守包围半径投影，最低余量为 0.197 m 左右。仰起的探针将最低后足调回地面高度，检查的是起始空间，不代表动态抬升已解。墙前 Reset 使用 Goal A 及横向扰动。普通站立保留随机初始距离与 Yaw。正式 Reset 比例 50% 普通、50% 墙前、0% 预搭墙。先前的预搭墙姿态在简单 PD 和默认目标下会失稳，因此仅作为单独评估起点。[几何检查](../results/push_elevator_approach_brace/goal_clearance.json)

**Goal B** 直接查现有构型库，使用 Root 位置与姿态、两前足支撑点。后腿承担自由学习的地面支撑，奖励没有参考关节目标，也没有从 Goal A 到 Goal B 的运动轨迹。

## 指令、奖励和动作幅度

- 把 Goal A 水平误差旋转到机器人航向坐标系。前后、横向和 Yaw 指令根据位置与角度误差独立限幅。最大前进、后退、侧移为 0.35、0.20、0.20 m/s，最大转速 0.50 rad/s。进入墙前区域后进一步平滑减弱引导。速度继续占用现有 3 维通道，Student 接口不接收基于实时真值的虚拟速度。
- 距离 0.35 m 开始平滑混合接近和搭墙奖励，0.10 m 为完整切换的距离端点。增加 Yaw 对齐及直立安全条件。通过进入区域时锁存的连续进度避免正常抬升造成切换反复。记录此进度及真实虚拟速度到 Replay，想象每步从预测姿态重算同一套引导、动作和奖励。
- 接近使用原运控奖励，加上每个控制步的距离进展 `d_t - d_(t+1)`，该项不再乘 dt。站姿和对角步态奖励随接近权重衰减。共用动作率与力矩只计算一次。接近的足滑项与搭墙的接触滑移项分别随对应权重变化。
- 搭墙阶段保留 Root 位置、独立 Root 角度、双前足位置及承载项。有效承载必须满足两前足各 2.5 N、两后足地面接触及原低速度、低滑移判据。连续 1 s 才锁存首次搭墙。首次事件奖励为 +3，失败事件成本 −2。事件均不乘 dt。真实使用第一帧硬终止标志。Imagination 使用由生存权重折扣的软终止 hazard，避免对已经终止的预测轨迹重复计费。完成搭墙后继续奖励双前足保持。
- 远区动作严格使用按软限位裁剪的 `q0 + 0.25 a`，沿用 Kp 40、Kd 1。近区有效幅度用 `g × α_train`，保留 0.15 rad/control-step 的目标变化率限制。Warmup 或模型门槛阻止 Actor 时，训练幅度不增长。首次实际混合 Actor 更新并满足安全监测后开放至 0.05，此后最多用 100 次合格 Actor 更新上升至 1.0。扩幅只在最近至少 32 个自主初始回合显示接近前跌倒率 ≤10% 的窗口放行。模型质量和实际跌倒分别记录。
- 检查点继续使用 schema 1，`resolved.guided_brace` 标记新语义，附加混合 Actor 更新、扩幅和模型跳过计数。仅在搭墙训练中用原进度的未使用通道记录接近记忆，旧按钮训练继续使用原定义。严格 resume 校验不放宽。恢复会重新填充 Replay 并短暂 warmup，保留已完成的训练时间、参数与幅度计数。

## 正式训练前验证

| 检查 | 结果 |
|---|---|
| 指令与过渡 | 正反向、左右、Yaw 误差、heading 投影、接近区锁存、实际动作目标与想象的共享映射通过 |
| 继承 Actor 真实接近 | CPU 普通站立 16 个世界，10 s，平均距离 0.376 → 0.132 m，平均最近距离 0.124 m，2/16 进入 ≤0.10 m 且朝向合格的区域，0/16 跌倒 |
| 同条件真实回报排序 | 16 个相同起点、2 s、γ=0.99，向目标推进 1.052，原地零动作 0.333，强制收腿跌倒 −2.070。实际进展约 +0.247、−0.008、+0.001 m。强制跌倒仅为探针 |
| GPU 短测 | 128 世界、12 个更新，3 次实际混合 Actor 更新。8 次 warmup 的 α 均为 0。之后首次放开至 0.05。第 12 个更新 Mani H8 NSE 为 1.141，阻止 Actor 更新。无 NaN/Inf、接触容量无溢出 |
| 运控固定指令 | 短测前后均通过 10/10、无跌倒。平均 XY RMSE 0.088 → 0.112 m/s，Yaw RMSE 0.102 → 0.113 rad/s |
| 自动化测试 | 接近与搭墙、Terrain 和 UniLab 共 44 项通过 |

[最小测试、短测日志及控制实验](../results/push_elevator_approach_brace/)

## 正式训练与回归结果

固定 30° 起步运行在 `logs/go2_terrain_brace_teacher` 保存。后续课程目录为 `logs/go2_terrain_brace_curriculum`，复用原 120 分钟训练预算，训练开始时保存 `resolved.json`。运行按请求在第 247 次更新、累计 116 分 08 秒停止并保存权重。训练、终点闭环回归和 Play 命令见[训练复盘](GO2_PUSH_ELEVATOR_BRACING_TRAINING_REVIEW.md)。训练日志中的墙前 Reset 若已经落在目标区，也会计入该 Reset 类别的到达率。自主从远处走来的结论以普通站立分组为准。

## 可执行命令

```bash
cd /home/yifeiy/ws_supermimic_push_elevator
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=2
GO2_BRACE_PY=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
GO2_BRACE_RUN=logs/go2_terrain_brace_curriculum
GO2_BRACE_SOURCE=logs/go2_terrain_teacher_150m_120m/loco_checkpoint.pt
go2_brace() { "$GO2_BRACE_PY" -m supermimic.push_elevator.terrain_cli "$@"; }
```

新运行使用空目录。已完成固定坡度起步训练时使用迁移命令。从纯运控开始时使用新课程序列命令。恢复时保持同一个运行目录和训练参数。Ctrl-C 会在当前更新边界保存 checkpoint。

```bash
go2_brace train --phase approach_brace --backend mjwarp --envs 3072 \
  --brace-curriculum-from logs/go2_terrain_brace_teacher/checkpoint.pt --total-training-minutes 120 \
  --log-dir "$GO2_BRACE_RUN"

go2_brace train --phase approach_brace --backend mjwarp --envs 3072 \
  --brace-from-loco "$GO2_BRACE_SOURCE" --total-training-minutes 120 \
  --log-dir "$GO2_BRACE_RUN"

go2_brace train --phase approach_brace --backend mjwarp --envs 3072 \
  --resume "$GO2_BRACE_RUN/checkpoint.pt" --total-training-minutes 120 \
  --log-dir "$GO2_BRACE_RUN"
```

评估使用真实 MuJoCo 闭环。不带 `--reset` 时从普通四足站立开始。分别使用 `--reset wall_front` 和 `--reset brace` 可作近端起点与预搭墙诊断。

```bash
GO2_BRACE_CHECKPOINT="$GO2_BRACE_RUN/approach_brace_checkpoint.pt"
go2_brace evaluate "$GO2_BRACE_CHECKPOINT" --phase loco --backend mujoco --envs 8 --seconds 5 \
  --output "$GO2_BRACE_RUN/evaluation/locomotion.json"
go2_brace evaluate "$GO2_BRACE_CHECKPOINT" --phase approach_brace --backend mujoco --slope 30 \
  --envs 32 --seconds 10 --output "$GO2_BRACE_RUN/evaluation/standing.json"
go2_brace compare "$GO2_BRACE_CHECKPOINT" --slope 30 --reset standing --steps 500 --viewer \
  --output "$GO2_BRACE_RUN/evaluation/viewer_trace.json"
```

# Go2 Dual-Head PPO

设计版本与 checkpoint schema 为 `go2-ppo-dual-head/1`。分支 `feat/push-elevator`，开发基线 `3b5de63cec6a3a33bb0cf5bae098bdd1e5c05f9d`，实现提交 `0a6b92a085077b9d9354d2e2e7bf5fd6307d9f09`。训练从随机初始化开始，同一 rollout 包含平地、接近坡面、攀爬和双前足支撑。接触前交接把正常行走与攀爬交给不同动作输出，基础搭墙奖励和坡面几何沿用单 Head PPO。 [单 Head PPO 报告](GO2_PUSH_ELEVATOR_PPO_CLIMBING.md) · [低按钮训练复盘](GO2_PUSH_ELEVATOR_LOW_BUTTON_TRAINING_REVIEW.md)

## 网络、观测与动作

| 部件 | 实际结构及选择条件 |
|---|---|
| Actor 主干 | 235 → 2048 → 1024 → 512，SiLU |
| Loco／Mani Actor Head | 各自 512 → 256 → 12，隐藏层 SiLU，输出均值一次 Tanh。按控制 Head ID 选择 |
| Critic 主干 | 288 → 512 → 256，SiLU，参数与 Actor 独立 |
| Loco／Mani Value Head | 各自 256 → 128 → 1，按整个回合的 Task Mode 选择。Critic 同时读入 Active Head |
| 探索分布 | 各 Head 一组独立可训练的 12 维 `log_std`，初始物理角度标准差 0.075／0.15 rad。除以逐关节 action scale 后进入归一化 Gaussian |

Actor 沿用 229 维主体并增加 6 维左右前足区域中心，使用相对 Base 的机体系坐标，单位 m，裁到 ±2 m。五帧本体历史按关节位置偏差、关节速度、机身角速度、投影重力、上一动作分组，分别除以 1 rad、5 rad/s、2 rad/s、1、1。上一动作是实际执行的归一化目标，裁到 [−1, 1]。常用指令是航向平面速度 m/s 和偏航速度 rad/s。任务几何含按钮的相对机身位置 m、机体系坡面单位法向、到坡面平面的有符号距离 m 和任务腿 ID。Loco Head 接收当前速度指令和本体输入，任务几何及支撑中心置零。Teacher 输入含 3 维机体系真实线速度（以 1.5 m/s 归一化，再裁到 ±3）和 4 维接触标志。

Critic 额外读取 51 维特权状态以及两个 ID。各接触面足端力转到机体系、除以 40 N 后裁到 ±5。Root 目标用相对位置 m 和四元数，支撑矩形边界为坡面局部坐标 m，执行器力矩除以各自力矩上限。两个 ID 随张量传输并作为确定性路由条件，不需要学习门控。

所有 Head 和坡度都使用固定的逐关节映射 `q_des = midpoint + scale × clip(a, −1, 1)`。机械限位各预留 0.03 rad，保持约 96.8–98.8% 的关节范围。控制频率 50 Hz，mjwarp 物理步 2 ms，PD 为 Kp 40、Kd 1，执行器力矩限位 23.7／35.55 N·m。两个均值层末层权重初始化在 ±0.001，bias 用 `atanh((q0 − midpoint) / scale)`，因此初始确定性关节目标接近正常出生姿态。新 Actor、Critic、优化器和课程均从零初始化。

## Task Mode 与接触前交接

`task_mode` 为整个回合的任务，`active_head` 为这一控制步的动作源。平地世界始终由 Loco Head 控制。普通站立的 Mani 世界从 Loco Head 开始，之后单向切换至 Mani Head。墙前正常四足站立在 reset 时通过同一几何检查即可由 Mani Head 直接起步，直接起步单独计数。

设 `f` 为 Goal A 航向在水平面的投影，`l` 为其横向单位轴。到接管线的距离是机器人到 Goal A 的相对位置沿 `f` 投影，再减去 0.15 m。接管线位于 Goal A 的来路一侧，Goal A 依据构型和坡脚几何落在坡脚后方 0.50–0.65 m。条件同时检查以下各项。

- 到达接管线，偏航误差 ≤20°，横向误差 ≤0.15 m，Base 至坡脚的水平前向余量 ≥0.18 m。
- 两个前足球各自到有限坡面矩形的净间隙在 0.02–0.65 m 内。间隙计算同时使用沿面、横向和法向距离，并扣除足端球半径。
- 当前控制步无跌倒、非预期碰撞、误触及坡面前足实测接触。上述条件连续成立 3 步后，下一步选择 Mani Head。
- 普通站立起点距坡脚水平约 0.90–1.20 m，确保先进入正常接近阶段。墙前一半重置样本来自 Goal A 附近，偏航和横向仍必须通过检查。

每个世界独立保存 `active_head`、`head_switched`、确认步数和交接后的计时。交接的更新仅改变路由状态。真实机器人状态、上一物理目标和五帧历史连续传给 Mani，第一条 Mani 动作也按上一步实际目标结算动作率成本。回退或失去坡面接触后仍由 Mani Head 控制。

## 奖励、回报与课程

纯平地与 Mani 接近阶段使用原运控奖励，包括 XY/偏航跟踪、方向、直立、对角步态、竖直运动惩罚、关节正则和滑移。Mani 接近以 Goal A 的几何误差生成虚拟速度指令。平地保留前后、侧移、偏航、混合和静立的原采样比例。平地指令幅度从原范围的 50% 起步，按已完成更新数增长，第 200 次更新后使用完整范围，新的幅度在采样下一条指令时应用。

Mani 阶段在合理区域保持约 0.15 m/s 的向坡推进并修正横向和偏航。在两前足均进入各自区域且实际有效载荷建立后减速。双方的目标变化项统一为每秒 −0.48 × 物理目标角度差的平方和，数值对应原平地 −0.03 除以 0.25²。两个奖励集合按动作产生时的 Active Head 选用。

| Mani 奖励 | 权重 |
|---|---:|
| 水平速度、偏航 | 1.5／0.5 |
| 前足区域、有效落脚 Feet Air | 1.5／0.35 |
| 单前足、双前足承载 | 0.8／1.4 |
| 稳定、Root 弱正则 | 1.1／0.15 |
| 目标变化、Hip、机械功、滑移 | −0.48／−0.10／−0.003／−0.40 |
| 非预期碰撞、误触 | −2.0 奖励率 |
| 首次稳定搭墙、跌倒 | +3／−2，每个事件一次 |

关节加速度及关节软限位沿用原正则。连续奖励率乘控制周期，Feet Air 在有效落脚时结算一次。双足承载和双足在各自区域承载独立统计。稳定搭墙沿用 1 秒判据，包括各前足坡面载荷 ≥2.5 N、双后足地面支撑、低滑移、低机身速度和干净回合。精确 Root 姿态属于软正则。按钮保持沿面 0.75 m，按压任务关闭。

正式配置 4,096 世界，平地与 Mani 各 2,048。Mani 普通站立和墙前站立各 50%，预搭墙起步 0%。每个 Mani 世界从 15° 开始，在当前坡度累计两次成功后于 reset 晋级。失败保留信用。完整序列为 15°、20°、30°、40°、50°、60°、70°、80°、90°，90° 封顶。

## PPO 与 Checkpoint

使用 RSL-RL 5.5.1 的 Gaussian 计算、采样、GPU rollout storage、GAE、优化器和模型恢复接口。存储采样当时的两个 ID、原始 Gaussian 动作、旧对数概率和旧 Value。执行器单独裁剪，PPO 重算概率时仍取原样本和原 Head。与 rollout 同一写入位置还保存真实终止、超时、下一 Head 和原始奖励。超时从 reset 前的 terminal observation bootstrap。切换允许 GAE 继续向同一 Mani episode 的 Loco 阶段传播。

完整 rollout 内分别按 Active Head 归一化 advantage，Value 目标保持原回报尺度。各组在 minibatch 内先求均值，两个存在的组各占 0.5。Actor loss 和 entropy 按 Active Head，Value loss 按 Task Mode。没有样本的分支不执行 Adam 更新，包括之前积累的动量。采样按纯平地、Mani 接近、Mani 攀爬三类打乱后轮转分配，样本每 epoch 使用一次。每 epoch 用两个 Head 中较大的实测 KL 调整学习率，记录各自 KL 和裁剪比例。 [RSL-RL PPO 源码](https://github.com/leggedrobotics/rsl_rl/blob/v5.5.1/rsl_rl/algorithms/ppo.py) · [旧版迁移和训练参数](GO2_PUSH_ELEVATOR_PPO_CLIMBING.md)

正式每世界采样 32 步，共 131,072 条 transition。每次更新做 5 epochs，minibatch 为 1,024 条，每 epoch 128 个。初始学习率 2×10⁻⁴，γ=0.99，λ=0.95，clip=0.20，目标 KL=0.01，entropy=0.01，value loss=1.0，Actor 和 Critic 梯度范数上限均为 1.0。

保存 Actor/Critic 全部主干和 Head、两组探索参数、优化器、随机数、每世界坡度与信用、动作映射、任务和 Head 定义、切换参数及 PPO 配置。每个通过数值与物理检查的更新都会原子更新 `checkpoint.pt`。每 25 次更新、首轮和退出边界另存独立编号文件。对 30／60／120／180／240 分钟，按累计更新耗时比较跨过时间点的相邻两份权重，并保留更接近的一份。系统失败记录在 `status.json`，可恢复最近一次通过检查的 checkpoint。Ctrl+C 或 SIGTERM 在更新边界保存并退出。Resume 校验原始任务、动作、坡度课程、构型库、环境数和 PPO 配置，恢复课程信用并据此开启新回合。旧单 Head checkpoint 继续由原入口评估。

## 测试结果

| 验证 | 结果 |
|---|---|
| 完整 CPU 回归 | 78 通过、12 个 CUDA 测试跳过 |
| 15°、30°、60°、90°实际 MuJoCo 交接 | 普通远起点为 Loco，四足墙前起点在几何合格时直接 Mani。将测试世界放到接管线后通过 3 步确认。偏航 35° 和横向偏离 0.24 m 均阻止交接 |
| 交接物理连续性 | 在实际 MuJoCo 步进中对照延迟一步的世界，交接时 qpos、qvel、上一目标和五帧历史一致。首个 Mani 动作的物理动作率项及目标跳变统计与目标差一致 |
| PPO 数学 | Gaussian 概率、两组方差及 Actor 梯度隔离、Value 路由、分组归一化和损失、空 Head 的 Adam 隔离、跨交接 GAE 和真实 timeout terminal Head 均通过 |
| 真实物理 PPO | MuJoCo CPU 32 世界 × 32 控制步 × 3 次更新。每轮 Mani 样本数 224／224／200，约占 19.5–21.9%。Actor 和 Critic 两个主干、四个 Head 和两个探索参数向量均更新，数值有限 |
| 恢复 | CPU 16 世界完整 PPO 更新后写入编号 checkpoint，严格检查错误规模，恢复模型、优化器和课程张量后继续更新 |
| 完整坡度 | mjwarp 动态坡面 reset 验证了 15°→90° 独立晋级、两次成功、失败保留信用、最高级封顶和 20° 的 checkpoint 中途信用恢复 |
| CUDA 回归 | 初次 90 项通过，补跑了先前跳过的 12 项 CUDA 测试。新增 4 个 GPU 交接坡度、GPU 交接超时和时间 checkpoint 测试后，共 96 项通过 |
| 4096 世界 mjwarp | 通过 3 次完整更新并 Resume 至第 4 次。每次 131,072 条 transition、5 epochs、每 epoch 128 个 minibatch。两套主干、四个 Head 和两组探索尺度均更新，接触容量溢出 0 |

RTX 4070 SUPER 上前三次更新的物理采集速度为 12,439–12,645 transitions/s，PPO 优化 2.13–2.20 秒，完整更新 12.51–12.75 秒，端到端 10,282–10,476 transitions/s（训练更新本身）。进程显存以 NVML 约 0.3 秒间隔采样，包含 Warp 的观测峰值为 2,414 MiB，设备总量观测峰值为 2,858 MiB。前三轮实际 Mani Head 样本占 24.75–25.12%；Loco KL 为 0.0057–0.0100，Mani KL 为 0.0094–0.0136。CUDA 12.2 驱动使用 mjwarp eager 执行。 [逐轮日志摘要](../results/push_elevator_dual_head_ppo/validation.json)

原定 240 分钟的训练于 2026-12-10 22:26:54（UTC+8）启动，使用提交 `bfee8276bd837a10b4d9b5a7ff4644718598c503`、tmux 会话 `go2-ppo-dual-head-240m`、原始 PID `162106`。首轮已按 4,096 世界运行并保存 checkpoint。独立日志目录为 `logs/go2_ppo_dual_head_240min`，`resolved.json` 记录实际配置和从零初始化。启动记录及控制台在 `logs/go2_ppo_dual_head_240min_launch`。收到用户要求后，该进程在第 37 次更新平稳退出，累计 463.65 秒。保留 `checkpoint_000037.pt` 和最新 checkpoint，确认训练及后台评估进程均已退出。正式训练完成后的评估和完整复盘等待用户明确启动后执行。

32 世界短测权重的 15° 确定性回放中，普通和墙前各检查 8 个世界、2 秒。普通组尚未走到切换线，墙前组全部使用合格的直接 Mani 起步，双足区内承载与稳定成功均为零。工作重点仍是从零学习全向行走、动态交接和区域承载。确定性短测还无法估计学习后的切换跳变、切换后 0.5 秒内跌倒率或实际高坡度晋级能力。 [短测日志摘要](../results/push_elevator_dual_head_ppo/validation.json)

Play 使用白色实机、透明度 0.35 的青色 Ghost、绿色支撑区域、黄色按钮区域和青色接管边界。实机上方的青色 LOCO、紫色 MANI 随路由变化，画面仅使用渲染几何。 `G` 切换 Ghost，`M` 切换目标与接管标记，空格暂停。运行中每秒和切换帧输出任务、Head、距离及偏差、探索尺度、前足载荷和支撑情况。 [15° 普通起点](../results/push_elevator_dual_head_ppo/play_15deg.png) · [30° 墙前起点](../results/push_elevator_dual_head_ppo/play_30deg.png) · [60° 普通起点](../results/push_elevator_dual_head_ppo/play_60deg.png) · [90° 墙前起点](../results/push_elevator_dual_head_ppo/play_90deg.png)

`mani/head_switch_rate` 以从 Loco 开始的已结束 Mani 回合为分母。直接 Mani 起步单独记录。交接后及 0.5 秒内跌倒率以真实发生交接的已结束回合为分母。目标跳变则比较每次动态交接的首个 Mani 动作与紧邻物理目标。 `head/*_samples` 和 `head/*_sample_fraction` 按每条 transition 实际用于动作采样的 Head 计数。

## 命令

以下命令可以从任意目录执行。正式 `--minutes 240` 是累计训练预算。收到明确启动指令后运行。Fresh Train 使用独立的新目录，Resume 使用已有的第 37 次 checkpoint。

```bash
ROOT=/home/yifeiy/ws_supermimic_push_elevator
PY=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
RUN="$ROOT/logs/go2_ppo_dual_head_240min"
export PYTHONPATH="$ROOT/src" OMP_NUM_THREADS=2

go2_dual() {
  "$PY" -m supermimic.push_elevator.ppo_dual_head_cli "$@"
}

# Fresh Train
go2_dual train --backend mjwarp --envs 4096 --minutes 240 --log-dir "${RUN}_fresh"

# Resume
go2_dual train --resume "$RUN/checkpoint.pt" --minutes 240 --log-dir "$RUN"

# Play
MUJOCO_GL=glfw go2_dual play "$RUN/checkpoint.pt" --slope 15 --reset standing
MUJOCO_GL=glfw go2_dual play "$RUN/checkpoint.pt" --slope 90 --reset wall_front

# Evaluate
go2_dual evaluate "$RUN/checkpoint.pt" --slope 15 --envs 32 --seconds 10
go2_dual evaluate "$RUN/checkpoint.pt" --loco --envs 8 --seconds 5

# TensorBoard
"$PY" -m tensorboard.main --logdir "$RUN" --host 127.0.0.1
```

可把 `$RUN/checkpoint.pt` 换成当前本地的短测权重 `$ROOT/logs/dual_head_checks.QRvr6L/cpu/checkpoint.pt` 来查看 Play。录制可加 `--headless --screenshot <PNG>` 或 `--headless --video <MP4>`。坡度参数仅出现在评估和播放入口。

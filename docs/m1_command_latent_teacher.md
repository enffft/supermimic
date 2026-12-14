# CoMotive M1 Command–Latent Teacher

Command–Latent Teacher 使用现有物理参考和冻结的本体动力学网络。实现与首次 smoke test 记录于 `40009914e6dfbacdc4a6ee0d02e8a6a6a8387cc0`。本轮正式实验目录为 `logs/m1_multiball/command_latent.uoRAqiGr/`。冻结的 Controller 和 Dynamics checkpoint 分别为 `logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt` 和 `logs/m1_multiball/learned_dynamics.c0ZwdiEw/fit/frame/best.pt`。

## 推理与执行合同

```mermaid
flowchart LR
    R[门控后的 Reference Motion] --> C[17D Command]
    R --> E[Reference Encoder]
    S[当前物理状态] --> E
    S --> O[100D Decoder Observation]
    E --> Z[64D Motion Latent]
    C --> A[Action Decoder]
    Z --> A
    O --> A
    A --> M[23D 完整运动目标]
    S --> D[冻结的 51D Dynamics Network]
    D --> F[18D 等效前馈]
    M --> P[共享动作合成与限幅]
    F --> P
    P --> X[Motor23 / MuJoCo]
```

| 接口 | 维度 | 内容 |
| --- | ---: | --- |
| Decoder 本体 | 51 | 沿用已验证 Dynamics 本体顺序与物理单位，包括投影重力、机身坐标系的线/角速度、腿臂关节、轮速和对称夹爪 |
| 执行历史 | 23 | 上一步送入 MuJoCo 的归一化 Motor23，完整出生时由原 reset 清零 |
| 交互观测 | 26 | 地面以上机身高度 1，TCP 相对机身位置/Rotation6D/相对平移速度 12，球相对机身位置与平移速度 6，篮筐沿中心相对位置与半宽、球半径、沿高 7 |
| Explicit Command | 17 | 参考 heading 系的 `vx,vy,wz`，地面以上机身高度，参考机身系的投影重力，参考机身系的 TCP 相对位置与 Rotation6D，对称夹爪开度 |
| Motion Latent | 64 | 6 × 42D 参考特征，采样偏移 `[0,2,5,10,20,35]`，经 MLP 252 → 192 → 128 → 64 和 tanh |
| 完整运动目标 | 23 | 腿 12D 位置、轮 4D 速度、臂 6D 位置、夹爪 1D 对称开度 |

原 Controller 的 93D 观测和 4D 任务目标用于其专家查询。Student 的 122D 观测还包含物理交互阶段与事件编码。新接口保留物理坐标、上一执行动作以及可感知的球和篮筐几何，100D 观测由 `physical_observation` 独立计算。编码器复用历史 252D 特征中的相对底盘位姿、局部速度、关节姿态及相对 TCP 误差。可选的 `--warm-encoder` 仅初始化兼容的参考编码器。Decoder MLP 为 181 → 256 → 192 → 128 → 23。

Command 的平面速度用 m/s，角速度用 rad/s，高度、TCP 位置、夹爪开度用 m，Rotation6D 与投影重力无量纲。其固定尺度为 `[0.6,0.4,1.2,0.15,1,1,1,0.5,0.5,0.5,1,1,1,1,1,1,JAW_TRAVEL/2]`，高度以 0.35 m 居中，夹爪以行程中点居中。有效归一化输入范围为 ±15。机身重力方向与 Rotation6D 的原始分量限制在 ±1。观测前 51D 使用冻结 Dynamics 的归一化参数，其他部分使用代码中的固定物理尺度。归一化、动作中心和界限随 checkpoint 保存。

完整动作以已验证的出生姿态和零轮速为固定中心，夹爪以行程中点为中心。tanh 的正负半轴各按中心到对应既有执行器边界的距离缩放。合成复用 `compose_motion`，腿与臂加一次 `τ_ff/Kp` 后按原物理界限投影。学到的前馈延续 ±0.22 rad 的等效偏移限制。参考时钟只在仿真门控和编码器侧使用。未来 Student 直接调用 `actor.decoder(observation, command, latent)`、冻结 `DynamicsNetwork` 与 `compose_motion`。独立接口测试没有构造 MotionBank。评估 trace 可同时保存目标球、Decoder 观测、Command、latent、motion、独立前馈及实际 Motor23。

## BC 标签及训练

`prepare` 重放历史物理事件的门控，用上阶段通过校验的查询帧做对拍。读取实际物理状态与扰动后的上一帧执行动作，以 Controller 同一时刻未扰动的 Motor23 作监督。先把 Motor23 转回 SI，腿、臂扣除冻结网络产生的 `τ_ff/Kp`，再投影到合法运动空间。轮速和夹爪保留专家目标。逐关节组统计反解越界比例与合成后重建误差。已有档案保持布局级训练、验证、测试划分。标签保存为可 mmap 的分片。

默认 BC 25 epochs、AdamW 3e-4、batch 4096、每 epoch 至多按档案分片占比采样 200 万帧。运动目标和 Motor23 的 SmoothL1 各取四个控制组的等权平均，组内尺度分别为腿 0.10 rad、轮 1.5 rad/s、臂 0.10 rad、夹爪 5 mm。两项损失权重为 1:1。每 5 epochs 在固定开发验证布局从出生回放一次。checkpoint 选择依次比较完整成功、落框、真实抬升、真实接触、跌倒及 TCP 跟踪。最终固定 20 场和随机 40 场用于配对回归。

归档共 14,033,410 帧。25 帧来自同一个标准扰动四球训练场景的已排除尾段。对保留的 14,033,385 帧逐一重放物理门控，查询帧与验证档案一致。监督数据分片共 24.31 GB，逐分片检查维度和有限值。固定 20 场和随机 40 场与归档的 1,000 个布局均无重叠。

| 分区 | 布局 | 干净帧 | 轻度扰动帧 | 标准扰动帧 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 | 800 | 4,013,470 | 4,005,256 | 3,998,019 | 12,016,745 |
| 验证 | 100 | 507,132 | 507,141 | 500,529 | 1,514,802 |
| 保留测试 | 100 | 501,838 | 0 | 0 | 501,838 |

| 动作组 | 全数据合法运动目标范围 | 反解越界帧 | Motor23 重建最大误差（归一化） | 最大误差（物理单位） |
| --- | --- | ---: | ---: | ---: |
| 腿 | −2.801 至 2.339 rad | 24,779（0.1766%） | 9.515e-3 | 0.04392 rad |
| 轮 | −5.425 至 7.405 rad/s | 0 | 0 | 0 rad/s |
| 臂 | −2.518 至 3.108 rad | 0 | 1.788e-7 | 4.591e-7 rad |
| 夹爪 | 0.02209 至 0.05000 m | 0 | 1.192e-7 | 2.980e-9 m |

腿部有 24,768 帧的重建误差超过归一化阈值 2e-6，占 0.1765%。这些样本使用执行边界内的最近运动目标。每分区和关节的范围记录于 `data_audit.json`。

## DAgger 与 PPO

DAgger 主物理环境由新 Teacher 执行，按控制前状态复制短程影子环境。冻结 Controller 用相同参考进度及执行历史产生专家命令。在影子环境短程验证成功或跟踪恢复后才接收标签。快照保存完整 qpos、qvel、目标门控、最后动作、CONNECT 激活位及锚点，并延续越沿与碰篮奖励状态。影子控制步不进入 PPO 数据或新 Teacher 的成功率。纠错拟合混入最多 20% 新样本，单 epoch 的纠错重采样预算为接收样本数的四倍。短轮默认覆盖 0–3 秒，可把窗口扩大至 10 秒。

PPO 复用既有真实采集器、独立 Critic、PhysicalTeacherReward 和优化器更新。默认 1024 × 64 控制步、3 epochs、8 minibatches、Actor/Critic 学习率 8e-5 / 3e-4、γ 0.99、λ 0.95、clip 0.2、value weight 0.04。保存 raw Gaussian 样本和 old log probability，并在每次更新前重算核对。任务等待失败作终止，外部 episode 上限从 reset 前状态 bootstrap，多球切换延续回报。探索 std 按 BC 输出的中位 tanh 局部斜率校准，限制为 0.001–0.25，采集日志包含与同一状态确定性目标相比的实际执行探索 RMS。

初始约 50% 从完整出生开始，25M 步前线性提高到 90%。其余使用原抓前 RSI，有可靠影子快照时优先从真实快照初始化。BC auxiliary 权重默认 0.01，至 10M 控制步线性衰减为零。每轮首个 minibatch 测量 PPO 策略梯度和加权 BC 梯度。单 seed 上限 50M 真实控制步，可同时设置优化阶段墙钟预算。初始化权重先完整闭环评估、保存并进入最优比较。每 25 iterations、预算终点以及开发集改善时独立保存。2M、10M、25M 和预算终点做开发集回放。PPO 恢复保存 Actor/Critic、优化器、采样 RNG、活动物理状态、奖励计数与资产指纹。原生 MuJoCo 接触求解器的内部 warm start 不在 checkpoint 中，恢复验证检查的是物理状态和接续训练。

## 已验证的结果

| 检查 | 本轮实测 |
| --- | --- |
| 定向单元及回归测试 | 18 项通过，包括独立 Decoder 调用、旧执行投影、逆解不可达样本、PPO 原始动作概率和截断 bootstrap |
| 历史档案标签 smoke | 64 训练帧与 64 验证帧，最大归一化 Motor23 重建误差 2.98e-8，样本内四组均无反解越界 |
| CPU / CUDA BC | 每端一个监督优化器更新和 4 场 16 步开发回放 |
| DAgger | 4 场各 8 步，保留 16/16 次影子专家查询，完成一次混合监督更新 |
| CPU / CUDA PPO | 每端 32 个真实控制步、2 次更新，编码器和 Decoder 梯度非零，Dynamics 参数逐张量相同 |
| PPO checkpoint | CPU 从 32 步恢复并继续至 64 步，累计 4 次更新 |
| 多球切换 | 2、3、4 球任务均完成真实篮底支撑触发的换球，换球步骤未改写物理状态 |
| CONNECT 快照 | 原 Controller 在第 401 步产生激活约束。恢复后继续执行相同命令，一步后的 qpos/qvel 最大差分别为 9.54e-7、3.22e-6 |
| 1024 环境 | 单次 65,536 步采样，约 1.8 万步/s，0 次优化器更新 |
| 录像与诊断 | 1 场 50 步独立回放，输出实际和参考录像、轨迹与控制曲线 |

既有对照在同一抓后 CONNECT 辅助协议下分别为 B 表 60/60 抬升、58/60 完整成功、148 次稳定落框，以及单帧 Dynamics 60/60、59/60、148。这些基线来自外部固定 20 场和随机 40 场。正式训练使用验证分区中的 8 个开发布局选择权重，每种球数各 2 场，从完整出生启动。[上一阶段闭环基线](m1_learned_dynamics_compensation.md)

Smoke 产物目录为 `logs/m1_multiball/command_latent_smoke.v5O5tIbL/`，接口验证录像位于 `video_release/actual.mp4`。

## 正式 BC 和在线纠错

BC 用 Controller 编码器权重初始化兼容的 Reference Encoder。25 轮约耗时 22 分钟，累计抽样 50,000,000 帧次并执行 12,475 次优化器更新。按四组等权平均的验证 Action SmoothL1 从 0.008029 降至 0.000464，Motor SmoothL1 从 0.008031 降至 0.000465。

| BC epoch | 首球双指接触 | 首球抬升 | 完成 | 稳定落框 | 跌倒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 0/8 | 0/8 | 0/8 | 0 | 8 |
| 10 | 0/8 | 0/8 | 0/8 | 0 | 7 |
| 15 | 0/8 | 0/8 | 0/8 | 0 | 5 |
| 20 | 0/8 | 0/8 | 0/8 | 0 | 6 |
| 25 | 0/8 | 0/8 | 0/8 | 0 | 6 |

闭环选择第 15 轮 `bc/best.pt`。出生后前 1 秒能短时跟踪参考，Base XY、Yaw 和 TCP 的逐场 RMSE 中位数分别为 11.4 mm、0.0071 rad 和 13.5 mm。前 3 秒对应数值升至 40.7 mm、0.1674 rad 和 116.8 mm。前 5 秒中位数为 57.9 mm、0.2159 rad 和 176.8 mm，较早结束的场景以实际有效帧统计。首球最小 TCP 距离的逐场中位数为 1.343 m，开发场景在接近阶段跌倒或等待抓取超时。

第 5 轮权重的同状态对拍显示，第 1 秒 Motor23 腿部和轮速目标 RMSE 在专家实际状态上为 0.00739 rad 和 0.0551 rad/s，在自身闭环状态上升至 0.03257 rad 和 1.247 rad/s。两组的腿臂与轮速通道在该窗口均未触及 tanh 饱和阈值，夹爪处于全开边界。全量反解、控制接口重建以及专家状态上的误差验证支持继续使用现有架构做物理 PPO。BC 权重当前缺乏独立抓取能力，冻结 Decoder 并进入 Student 蒸馏仍需通过正式闭环验证。[逐场结果和对拍记录](results/m1_command_latent/)

根据接近阶段的失稳窗口，从 160 个训练布局采集一轮 DAgger。每场最多执行 300 步，在存活时每 2 步查询一次 Controller。影子物理恢复验证保留 11,770 / 17,855 条查询标签，通过率 65.92%。纠错拟合 5 轮共执行 515 次更新。每轮抽样 376,640 帧次，其中 47,080 帧次来自通过验证的在线数据，占 12.5%。

在同一 8 场开发验证上，DAgger 将首球真实双指接触从 0 提到 6 场，首球真实抬升从 0 提到 4 场，跌倒从 5 减到 0。首球最小 TCP 距离的中位数从 1.343 m 降至 11.6 mm。完整成功和落框仍为 0，4 场在抬升后发生辅助掉球，其余 4 场分别在抓取或抬升环节超时。这是继续用实际物理 PPO 优化的依据。

## PPO 启动复核

正式训练以 `dagger/best.pt` 初始化，设置约 90 分钟墙钟预算和 5,000 万控制步上限。训练使用 1,024 个真实 MuJoCo 环境和冻结的单帧 Dynamics。独立从出生评估 `ppo/initial.pt` 时，8 场有 6 场真实双指接触、4 场抬升、2 场跌倒、0 场完成。该评估的动力学推理在 CPU，DAgger 训练内验证在 CUDA。两次回放的抓取和抬升计数一致，跌倒计数有差异。

首轮完成 65,536 个物理控制步和 24 个优化器更新，采样速度 17,716 步/s。原始动作的对数概率最大重算差为 4.12e-4，Encoder 和 Decoder 的平均梯度范数分别为 1.192 和 18.710。首个 minibatch 的 PPO 策略梯度范数为 74.809，乘上 0.01 权重后的 BC 梯度范数为 0.00393。初始化权重已纳入后续闭环最优比较。代码回归 18 项通过。

训练入口日志为 `ppo.log`，逐轮监控为 `ppo/training.jsonl`。[阶段数值摘要](results/m1_command_latent/launch_summary.json) · [BC 训练曲线](results/m1_command_latent/bc_training.png)

## 最终 PPO 与闭环结果

PPO 完成了 741 轮、48,562,176 个进入更新的物理控制步和 17,784 次优化器更新，用时约 68 分 45 秒，采样吞吐中位数为 14,856 步/s。下一批动作对数概率最大重算差为 0.00200653，超过 0.002 阈值，训练在该批更新前中止。最后一份周期权重为 `ppo/teacher_725.pt`，对应 47,513,600 步。`ppo/best.pt` 与 `ppo/initial.pt` 的 SHA-256 相同，均保存第 0 步的 DAgger 初始化。

| 开发评估权重 | 首球双指接触 | 首球抬升 | 完整成功 | 跌倒 |
| --- | ---: | ---: | ---: | ---: |
| 初始化 | 6/8 | 4/8 | 0/8 | 2 |
| 2.03M 步 | 0/8 | 0/8 | 0/8 | 8 |
| 10.03M 步 | 0/8 | 0/8 | 0/8 | 0 |
| 25.03M 步 | 0/8 | 0/8 | 0/8 | 0 |
| 47.51M 步 | 0/8 | 0/8 | 0/8 | 8 |

配对评估使用固定 20 场和随机 40 场，逐场参考和布局 ID 与原 Controller 完全相同。各组从完整出生起步，使用抓后 CONNECT 辅助协议。10.03M 是开发评估中排名最高的已更新权重。

| 策略 | 首球双指接触 | 首球抬升 | 完整成功 | 稳定落框 | 跌倒 | 掉球 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Controller + B 表 | 60/60 | 60/60 | 58/60 | 148 | 0 | 0 |
| Controller + Dynamics | 60/60 | 60/60 | 59/60 | 148 | 0 | 0 |
| Teacher BC | 0/60 | 0/60 | 0/60 | 0 | 46 | 0 |
| Teacher DAgger / PPO 初始化 | 48/60 | 40/60 | 2/60 | 4 | 3 | 37 |
| Teacher PPO 10.03M | 0/60 | 0/60 | 0/60 | 0 | 0 | 0 |
| Teacher PPO 47.51M | 0/60 | 0/60 | 0/60 | 0 | 60 | 0 |

| 策略 | Base XY RMSE，mm | Yaw RMSE，rad | TCP RMSE，mm | 腿 / 臂 RMSE，rad | 轮心 RMSE，mm | 侧滑，mm/s | 腿臂加速度，rad/s² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Controller + B 表 | 33.5 | 0.049 | 41.5 | 0.041 / 0.048 | 22.7 | 9.7 | 4.84 |
| Controller + Dynamics | 35.4 | 0.051 | 41.5 | 0.042 / 0.049 | 23.0 | 9.9 | 5.18 |
| Teacher BC | 108.0 | 0.191 | 217.5 | 0.193 / 0.227 | 79.8 | 67.2 | 25.91 |
| Teacher DAgger / PPO 初始化 | 43.0 | 0.076 | 48.3 | 0.056 / 0.056 | 26.5 | 18.1 | 7.67 |
| Teacher PPO 10.03M | 376.4 | 0.258 | 466.5 | 0.298 / 0.441 | 129.8 | 50.1 | 24.87 |
| Teacher PPO 47.51M | 84.1 | 0.208 | 715.7 | 1.078 / 0.947 | 387.1 | 121.0 | 142.20 |

上表是逐场指标的中位数，按各自实际终止时刻计算。47.51M 权重的跌倒时间中位数为 0.66 秒。10.03M 权重的 60 场均在抓取等待超时。第 0 步权重的两场完整成功均为单球，全部四次落框均来自随机集。独立 100 场上，第 0 步权重取得 86 次首球接触、67 次抬升、2 场完整成功、2 次稳定落框、3 场跌倒和 65 场掉球。

DAgger 恢复了接近和部分首球抬升能力，持球仍是主要失败环节。PPO 的首轮 approximate KL 为 10.389、clip fraction 为 95.81%，全程中位数分别为 9.348 和 95.12%。2.03M 步时已有明显的任务回归，远早于日志概率校验触发。当前 PPO 配置未保住初始化技能，尚未达到冻结 Decoder 供 Student 使用的闭环门槛。下轮应先验证小幅 PPO 更新能否维持 DAgger 的跟踪与抓取技能。[最终数值摘要](results/m1_command_latent/final_summary.json) · [逐场记录](results/m1_command_latent/final_scenes.json) · [PPO 训练曲线](results/m1_command_latent/ppo_training.png)

单球参考 `e7eaee7d9066-ff576bae4ca8-1-00000000000b2784` 的实际和参考录像、轨迹与控制曲线位于本次实验的 `result_play/`。同一场景中 Controller + Dynamics 与 DAgger 初始化完整完成，BC 与 47.51M PPO 权重跌倒。

## 复现命令

先执行环境设置。所有路径以工作区根目录为起点。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
cli=(python scripts/m1_command_latent.py)
controller=logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt
dyn_run=logs/m1_multiball/learned_dynamics.c0ZwdiEw
clean=logs/m1_multiball/student_bc.VE5O70DU/demos
base=(--controller "$controller" --dynamics "$dyn_run/fit/frame/best.pt")
run=$(mktemp -d logs/m1_multiball/command_latent.XXXXXXXX)
```

以下是有界 smoke 命令。

```bash
"${cli[@]}" prepare "${base[@]}" --labels "$dyn_run/labels" --smoke --output "$run/data"
"${cli[@]}" fit "${base[@]}" --clean "$clean" --data "$run/data" --smoke --output "$run/bc"
"${cli[@]}" dagger "${base[@]}" --clean "$clean" --weights "$run/bc/best.pt" --smoke --output "$run/queries"
"${cli[@]}" ppo "${base[@]}" --clean "$clean" --data "$run/data" --smoke \
  --initialize "$run/bc/best.pt" --rsi "$run/queries/snapshots.pt" --episode-limit 5 --output "$run/ppo"
"${cli[@]}" ppo "${base[@]}" --clean "$clean" --data "$run/data" --smoke \
  --resume "$run/ppo/final.pt" --rsi "$run/queries/snapshots.pt" --episode-limit 5 --output "$run/resume"
"${cli[@]}" ppo "${base[@]}" --clean "$clean" --data "$run/data" --benchmark --device cpu \
  --initialize "$run/bc/best.pt" --output "$run/benchmark"
python -m pytest -q tests/test_m1_command_latent.py tests/test_m1_learned_dynamics.py \
  tests/test_m1_dynamics_prior_ppo.py tests/test_m1_student_bc.py tests/test_m1_dynamic_multiball.py
```

以下命令复现正式实验。在另一个空运行目录执行。

```bash
run=$(mktemp -d logs/m1_multiball/command_latent.XXXXXXXX)
"${cli[@]}" prepare "${base[@]}" --labels "$dyn_run/labels" --output "$run/data"
"${cli[@]}" fit "${base[@]}" --clean "$clean" --data "$run/data" --warm-encoder --output "$run/bc"
"${cli[@]}" dagger "${base[@]}" --clean "$clean" --weights "$run/bc/best.pt" \
  --per-count 40 --steps 300 --query-every 2 --recovery-steps 12 --output "$run/queries"
"${cli[@]}" fit "${base[@]}" --clean "$clean" --data "$run/data" \
  --initialize "$run/bc/best.pt" --online "$run/queries" --epochs 5 --samples 376640 --output "$run/dagger"
ppo_args=(--clean "$clean" --data "$run/data" --online "$run/queries" --rsi "$run/queries/snapshots.pt")
"${cli[@]}" ppo "${base[@]}" "${ppo_args[@]}" --initialize "$run/dagger/best.pt" \
  --max-minutes 90 --max-steps 50000000 --output "$run/ppo"
```

如纠错阶段无可信快照，使用 BC 或有效纠错权重进入 PPO，省略 `--rsi`。正常续训用 `--resume "$run/ppo/teacher_<iteration>.pt"` 替换 `--initialize`，使用同一数据和参数、新输出目录。

```bash
fixed=()
random=()
random_root=logs/m1_multiball/teacher_full_residual_dynamic_bank_240min/eval_final.4Mudn8Jl
for count in 1 2 3 4; do
  fixed+=(--bank "logs/m1_multiball/eval_$count")
  random+=(--bank "$random_root/random_$count")
done
for stage in bc dagger ppo; do
  for split in fixed random; do
    if [[ "$split" == fixed ]]; then banks=("${fixed[@]}"); else banks=("${random[@]}"); fi
    "${cli[@]}" evaluate "${base[@]}" "${banks[@]}" --weights "$run/$stage/best.pt" \
      --output "$run/eval_${stage}_$split" --save-traces
  done
done
"${cli[@]}" evaluate "${base[@]}" --demo-test "$clean" --weights "$run/ppo/best.pt" \
  --output "$run/eval_test"
MUJOCO_GL=egl MPLBACKEND=Agg "${cli[@]}" evaluate "${base[@]}" --weights "$run/ppo/best.pt" \
  --bank logs/m1_multiball/eval_1 --reference e7eaee7d9066-31e0539b3332-1-00000000000163e1 \
  --video --output "$run/play"
ffplay "$run/play/actual.mp4"
```

配对结果中的已更新 PPO 权重为 `ppo/step_10027008.pt` 和 `ppo/teacher_725.pt`。替换上面评估命令的 `--weights` 并新建输出目录即可复测。代表场景的 `--bank` 为 `"$random_root/random_1"`，`--reference` 为 `e7eaee7d9066-ff576bae4ca8-1-00000000000b2784`。

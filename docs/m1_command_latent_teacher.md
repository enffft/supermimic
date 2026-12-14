# CoMotive M1 Command–Latent Teacher

本次完成实现、单元测试和有限 MuJoCo smoke test。全量标签准备、正式 BC、纠错训练、PPO 和最终配对评估等待训练启动指令。现有 Controller 和 Dynamics checkpoint 分别为 `logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt` 和 `logs/m1_multiball/learned_dynamics.c0ZwdiEw/fit/frame/best.pt`。开工时分支位于 `99b5cfeed0938fd945d49f11281afe23cc4e52d6`，历史示教和 14,033,410 帧门控对拍档案可读取。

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

## DAgger 与 PPO

DAgger 主物理环境由新 Teacher 执行，按控制前状态复制短程影子环境。冻结 Controller 用相同参考进度及执行历史产生专家命令。在影子环境短程验证成功或跟踪恢复后才接收标签。快照保存完整 qpos、qvel、目标门控、最后动作、CONNECT 激活位及锚点，并延续越沿与碰篮奖励状态。影子控制步不进入 PPO 数据或新 Teacher 的成功率。纠错拟合混入最多 20% 新样本，单 epoch 的纠错重采样预算为接收样本数的四倍。短轮默认覆盖 0–3 秒，可把窗口扩大至 10 秒。

PPO 复用既有真实采集器、独立 Critic、PhysicalTeacherReward 和优化器更新。默认 1024 × 64 控制步、3 epochs、8 minibatches、Actor/Critic 学习率 8e-5 / 3e-4、γ 0.99、λ 0.95、clip 0.2、value weight 0.04。保存 raw Gaussian 样本和 old log probability，并在每次更新前重算核对。任务等待失败作终止，外部 episode 上限从 reset 前状态 bootstrap，多球切换延续回报。探索 std 按 BC 输出的中位 tanh 局部斜率校准，限制为 0.001–0.25，采集日志包含与同一状态确定性目标相比的实际执行探索 RMS。

初始约 50% 从完整出生开始，25M 步前线性提高到 90%。其余使用原抓前 RSI，有可靠影子快照时优先从真实快照初始化。BC auxiliary 权重默认 0.01，至 10M 控制步线性衰减为零。单 seed 上限 50M 真实控制步，每 25 iterations、结束以及开发集改善时独立保存。2M、10M、25M 和预算终点做开发集回放。PPO 恢复保存 Actor/Critic、优化器、采样 RNG、活动物理状态、奖励计数与资产指纹。原生 MuJoCo 接触求解器的内部 warm start 不在 checkpoint 中，恢复验证检查的是物理状态和接续训练。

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

这些结果用于验证训练与执行链路。正式 BC、DAgger、PPO 的任务成功率、学习曲线和配对指标尚无数据。既有对照在同一抓后辅助协议下分别为 B 表 60/60 抬升、58/60 完整成功、148 次稳定落框，以及单帧 Dynamics 60/60、59/60、148。开发验证从出生开始，正式评估还可选用归档的独立 100 场布局。[上一阶段闭环基线](m1_learned_dynamics_compensation.md)

Smoke 产物目录为 `logs/m1_multiball/command_latent_smoke.v5O5tIbL/`，短权重位于 `cpu_fit/best.pt`、`dagger_fit_release/best.pt`、`cpu_ppo_release/final.pt`，录像位于 `video_release/actual.mp4`。这些短权重仅用于验证接口。正式最优 checkpoint 待训练后确定。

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

以下是正式启动命令，等待用户授权。在另一个空运行目录执行。

```bash
run=$(mktemp -d logs/m1_multiball/command_latent.XXXXXXXX)
"${cli[@]}" prepare "${base[@]}" --labels "$dyn_run/labels" --output "$run/data"
"${cli[@]}" fit "${base[@]}" --clean "$clean" --data "$run/data" --warm-encoder --output "$run/bc"
"${cli[@]}" dagger "${base[@]}" --clean "$clean" --weights "$run/bc/best.pt" \
  --steps 150 --output "$run/queries"
"${cli[@]}" fit "${base[@]}" --clean "$clean" --data "$run/data" \
  --initialize "$run/bc/best.pt" --online "$run/queries" --epochs 5 --output "$run/dagger"
ppo_args=(--clean "$clean" --data "$run/data" --online "$run/queries" --rsi "$run/queries/snapshots.pt")
"${cli[@]}" ppo "${base[@]}" "${ppo_args[@]}" --initialize "$run/dagger/best.pt" --output "$run/ppo"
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

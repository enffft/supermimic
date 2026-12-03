# M1 Tracker 步态与抓取优化

本轮基于第 2556 次更新的 Stage 1 Tracker，针对接地侧滑转向和单指擦球加入六处修改。基线完整起点评估有 14/30 个场景发生首次接触，真实双指抓持、抬升、持球 2 秒均为 0。上轮 2,854 个参考对角摆动帧中，实机仿真没有出现双轮同时离地超过 15 mm 的帧。[原始分析与审计](M1_TRACKER_TURNING_REWARD_ANALYSIS.md)

## A. 六项修改

| 项目 | 实现 | 参数与约定 |
| --- | --- | --- |
| L1 步态输入 | `read_reference`、`gait_timing`（[ball_reference.py](../src/supermimic/sugarv2/ball_reference.py)），`load_gait`、`gait_condition`（[ball_manipulation.py](../src/supermimic/sugarv2/ball_manipulation.py)），`CommandTracker.forward`（[hierarchical.py](../src/supermimic/sugarv2/hierarchical.py)） | 150 条 NPZ 的接触矩阵均为 `bool[T,4]`，相位字段为 `<U7[T,4]`（`STANCE`、`ROLLING`、`SWING`），高度为 `float64[T,4]`，单位 m，参考峰值 54.7 mm。轮序是 FAR、FBL、RAR、RBL，两组对角轮是 FAR/RBL 与 FBL/RAR。由原摆动起落点生成局部相位，两组分别从 0、0.5 起步。保留起落边界和至多 5 帧的相邻交替换撑段，其他四轮支撑时相位编码为 `[0,1]`。接触标签取目标时刻左帧，连续相位按环插值，摆动高度线性插值。 |
| L2 支撑与摆动 | `UniLabBallEnv.wheel_state`（[ball_unilab.py](../src/supermimic/sugarv2/ball_unilab.py)）和 `BallManipulation.gait_rewards` | 启用段内支撑得分权重 0.6，支撑饱和尺度 40 N、卸载尺度 15 N。机器人模型质量 47.28 kg，静态均分轮载约 116 N。摆动高度权重 0.5、误差尺度 20 mm，按参考摆动轮平均。 |
| L3 带载侧滑 | `UniLabBallEnv.wheel_state` 和 `BallManipulation.gait_rewards` | 求各真实接触点的轮体材料速度，投影到水平轮轴，再按法向载荷平均。惩罚权重 0.5、尺度 0.09 m/s，缩放后夹在 0–2。 |
| M1 近场 TCP | `BallManipulation.tcp_targets`、`observations`、`reward_groups` | 从目标帧 TCP 姿态与球心提取工具坐标偏移，以实际球心和下发的 Body Frame 姿态求位置。30 → 10 cm 用 smoothstep 增强修正，修正长度上限 15 cm，并投影回原命令范围。准备开始后跨 5 个参考帧平滑进入。稳定双指抓持后固定末次球心，以 5 个控制步淡出至抬升参考。 |
| M2 夹爪前馈 + 残差 | `BallManipulation.step`、`reset_reference` 和 `UniLabBallEnv.step` | 反归一化实际发送命令的索引 15，加上 `0.010 m × tanh(raw_action[22])`，夹在 0–0.050 m，两个夹指使用同一目标。完整起点与 RSI 根据当前夹指位置和预览夹爪命令初始化残差历史。PSPI 复用新契约的真实残差历史。 |
| M3 精细 TCP 对中 | `BallManipulation.load_gait`、`reward_groups` | 权重 1.0，工具坐标球心误差尺度 25 mm。目标取 `grasp_end` 的 TCP→球心偏移，150 条近似为零，计算仍保留原几何。仅在准备至闭爪节点且首次稳定抓持之前计分。 |

轮地测量由原场景加传感器片段提供。批量读 MuJoCo 最后物理子步的轮地接触坐标力、世界系触点以及轮碰撞几何的世界位姿与速度。水平地面的压缩法向力等于 (F_z) 的大小。离地高度按圆柱最低点计算，含半径、半宽和轮轴倾斜。侧滑使用线速度与 `ω × r` 的和，按真实接触力加权。每控制步通过同一 UniSim host bridge 读回，新增测量不需要逐环境调用 `mj_forward`。

步态与 Actor 命令均取 Reference Clock 的原有最多 3 帧前瞻。步进后用推进后的参考进度评估支撑和高度。PPO 保存采样时的 6D 步态和 16D 修正命令。TCP 运动奖励沿用原时刻，使用与命令相同的修正规则。混合系数从零增加时，世界系模仿目标从原参考位置向经当前机身和命令限幅变换出的目标平滑过渡。全量混合时对应当前时刻的同一物理目标。命令奖励直接使用实际下发的预览命令。

默认参数集中在 [ball_tracker_config.py](../src/supermimic/sugarv2/ball_tracker_config.py)。

## B. Tracker 数据流

```text
95D Local Observation + 16D Motion Command + 6D Gait Condition
                              |
                  117D Local Encoder Input
                        117 → 64 → 8
                              |
                    8D tanh Local Latent
                              |
    [95D Observation, 16D Command, 6D Gait, 8D Latent]
                              |
                  125D Action Decoder Input
                  125 → 256 → 192 → 128 → 23
                              |
                         23D Raw Action
                              |
                          Tanh Action
                              |
      12D Leg Position / 4D Wheel Velocity / 6D Arm Position
                         1D Gripper Residual
```

腿目标与轮速在实际动作向量中继续按四条腿交错排列。Critic 从 177 维增至 183 维，加入 Actor 当步的步态条件。新 checkpoint 写入 `gait_condition_size=6`、`jaw_action=command_plus_residual` 和配置。Stage 2 加载该契约时明确报错，等待未来提供步态条件。旧 checkpoint 仍按其 0D 步态及绝对开度契约读取。历史恒偏航审计限定在原契约，新的评估 trace 直接记录实际耗用的步态及夹爪电机目标。

## C. 迁移与检查

- 源文件为 `logs/m1_tracker_refactor/tracker_continue_1p5h/tracker_best.pt`，实际是第 2556 次更新、167,510,016 个物理控制步。新的迭代和步数从零记，checkpoint 内保存源路径、SHA-256、实现提交、迭代和累计步数。
- Encoder 第一层从 111 列扩到 117 列，前 111 列逐元素保留，后 6 列置零。Decoder 第一层从 119 列扩到 125 列，前 111 列保留，中间 6 列置零，原 8 列 latent 权重移到最后。输出层最后一行权重和 bias 置零。测试确认相同输入下前 22 维输出与原 checkpoint 一致，latent 一致，确定性夹爪残差为零。
- 命令归一化、执行器包络和原 checkpoint 的 raw action 标准差随 warm-start 迁移。Critic、Adam、rollout、PSPI 池从头建立。
- 现有分层物理与张量测试 16 个通过。额外接口检查使用最多两个环境，核对了采样与 PPO log probability、夹爪电机控制、确定性验证 trace、步态前瞻索引及 TCP 坐标变换。实际轮载、圆柱离地高度和侧滑与同一 MuJoCo 状态下的逐接触力及点雅可比读取一致。

## D. Stage 1 奖励

连续项乘一次 `DT = 0.02 s`。运动、命令、交互、步态求和，再减正则、侧滑及每秒 1.0，最后加离散终止奖励。

| 组 | 分项 | 权重与适用范围 | 状态 |
| --- | --- | --- | --- |
| 运动 | Root 位置与旋转 | 1.0，位置尺度 0.25 m，内部旋转系数 3.0 | UNCHANGED |
| 运动 | 腿臂关节与轮速 | 0.7，位置尺度 0.35 rad，轮速尺度 5 rad/s、组内系数 0.4 | UNCHANGED |
| 运动 | TCP 位置 | 与旋转共用 1.0，位置尺度 0.12 m，近场使用球心修正 | MODIFIED |
| 运动 | TCP 旋转 | 与位置共用 1.0，内部旋转系数 2.0 | UNCHANGED |
| 命令 | 速度 / 机身 / TCP 旋转 / 夹爪 | 分别 0.70 / 0.25 / 0.25 / 0.10，使用原归一化误差和双指闭合误差规则 | UNCHANGED |
| 命令 | TCP 位置 | 0.30，使用实际发送的物体相对修正命令 | MODIFIED |
| 交互 | 接近进展 | 2.0，抓取站距 0.738 m | UNCHANGED |
| 交互 | 粗对中 | 0.6，75 mm，沿用原到达阶段 | UNCHANGED |
| 交互 | 精细对中 | 1.0，25 mm，目标为参考闭爪时的工具坐标球心 | NEW |
| 交互 | 双指持球质量 | 地面 1.0，离地 3.0，局部位置 45 mm、相对速度 0.25 m/s；放置任务到框口后为 25% | UNCHANGED |
| 交互 | 运输与落框 | 放置任务专用，运输进展 4.0，落框稳定 0.6 | UNCHANGED |
| 步态 | 支撑 / 卸载，摆动高度 | 0.6、0.5；支撑尺度 40 N、卸载尺度 15 N、摆动高度尺度 20 mm | NEW |
| 侧滑 | 真实承载轮横向速度 | 惩罚 0.5，尺度 0.09 m/s，归一化上限 2 | NEW |
| 正则 | 动作变化、幅值、篮框碰撞 | 惩罚 0.25、0.025、0.50 | UNCHANGED |
| 基线 | 每秒成本 | 惩罚 1.0 | UNCHANGED |
| 终止 | 成功、摔倒/掉球/状态异常、事件等待超时 | +20，−2，−2 | UNCHANGED |

`metrics.jsonl` 及验证 JSON 增加 `gait/*`、`manipulation/*`。接触匹配率统计活动步态段，用 `Fz > 1 N` 判定实际接触。双轮离地率仅统计参考要求对角摆动的帧，要求对应两轮实际离地均超过 15 mm。带载横向速度仅统计有轮载的帧。TCP 对中误差仅统计精细奖励有效区间。

## E. 正式训练命令

在当前主机运行以下 2 小时示例。可调整 `--hours` 与独立的输出目录。沿用上一轮 1024 环境、64 步、CUDA、seed 42、50 Hz、PSPI、事件时钟和已有抓持后助力。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
/home/yifeiy/miniconda3/envs/go2_unilab/bin/python -m supermimic.sugarv2.ball_train train \
  --dataset data/m1_single_ball \
  --scene logs/m1_unilab_physics_benchmark/scene/scene.xml \
  --warm-start logs/m1_tracker_refactor/tracker_continue_1p5h/tracker_best.pt \
  --stage tracker --task pickup --hours 2 --envs 1024 --steps 64 --device cuda:0 --seed 42 \
  --assist-hold --output logs/m1_tracker_refactor/tracker_contact_gait_warm2h
```

输出目录含 `metrics.jsonl`、`tracker_best.pt`、`tracker_latest.pt`、`validation_*.json` 与 `completed.json`。独立验证与测试可用同一 CLI 下的 `evaluate --checkpoint <目录>/tracker_best.pt --split validation|test`，传入相同的 `--dataset`、`--scene`，并分别设置 `--output <目录>/independent_validation.json` 或 `independent_test.json`。独立评估默认关闭助力，`--record` 可保存首个场景的回放 trace。

### 抓起后跟随

训练、评估和实时播放均可用 `--assist-hold-follow`。真实双指对中抓持、球底离地至少 28 mm 且持续 12 帧后，MuJoCo 位置约束把球心连到 TCP 坐标系中的当时位置。约束保留接合时的偏移和球的转动自由度，反力由求解器作用于夹爪。单指目标超过现有 25 mm 开爪阈值时释放，下一回合重新允许接合。

约束有效期间，接触抖动或偏离中心的信号不截断回合。球实际离地时才累计跟随模式的持球时长。JSONL 的 `follow_assist` 记录介入步数、回合数和成功数，`assist/follow_position_error_m` 记录约束位置误差，含助力状态仍排除在 PSPI 池之外。checkpoint 选择用无助力验证。原 `--assist-hold` 仍对应 0.45 N 的限力模式。

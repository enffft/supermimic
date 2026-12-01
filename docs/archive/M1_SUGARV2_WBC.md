# M1 + Piper-X 特权策略与底层 WBC

2026-12-01 的直接动作教师、学生和底层 WBC 固定权重复测见 [M1 评测](../M1_SUGAR_EVALUATION.md)，仿真吞吐对照见 [UniLab 迁移](../M1_UNILAB_MIGRATION.md)。以下记录保留各训练阶段的设置。

开发分支为 `feat/sugarv2-m1-student`，基于 `ws_supermimic` 的 `5d59b4e` 建立独立 worktree。训练数据为 Ball Collection V3 的 30 条已审核示范，按场景及球数分层切为 18 条训练、6 条验证和 6 条测试。保留原 50 Hz 采样、M1 关节顺序及轮速。转换使用 SuperMimic 现有 FK 计算模型各跟踪连杆的参考状态。

每个 WBC 命令帧为 18 维，包括航向系底盘平移速度、世界系 Yaw Rate、机身高度与 Roll/Pitch、机身系 TCP 位置与线速度、TCP 朝向矩阵的前两列。机械臂线速度是机身坐标下相对位置的导数，在世界速度差上扣除机身角速度与末端力臂的叉积后转到机身系。窗口取当前及未来第 2、4、6、8 帧。底层用 SuperMimic 的 `Policy` 编码为 32 维 latent，decoder 接收 5 帧本体感知并输出 18 个关节位置目标和 4 个轮速度目标。模拟动作限幅采用 URDF 位置限位和 12 rad/s 轮速上限。正式命令与动作接口使用随机初始化训练的 WBC。

预训练模仿 V3 参考设定点，再以参考和模型混合控制收集 MuJoCo 状态进行 decoder 补训练。长跑使用直接物理 PPO 加参考设定点损失。上层特权原型以当前机器人、TCP、任务目标球和篮框相对状态预测 latent 和夹爪开度。上层原型的特权训练标签来自运动学参考，当前 WBC 物理环境包含机身和机械臂跟踪，物体位置仅作为靠近测试的静态目标。夹爪驱动、动态球交互及整段抓放仍待验证。

SUGARv2 提供分层控制、教师监督和学生实际访问状态蒸馏的参考。RoboDuet 提供 Go1/Go2＋ARX5 上底盘与末端协同控制的开源参考。SuperMimic 官方近期按 anchor 航向重对齐 body 速度跟踪目标的实现有助于统一运动目标的坐标系。ARX5 操作扩展可参考动态物体接触及成功判据。 [SUGARv2](https://arxiv.org/abs/2611.09266) · [RoboDuet](https://github.com/locomanip-duet/RoboDuet) · [SuperMimic 官方速度跟踪更新](https://github.com/HybridRobotics/supermimic/commit/5fb92297ab4fe3d86629d9f0c635334791bb0d5f) · [ARX5 操作扩展](https://github.com/emoPointer/supermimic_manipulation)

短测使用 128 个环境运行 9 次 PPO 更新，并在六个留出场景上分别从抓取和释放前两秒初始化。两个窗口均无提前终止。抓取前窗口的学习 WBC 平均底盘速度误差为 0.039 m/s，平均机身系 TCP 位置误差为 0.146 m，速度误差为 0.794 m/s。释放前分别为 0.056 m/s、0.181 m 和 0.839 m/s。训练框架已完成更新、保存和独立复审，末端跟踪仍有明显误差。

以下命令使用 `supermimic` Conda 环境。每次运行输出到新目录。训练完成后脚本自动复审抓取前和释放前两个窗口。

```bash
export PYTHONPATH=src
dataset=/home/yifeiy/AMP-LOCO-M1/experiments/ball_collection_dataset_v1
python -m supermimic.sugarv2.references --dataset "$dataset" --output-dir logs/v3_refs
python -m supermimic.sugarv2.wbc --dataset "$dataset" --output-dir logs/wbc_pretrain --device cuda:0
python -m supermimic.sugarv2.refine --dataset "$dataset" --references logs/v3_refs \
  --initial-wbc logs/wbc_pretrain/wbc.pt --output-dir logs/wbc_refined
bash scripts/run_m1_wbc.sh "$dataset" logs/v3_refs logs/wbc_refined/wbc.pt logs/wbc_smoke 1
bash scripts/run_m1_wbc.sh "$dataset" logs/v3_refs logs/wbc_smoke/wbc_latest.pt logs/wbc_long 180
```

正式长跑目录为 `logs/sugarv2_m1_wbc_3h_20261128`。`run.json` 记录启动、预计结束及运行状态。`progress.jsonl` 记录末端和底盘跟踪误差。`wbc_latest.pt` 原子写入，每 20 分钟另存一份。`final_approach.json` 和 `final_place.json` 在长跑后生成。

## 直接采样近距命令训练

当前训练入口为 `supermimic.sugarv2.sampled_wbc`。底层 WBC 从随机初始化开始，直接在 MuJoCo 里用 PPO 学习跟踪底盘速度和机身系 TCP 位置、线速度。训练过程读取 M1 模型和关节限位。原先的示范轨迹用于保留抓放任务的参考数据。

命令为 9 维，依次是航向系底盘 `vx, vy`、世界系 `wz`、机身系 `TCP xyz` 及对应的 `TCP vx, vy, vz`。目标以站立时的收臂构型为中心，根据 Piper-X 关节小幅采样后的 FK 生成。采样检查关节余量、端点与中点自碰撞和目标位置，末端离名义 TCP 的最大距离为 0.115 m。TCP 在 1.2 s 内平滑过渡并同步生成速度命令。约 30% 的采样命令保持零底盘速度，其余命令在低速范围内渐进采样。当前名义机身高度为 0.39 m，最大底盘速度为 0.26 m/s 前后、0.07 m/s 横向和 0.22 rad/s 转向。

训练根据 TCP 位置与速度、底盘速度、机身高度与倾斜，以及动作平滑性和跌倒情况打分。每次训练完成后用不同种子的目标分别评估原地伸手与低速移动中伸手。一分钟短测中两组各 16 个环境，均无跌倒终止，原地平均 TCP 位置误差 8.0 cm，底盘平移速度 0.011 m/s。移动组的底盘速度平均跟踪误差为 0.093 m/s。

```bash
conda activate supermimic
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 10 ionice -c3 python -m supermimic.sugarv2.sampled_wbc \
  --output-dir logs/sampled_wbc_run --minutes 180 --num-envs 128 --steps 96
```

正式运行在 `logs/sugarv2_sampled_near_3h_20261128`。训练结束后写入 `validation.json`，每 20 分钟保留一份权重。到地面抓球、展开到远距目标、夹爪接触和上层学生策略均待后续验证。

## 地面单球特权 Actor 实验

`supermimic.sugarv2.ball_actor` 使用 V3 数据集中五个独立单球场景，固定种子分成三个训练场景和两个留出场景。仿真从首次接触前的参考位姿初始化。球是带自由关节、质量和碰撞的刚体，夹爪由两只滑动关节驱动。球体及机器人通过 MuJoCo 步进更新。抓取要求双指同时接触、球上升至少 5 cm，并连续满足 12 个控制帧。完整投放窗口还检查球在篮筐内静止并脱离夹爪。命令及仿真控制频率为 50 Hz。

教师读取实时特权状态和参考轨迹，使用 PPO 学习参考命令的修正量。学生读取机器人的本体状态、球和篮筐相对位置、球速度和夹爪接触状态。训练时在学生访问的状态上求教师动作，联合优化 PPO 和命令蒸馏损失。两级 Actor 都输出归一化的 9 维 WBC 命令和夹爪开度。同一轮 Actor 训练固定使用 `--wbc` 指定的权重。`run.json` 记录 checkpoint 哈希、分组和命令缩放。

```bash
conda activate supermimic
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m supermimic.sugarv2.ball_actor \
  --dataset /home/yifeiy/AMP-LOCO-M1/experiments/ball_collection_dataset_v1 \
  --wbc logs/sugarv2_huber_continue_20m_20261128_2002/wbc_latest.pt \
  --output-dir logs/m1_ball_actor_trial --window pickup \
  --num-envs 48 --teacher-minutes 10 --student-minutes 10

MUJOCO_GL=egl python -m supermimic.sugarv2.ball_replay \
  --run-dir logs/m1_ball_actor_trial --rollout student \
  --output logs/m1_ball_actor_trial/student_preview.mp4
```

`--window pickup` 验证预抓、闭合和抬升。 `--window full` 延伸到参考投放后的静置。 `validation.json` 分别保存直接参考命令、教师和学生在相同留出场景上的物理结果。`student_rollout.npz` 保存学生的实测仿真状态，可与 `scene.mjb` 一起回放。

首轮 Actor 试验发现环境初始化清除了新夹爪面的碰撞掩码。修正并复测后，直接关节控制从抓球位姿开始能让两指同时接触球，球心最高升至约 5.6 cm。正式 Actor 试验在三个训练场景上分别运行教师 149 次和学生 151 次更新，每阶段约 10 分钟。留出场景 `ep_006` 和 `ep_001` 中教师与学生均未抓起球。学生完整窗口复测也未完成投放。学生末端与球心的最小距离约为 12.2 cm。 [正式训练和复测](../../logs/sugarv2_ball_actor_contact_20261128/final_recheck.json) · [双指接触诊断](../../logs/sugarv2_ball_actor_contact_20261128/physical_pinch_diagnostic.json) · [学生回放](../../logs/sugarv2_ball_actor_contact_20261128/student_preview.mp4)

在 `ep_001` 抓球帧固定底盘姿态后，用 16 个起点做位置 IK。现有 WBC 关节指令范围内，求得的最小末端距离为 44.1 cm。采用完整 URDF 关节范围时，位置 IK 可以到达球心。该参考抓取姿态的 `piper_x_joint2` 为 2.92 rad，而 WBC 指令范围上限为 1.05 rad。此次诊断只计算固定底盘构型下的几何位置。 [关节指令范围诊断](../../logs/sugarv2_ball_actor_contact_20261128/wbc_reach_diagnostic.json)

## 低姿态地面抓取续试

原近距 WBC 续训 3 小时后，±0.22 rad/s 的转向命令分别达到 −0.014 和 +0.023 rad/s。移动伸手位置平均误差为 4.25 cm。低姿态版本优先验证局部地面单球抓取，底盘接受 ±0.12 m/s 的前后速度命令，机身系 TCP 位置和速度仍走同一个九维接口。用 URDF 轮腿几何校准低姿态，用局部 IK 和静态重力项构造机械臂前馈。PPO 残差网络从随机权重开始，训练数据为采样命令和仿真状态。 [近距 WBC 评估](../../logs/sugarv2_huber_actor_parallel_20261128/validation.json)

第一次低姿态试验里，补偿重力后的肩关节指令达到了下限。输入 14 cm 的高度时，实测末端高度约 2 cm。给肩关节留出抬升和重力补偿所需的指令余量后，低姿态 WBC 从头开始 3 小时训练。校准场景的参考命令回放中，球心最高到 9.7 cm，而且达到了双指接触持续 12 帧的抓取判据。 [校准回放统计](../../logs/sugarv2_ground_lift_3h_20261129/pinch_preflight.json)

局部抓取的 Actor 教师和学生各跑 60 分钟。教师从接触前参考状态学习，约 30% 的重置从闭合前的状态开始。奖励使用实测双指接触和球体抬升高度，连续抬升的成功判据仍为实测上升 5 cm 且保持 12 帧。学生继续使用状态蒸馏和 PPO。长跑固定底层权重，两个留出场景从完整的预抓过程开始评估。这轮覆盖原地抓取和抬升。

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m supermimic.sugarv2.sampled_wbc --workspace ground --twist-reward huber \
  --output-dir logs/ground_wbc_run --minutes 180 --num-envs 128 --motion-scale 1

PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m supermimic.sugarv2.ball_actor \
  --dataset /home/yifeiy/AMP-LOCO-M1/experiments/ball_collection_dataset_v1 \
  --wbc logs/sugarv2_ground_lift_3h_20261129/wbc_for_actor_2h.pt \
  --output-dir logs/ground_actor_run --window pickup \
  --num-envs 48 --teacher-minutes 60 --student-minutes 60
```

## 地面单球抓取、运输和落框

`--window local_full` 在篮筐正前方布置单球，使用 V3 的球半径、球质量和篮筐尺寸。末端用较深的入爪位置抓球，并在底盘开始前滚时继续抬升。完整任务使用单独的几何 WBC，通过局部 IK、重力补偿和位置误差反馈执行 50 Hz 的机体系 TCP 和底盘前进速度命令。它使用低姿态 WBC 的机器人姿态配置。完整任务的 Actor 通过 `--reference-residual` 在该参考命令上学习状态反馈修正。

仿真从球在地面时开始。成功需要先满足双指夹持抬升，再带球越过框沿。松开后，球必须接触框底并静止至少 0.24 秒。评估检查机器人与篮筐的接触。短跑中教师和学生各完成 73 次更新，两者在各自的两个相同留出场景均完成落框。独立重载学生 checkpoint 后同样通过 2/2，夹持期间水平运输约 28 cm，两次全程无机器人碰框。测试场景均为局部直线单球任务。 [学生回放](../../logs/sugarv2_ground_pick_place_residual_verified_20261129/student_preview.mp4) · [独立复测](../../logs/sugarv2_ground_pick_place_residual_verified_20261129/validation.json) · [完整任务训练](../../logs/sugarv2_ground_pick_place_2h_20261129/run.json)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m supermimic.sugarv2.ball_actor \
  --dataset /home/yifeiy/AMP-LOCO-M1/experiments/ball_collection_dataset_v1 \
  --wbc logs/sugarv2_ground_lift_3h_20261129/wbc_for_actor_2h.pt \
  --window local_full \
  --evaluate-actor logs/sugarv2_ground_pick_place_residual_smoke_20261129/student.pt \
  --output-dir logs/ground_place_recheck

MUJOCO_GL=egl python -m supermimic.sugarv2.ball_replay \
  --run-dir logs/ground_place_recheck --rollout student \
  --output logs/ground_place_recheck/student_preview.mp4
```

## 四球局部任务

`--window local_full --ball-count 4` 从 V3 数据集读取五条四球示范的抓取顺序、篮内槽位和操作帧。场景沿篮筐前方的直线重建，记录在 `reference_sources.json`。仿真保留示范的球尺寸、质量和篮筐几何。每个球有独立自由关节和接触传感器。机器人投放后倒车退出并继续抓取下一球，整个回放只在开头初始化场景。该任务覆盖局部前后运输和抓放，原示范的长距离导航及转向尚未纳入控制任务。

教师和学生在相同的局部参考命令上学习残差。学生读取机体系球位置、篮筐位置、夹爪、关节与底盘状态。当前操作和运动参考由任务层提供。完整窗口使用几何 WBC 执行命令，地面 WBC 检查点提供命令与姿态配置。评估要求每颗球连续 12 帧双指夹持抬升、持球越过框沿，然后脱爪、接触框底，并在终点前连续 12 帧留框静止。整个 Episode 同时检查机器人倒地和碰框。

普通前滚时后两颗球可能在越框前脱爪。`--fast-carry` 将第三和第四次参考运输的巡航速度提高至 0.285 和 0.35 m/s，控制器速度上限为 0.45 m/s。无残差参考控制在 `ep_024` 和 `ep_010` 的局部场景都完成 4/4，未倒地或碰框。两场在训练中留出，但用于参考控制开发和复核。报告中的 `reference_commands`、`teacher` 和 `student` 分别记录参考控制、教师和学生的实际仿真结果。

限制残差幅度至 0.015 的试跑完成了教师 24 次和学生 41 次 PPO 更新。独立重载学生权重，在约 46.6 秒的原始时限内，`ep_024` 通过全部判据，`ep_010` 的第四颗球已落框但直到终点才从内壁弹开，未满足连续 12 帧的净空判据。保持同一学生及最终参考命令再观察 1.5 秒，两个场景均为 4/4，均无倒地或机器人碰框。 [原时限复测](../../logs/sugarv2_four_ball_student_verified_20261129/validation.json) · [延长观察复测](../../logs/sugarv2_four_ball_student_extended_20261129/validation.json) · [学生权重](../../logs/sugarv2_four_ball_bounded_pilot_20261129/student.pt)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m supermimic.sugarv2.ball_actor \
  --dataset /home/yifeiy/AMP-LOCO-M1/experiments/ball_collection_dataset_v1 \
  --wbc logs/sugarv2_ground_lift_3h_20261129/wbc_for_actor_2h.pt \
  --window local_full --ball-count 4 --fast-carry --reference-residual \
  --initialize-from logs/sugarv2_ground_pick_place_residual_smoke_20261129 \
  --num-envs 40 --steps 96 --teacher-minutes 45 --student-minutes 65 \
  --checkpoint-minutes 5 --output-dir logs/four_ball_actor

MUJOCO_GL=egl python -m supermimic.sugarv2.ball_replay \
  --run-dir logs/four_ball_actor --rollout reference --episode ep_024 \
  --output logs/four_ball_actor/reference_ep_024.mp4

python -m supermimic.sugarv2.ball_actor \
  --dataset /home/yifeiy/AMP-LOCO-M1/experiments/ball_collection_dataset_v1 \
  --wbc logs/sugarv2_ground_lift_3h_20261129/wbc_for_actor_2h.pt \
  --window local_full --ball-count 4 --settle-seconds 1.5 \
  --evaluate-actor logs/sugarv2_four_ball_bounded_pilot_20261129/student.pt \
  --output-dir logs/four_ball_student_recheck
```

## V3 速度先验与九维 WBC

`scripts/build_m1_twist_prior.py` 复用 V3 的滚动接触、对角摆轮、全身 IK 及原有几何审核。先验以 50 Hz 保存，覆盖各轴正负速度和二轴、三轴组合。生成范围为 `vx = −0.45～0.55 m/s`、`vy = ±0.15 m/s`、`wz = ±0.40 rad/s`。本批 111 条共 33,411 帧，几何审核全部通过。先验审核覆盖接触、碰撞、FK 与关节限位。 [先验清单](../../logs/m1_twist_prior_v3_audited_20261129/manifest.json)

`supermimic.sugarv2.prior_wbc` 从新权重开始模仿腿部位置和轮速。PPO 使用实际 MuJoCo 步进，45% 的训练 Episode 复用先验速度与轮腿参考，其余独立采样底盘速度和机体系 TCP 目标。目标平滑切换，九维接口保留 TCP 位置和相对线速度。前进轮速和机械臂静态重力使用模型前馈。速度奖励逐轴比较实测响应与同一命令下的静止响应，反向运动和非指令方向的漂移都会扣分。

`--balanced-tasks` 按约 40%、25%、35% 把仿真环境分配给底盘跟踪、原地 TCP 和全身协同。底盘组保持名义 TCP 并采样底盘速度，其中约 75% 的 Episode 跟踪 V3 先验。原地 TCP 组命令底盘速度为零，机器人的底盘与轮腿继续参与物理仿真。全身组同时改变底盘速度与 TCP 目标。三组共享同一个 actor 和 critic。日志按组记录速度与末端误差，无辅助评估也分别测量这三类任务。

前 65 分钟对部分环境施加最多 2.5 N·m 的偏航辅助力矩，并线性减到零。每 20 分钟在 21 组带符号速度命令和两组动态 TCP 测试上关闭辅助进行评估。保存最近一次、评估得分最佳和每小时的检查点。读取检查点时使用本模块的 `PriorPolicy(PolicyCfg(**checkpoint["policy_cfg"]))`，并按检查点中的名义姿态和动作尺度配置执行器。 [短测结果](../../logs/m1_v3_prior_wbc_feedforward_smoke_20261129/validation.json)

```bash
amp_repo=/home/yifeiy/AMP-LOCO-M1
PYTHONPATH="$amp_repo" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  conda run -n amp_loco python scripts/build_m1_twist_prior.py \
  --config "$amp_repo/tools/ball_collection/config_v3.yaml" --output-dir logs/m1_twist_prior

export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
conda run -n supermimic python -m supermimic.sugarv2.prior_wbc \
  --prior logs/m1_twist_prior/references.npz --output-dir logs/m1_prior_wbc_8h \
  --minutes 480 --num-envs 1024 --balanced-tasks --steps 72 --eval-every 20 \
  --assist-torque 2.5 --assist-minutes 65
```

续训可在新输出目录中使用 `--resume-from OLD_RUN/wbc_latest.pt`。它恢复 actor、critic、优化器和累计训练时间，继续原有的命令范围和偏航辅助调度。`--minutes` 为累计训练分钟数。大批量训练使用 48 个独立评估环境。 [本轮续训基线](../../logs/m1_v3_prior_wbc_8h_balanced_1024_20261129/validation_resumed.json)

## 实测对角轮载奖励与 RSI/PSPI

`--contact-gait` 使用物理仿真中的四轮竖向轮载。FAR＋RBL 与 FBL＋RAR 分别评分。某组支撑轮都达到 40 N 且另一组都低于 18 N，连续保持 3 帧后才算确认。与上一组不同且间隔达到 0.14 秒才计入换边。奖励考虑指令方向上的实际运动，长期保持同一组支撑会使支撑奖励衰减，接地轮横滑会扣分。横滑采用轮轴和轮胎底部速度估计。PPO 采样速度和 TCP 命令，逐帧动作模仿项系数为零。

`--rsi-fraction .40` 将移动组的 40% 重置分配给状态池。原地 TCP 组继续从正常站姿起步。RSI 使用 V3 已进入对角摆动的状态，并同步加载相应速度命令。开启 `--pspi` 后逐步采样仿真状态。在线入池要求已确认支撑、姿态安全、指令方向跟踪、低横滑及收臂目标稳定。评估环境从正常站姿起步，外部偏航辅助为零。SUGAR 提出的 PSPI 提供了筛选仿真中间状态的设计参考。 [SUGAR 论文](https://arxiv.org/abs/2605.20373)

CPU 回放中，直接播放 V3 关节目标使纯侧移和转向的平均机身高度由参考 0.43 m 降至约 0.394 m。给支撑轮力矩做关节位置前馈，再给摆动轮额外 25 mm 净空，在四个有符号侧移和转向样例中都得到 7 次实测换边。正负侧移分别达到约 +0.103 和 −0.076 m/s，正负偏航分别达到约 +0.224 和 −0.187 rad/s。这些数据来自参考驱动的 MuJoCo 回放。 [CPU 对照数据](../../logs/m1_wbc_contact_seed_probe_20261130/results.json)

`build_m1_wbc_state_pool.py` 使用同一个 M1 模型、执行器范围和物理步长回放速度先验。它对回放的姿态、实测交替轮载和有符号速度跟踪筛选，得到 96 条轨迹中的 832 个初始化状态。权重预训练和 PPO 可以独立于该物理回放过程。状态文件及对应先验通过 SHA-256 关联。 [初始池清单](../../logs/m1_wbc_physics_pool_20261130/manifest.json)

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
prior=logs/m1_twist_prior_v3_audited_20261129/references.npz
pool=logs/m1_wbc_physics_pool_repro
CUDA_VISIBLE_DEVICES="" python scripts/build_m1_wbc_state_pool.py \
  --prior "$prior" --output-dir "$pool"

python -m supermimic.sugarv2.prior_wbc \
  --prior "$prior" --output-dir logs/m1_wbc_refined_pspi_repro \
  --resume-from logs/m1_v3_prior_wbc_8h_balanced_1024_20261129/wbc_best.pt \
  --minutes 255.1793203353 --num-envs 256 --steps 64 --eval-every 5 \
  --balanced-tasks --contact-gait --arm-feedforward-only --assist-torque 0 \
  --rsi-fraction .40 --pspi --pspi-seed-pool "$pool/states.npz" --actor-lr .000035
```

本次续训从累计 220.18 分钟的检查点增加 35 分钟。实验关闭机械臂残差，读权重时按 `arm_feedforward_only` 元数据构造 `PriorPolicy`。较小 actor 学习率用于保护已有前后滚动能力。仅用接触奖励的约 10 分钟实验中，站姿起步综合评估由 2.856 恶化至 5.660，分数越低越好。用原始 RSI 加在线 PSPI 的约 10 分钟对照中，最佳阶段分数为 3.034，末段为 5.774。最佳阶段记录到 0 次换边。末段全身组记录到 0 次换边，底盘组记录到 1 次换边及 3 次倒地终止。 [接触奖励对照](../../logs/m1_wbc_contact_ppo_20261130/validation.json) · [原始 RSI/PSPI 对照](../../logs/m1_wbc_rsi_pspi_35m_20261130/validation_230m.json) · [35 分钟实验状态](../../logs/m1_wbc_refined_pspi_35m_20261130/run.json)

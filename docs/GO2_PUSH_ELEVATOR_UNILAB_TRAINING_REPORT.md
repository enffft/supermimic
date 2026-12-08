# Go2 Push Elevator 第三阶段 · UniLab 训练报告

## Git 与运行环境

所有修改都在 `/home/yifeiy/ws_supermimic_push_elevator` 的 `feat/push-elevator` 上完成。开发前工作树干净，HEAD 为 `43933844c0afa8fbf6faf5ca467863f843a3c8e7`。UniLab 参考分支为 `origin/experiment/go2-velocity-unilab` 的 `bc4d172d5c93239b0e50e32e3481cd83601dff76`，两个 Git 历史没有共同祖先。本阶段移植已验证的平地 MJCF、原生 Go2 Mesh 和批量足端 FK，沿用 UniLab 的 Manager-Based 生命周期，使用 RSL-RL PPO。原 Go2 运控入口、其他机器人任务和第二阶段 CPU 后端均保留。

本仓库默认 Conda 环境仍是 `supermimic`，第三阶段 UniLab 入口单独使用已有的 `go2_unilab`。实测 Python 3.12、UniLab 1.5.9、UniSim 2.7.1、mjbatch-uni 0.2.5、MuJoCo 与 mujoco-warp 3.11.0、Warp 1.16.0、PyTorch 2.11.0+cu126、RSL-RL 5.5.1。UniLab 源码 HEAD 为 `794c0bbd67771ac48407e084c0164c0e841bfd97`。RTX 4070 SUPER 12 GB，NVIDIA 535.230.02，Driver CUDA 12.2。mjwarp 实际运行 eager，UniSim 报 CUDA Graph 要求驱动 CUDA 12.4。开发前只发现桌面及远程桌面 GPU 占用，没有其他训练。两个 Conda 环境和驱动均未改动。

| 文件 | 用途 |
| --- | --- |
| [配置](../configs/push_elevator/unilab.yaml) | 时间步、A/B/C、坡度课程、保持约束、PPO |
| [Manager 环境](../src/supermimic/push_elevator/unilab/env.py)、[任务状态](../src/supermimic/push_elevator/unilab/task.py) | `Go2LocoMani` 注册、并行控制、奖励、Reset、观测和任务事件 |
| [物理场景与构型库](../src/supermimic/push_elevator/unilab/model.py)、[资产来源](../src/supermimic/push_elevator/unilab/assets/README.md) | 平地模型、原生 Mesh、真实按钮、GPU 构型索引 |
| [课程](../src/supermimic/push_elevator/unilab/curriculum.py)、[训练](../src/supermimic/push_elevator/unilab/train.py) | 晋级统计、PPO、同阶段恢复、跨阶段继承 |
| [评估和回放](../src/supermimic/push_elevator/unilab/evaluate.py)、[吞吐](../src/supermimic/push_elevator/unilab/benchmark.py) | 固定命令、坡度与按压评估、原生 MuJoCo Viewer、吞吐与显存 |
| [验收测试](../tests/test_push_elevator_unilab.py) | CPU/GPU、奖励、课程、物理按钮、Checkpoint、Teacher/Student |

## Phase I · Locomotion

来源为 [历史 checkpoint resolved config](group_meeting_20261106/data/go2_ppo_config.json)、[历史 PPO 入口](group_meeting_20261106/data/source_snapshot/src/supermimic/baselines/go2_ppo.py)、[奖励表](group_meeting_20261106/data/go2_reward_table.md) 和当前 `supermimic.tasks.velocity_reward`。历史对照实验用 3072 环境、32 步、1024 样本 minibatch。归档对应的 Stage A 用 `vx=[0.25, 0.60]`、5% 静止，已按实际使用版本恢复。

| 阶段 | vx / vy / wz | 回采 |
| --- | --- | --- |
| A | [0.25, 0.60] / 0 / 0 | 5% 静止 |
| B | [−0.20, 0.70] / [−0.15, 0.15] / [−0.40, 0.40] | 35% A |
| C | [−0.40, 1.00] / [−0.30, 0.30] / [−0.80, 0.80] | 25% A、25% B |

奖励率仍使用原有 15 项、权重和数学。线速度跟踪 / yaw 跟踪 / 指令方向为 3.0 / 1.2 / 0.5，upright 为 0.5，竖直速度 / 横滚俯仰角速度为 −1.0 / −0.05，动作率 / 扭矩 / 关节加速度为 −0.03 / −1e−5 / −2.5e−7，关节偏离 / 限位 / 低高度为 −0.02 / −1.0 / −5.0，足端间隙 / 对角步态 / 足滑为 0 / −0.15 / −0.20。线速度和 yaw 跟踪方差均为 0.09，使用零速度基线，upright 方差 0.16，安全高度 0.22 m。线速度转换至机体系，yaw 取机体系角速度 Z。足端对角步态、滑移等沿用原平地的光滑几何代理，Teacher 特权接触和 Mani 成功判定读取真实接触力。

关节扭矩取 12 个 `jointactuatorfrc` 传感器，关节加速度使用控制周期速度差分，历史直接使用瞬时关节加速度。动作率和历史观测用未加额外噪声的策略样本，执行端裁剪到 [−1, 1]。奖励率统一乘一次 0.02 s，按钮成功和误触使用单次事件奖励。正式初始配置使用标称物理参数，历史实验的域随机化与额外执行噪声未启用。统一 Teacher 接入真实足触与机身线速度，Critic 使用同一 241-D 数据的独立 256/128 MLP。

每 5 秒重采样或在物理回合结束时结算该命令区间。晋级窗口为 256 个有效区间，连续两个窗口达标。A 要求至少 128 个平移区间、实际速度 RMSE < 0.18 m/s、非空静止样本且静止平均速度 < 0.12 m/s、跌倒率 < 10%。B 要求至少 128 个平移、64 个旋转区间，XY 和 yaw RMSE 均 < 0.20，跌倒率 < 10%，四方向均覆盖，至少三种速度幅值中的两种有覆盖，每个被计入的 bin 至少 2 个区间。C 继续统计性能。来自 Mani 的回合经过任务掩码，不进入 Loco 课程统计。每 32 个控制周期汇总已结束的区间，课程公开日志记录具体失败项。使用 `--pause-promotion` 冻结晋级，`--stage A/B/C` 可以指定新运行的起点。

## 统一 Actor、并行场景和按钮

- 统一 Actor 使用 5 帧 × 42-D 本体历史、12-D 任务指令和 19-D Teacher 特权信息，输入总计 241-D，输出 12-D。网络宽度 2048/1024/512/256，SiLU，确定性均值为 tanh。Loco 目标为 `q_default + 0.25*a`，0.9 soft-limit，原生关节位置伺服 Kp40、Kd1，hip/thigh 23.7 N·m、calf 35.55 N·m。Mani 以相同默认姿态为中心使用正负方向的可用关节范围，单控制步关节目标变化限 0.15 rad。
- Loco 速度通道有效，几何通道清零。Mani 速度通道清零，Actor 仍可自主行走。Teacher 的特权量为机身线速度、四足支撑反力及接触状态。Base/Support Goal 供奖励和 Reset。Teacher 每步获得实时机体系目标；Student 只获得任务触发时机体系里的首帧目标和本体历史。任务进度、按钮位移及世界位置均不进入 Student，也不作为 Teacher Actor 的输入任务进度。
- Phase I 使用独立平地拓扑，5 ms 仿真、4 次控制步内积分。Mani 混合批次共用地面、墙板与按钮的固定拓扑，2 ms 仿真、10 次积分，控制频率同为 50 Hz。GPU 使用验证过版本的 `geom_pos/geom_quat/body_pos/body_quat` 每 world 行，选中 Reset 时在 GPU 更新墙面和按钮位姿。Loco 行把装置放到地面下方 50 m。CPU 对照为一个实例一个固定几何，混合时把 Loco 出生区设在距装置 50 m 的平地。两个后端的 Reset 均按行隔离，训练 Reset 不重新编译 MJCF。
- 坡度 30/40/50/60/70/80/90°，按钮沿墙面从坡脚量取 0.90/0.95/1.00/1.05/1.10 m，横向 −0.10/0/0.10 m。垂直高度为沿面距离乘坡度的正弦，1.00 m 在 30° 时为 0.50 m，垂直墙面仍覆盖 0.90–1.10 m。按钮直径 35 mm、突出 4 mm、行程 3.5 mm、触发 2.5 mm、弹簧 1000 N/m、阻尼 3 N·s/m，带 70 mm 间距的相邻按钮。斜坡及垂直墙面共用场景代码。
- 只加载第二阶段 `brace_bank.json.gz`。完整库覆盖 210 组任务、630 个姿态。GPU 训练默认左前脚按压，在每个坡度精确索引 5 个沿面距离 × 3 个横向位置，用已有候选优先选通过旧短时验证的双前足构型。左右操作脚可通过精确任务键检查。查表只传 Base 构型、支撑足点、Reset 关节角和几何参数。IK、QP、静态前馈与关节轨迹均不在训练路径中。
- 读真实 MJCF contact sensor 的接触匹配数和求解后的净力，按地面、墙面、目标按钮、相邻按钮及足端分类。结合通用接触匹配检测非足端与自碰撞。Mani 每个物理子步采样按钮滑动位置和足端接触事件，目标阈值与指定操作足的接触反力要在同一次采样满足。真实接触和位移共同决定按压，足端球面的切点只用于奖励。启动到工作状态的接触容量溢出使用 GPU 标志检查，滚动采样中没有把几何代理当真实法向支撑力。

## Phase II / III · Mani 课程

Phase II 默认 30% Loco、70% Mani。Mani 从四足站立或墙前站立自主进入双前足支撑。保持判据为两个前足均向支撑面施力至少 2.5 N、两个后足接触水平地面、切向足速低于 0.08 m/s、Base 速度低于 0.10 m/s、角速度低于 0.45 rad/s、无误触、无意外碰撞及跌倒，持续 1 s。姿态和支撑点采用宽松区域。回合初始化按 40% 正常站立、40% 墙前站立、20% 已搭墙采样，随坡度提升过渡至 82/12/6。没有已验证候选的构型重置降级为墙前站立并进入对应统计桶。

仅正常站立与墙前站立的完整自主搭墙能计入晋级。两个窗口连续满足 256 个有效回合内 ≥80% 完整搭墙、≤10% 跌倒、≤10% 意外碰撞，才提升坡度，20% 从已掌握坡度回采。统计各类 Reset 成功数、完整成功率、搭墙时间、稳定时长、滑移、前足法向力、机身速度和角速度。

Phase III 默认 25% Loco、75% 完整 Mani。双前足真实保持后锁存搭墙事件，0.25 s 内逐渐释放操作足位置与 Base 约束，保留另一前足的支撑引导。指定前足接触并触发目标按钮，且另一前足及后足有效支撑、无误触及碰撞时，只发一次成功奖励。随后转入自然四足恢复，连续 0.5 s 满足四足接触、低速与姿态条件才记录恢复。30–40° 先用名义距离与居中按钮，50–60° 扩到 0.95–1.05 m，70° 起覆盖完整沿面距离和横向网格。初始接近范围由 0.60–0.85 m 与 ±4° 平滑增至 0.60–1.20 m 与 ±10°。按压课程用完整按压及恢复的回合成功率 ≥70% 作为初始阈值，同样检查跌倒和碰撞，由低坡度向 90° 晋级。当前设计一个完整 Mani 定义，避免在同一任务标志下同时要求持续搭墙和离开墙面按压。

`phase=auto` 在 Loco 已进入 C 后另做固定命令评估，在 Bracing 学完 90° 后另做从正常站立开始的各坡度和 90° 各按钮距离评估。通过才继承 Actor 并进入下一阶段。正式启动命令使用 `phase=loco`，自动管理 A/B/C。后续长程 Bracing 或 Button 训练等待真实评测结果。

## PPO、存储和安全恢复

RSL-RL 直接负责 rollout storage、GAE、PPO、优化器、TensorBoard 与模型参数。默认 rollout 32 步，1024 样本的逻辑 minibatch，3072 个环境时 96 个 minibatches。学习率 2e−4，gamma .99，lam .95，clip .20，entropy .01，KL .01，5 epochs，adaptive，初始策略标准差 .3。较小批次按可整除的实际样本数计算。每 50 次更新另存编号 checkpoint，每个最多 10 次更新的块结束后原子保存 `latest.pt`。SIGINT 和 SIGTERM 在当前块完成并保存后退出。墙钟到限时完成正在执行的块。正式训练结束自动执行固定速度评估。

`--resume` 检验任务、模型、物理时钟、构型库、网络、环境数与 PPO 契约后恢复 Actor、Critic、优化器、RNG、两个课程状态和未完成统计窗口。物理世界重新 Reset。跨阶段的 `--init-actor` 严格继承同一个 241-D Actor 和 Loco 课程状态，重新初始化 Critic 与优化器。历史 213-D checkpoint 不能通过此入口混载。

## 运行命令

在已有环境中执行下面的命令。下面的 `GO2` 只是 Bash 函数，后续命令可以直接粘贴运行。

```bash
cd /home/yifeiy/ws_supermimic_push_elevator
export PYTHONPATH="$PWD/src"
GO2() { /home/yifeiy/miniconda3/envs/go2_unilab/bin/python -m supermimic.push_elevator.unilab "$@"; }
```

启动 Phase I，下面是新运行目录。正式运行使用 3072 个环境，500 次更新或 45 分钟先到为止。

```bash
GO2 train --phase loco --stage A --envs 3072 --iterations 500 --minutes 45 \
  --log-dir logs/push_elevator_unilab/phase1_loco_new
```

从正式运行最近的完整 Checkpoint 恢复一次新预算。

```bash
GO2 train --phase loco --envs 3072 --iterations 500 --minutes 45 \
  --resume logs/push_elevator_unilab/phase1_loco_20261208/loco/latest.pt \
  --log-dir logs/push_elevator_unilab/phase1_loco_resume
```

固定指令评估 10 个工况，可用 `--command forward_05` 单测。视频可并排比较 1–4 个环境。

```bash
GO2 eval logs/push_elevator_unilab/phase1_loco_20261208/loco/latest.pt \
  --phase loco --envs 8 --output logs/push_elevator_unilab/loco_eval.json \
  --video-dir logs/push_elevator_unilab/loco_eval_video --comparison-worlds 2
```

Phase I 通过评估后启动 Bracing。双前足搭墙通过独立评估后进入 Button。

```bash
GO2 train --phase brace --envs 2048 --iterations 500 --minutes 90 \
  --init-actor logs/push_elevator_unilab/phase1_loco_20261208/loco/latest.pt \
  --log-dir logs/push_elevator_unilab/phase2_brace
GO2 train --phase button --envs 2048 --iterations 500 --minutes 90 \
  --init-actor logs/push_elevator_unilab/phase2_brace/brace/latest.pt \
  --log-dir logs/push_elevator_unilab/phase3_button
```

从正常站立评估名义 90° 的 Bracing 或 Button。省略坡度与距离指令会评估完整坡度集及垂直墙面高度覆盖。

```bash
GO2 eval logs/push_elevator_unilab/phase2_brace/brace/latest.pt \
  --phase brace --slope 90 --distance 1.0 --envs 8 \
  --output logs/push_elevator_unilab/brace_90_eval.json
GO2 eval logs/push_elevator_unilab/phase3_button/button/latest.pt \
  --phase button --slope 90 --distance 1.0 --envs 8 \
  --output logs/push_elevator_unilab/button_90_eval.json
```

GPU 性能使用独立运行。正式训练期间可继续进行 CPU Viewer 和评估。

```bash
GO2 bench --phase loco --envs 3072 --steps 64 \
  --output logs/push_elevator_unilab/benchmark_loco_3072.json
GO2 bench --phase brace --envs 2048 --steps 32 \
  --output logs/push_elevator_unilab/benchmark_brace_2048.json
GO2 smoke --phase button --envs 32 --output logs/push_elevator_unilab/smoke_button.json
```

打开 MuJoCo 闭环 Viewer。键 `1/2/3` 切换 Loco/Brace/Button，`[` / `]` 切坡度，`,` / `.` 切沿面距离，`W/S`、`A/D`、`Q/E` 调整指令，空格清零。窗口显示原生 Mesh，终端显示任务、奖励和确认为真的事件。

```bash
export __GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1
GO2 play logs/push_elevator_unilab/phase1_loco_20261208/loco/latest.pt \
  --phase loco --command 0.5 0 0
```

## 测试与性能实测

UniLab 新测试 21 项全部通过。原 `supermimic` 使用原生 Go2 XML 运行电梯构型、速度训练与策略观测回归测试，21 项全部通过。逐项检查历史平地奖励核心、独立 gait 项、实测扭矩传感器、动作限幅及只乘一次控制步长。30/60/90° 比对两后端的 joint order、初始化、机体系命令、展开后支撑平面法向、按钮滑动轴、前足与后足真实接触方向。批量测试同时布置不同坡度、不同按钮位置和 Loco 环境，验证任务指令、奖励及选中 Reset 隔离。课程测试包含不达标、连续达标、回采、Checkpoint 状态、搭墙 Reset 排除和 Teacher/Student 观测隔离。CPU CLI 实测两次更新后恢复并继续一次更新，Actor 跨阶段加载在相同输入上的输出相等。

真实按钮试验从第二阶段已保存的诊断姿态初始化一次，之后自由基座和真实 PD 物理积分。MuJoCo CPU 与 mjwarp GPU 在 2 ms 下峰值位移 2.548 mm、法向反力 3.272 N，在 5 ms 下为 3.012 mm、2.798 N，均触发目标机械阈值。其余 world 的按钮保持未触发。5 ms 可解析这个样例，2 ms 为 Mani 默认，50 Hz 指令频率不变。测试验证的是局部机械响应，尚未验收策略自主搭墙及按压。两后端短测中，保持关节目标可能在 60°/90° 构型下暂时卸掉前足载荷。因此接触数据对齐试验从诊断性轻微加载开始，课程仍要求自由物理下连续 1 s 真实有效支撑。

三个 GPU smoke 分别使用 32 环境、8 步、一次真实 PPO update。Actor 参数实际变化，损失有限，Checkpoint 可加载，接触容量溢出为 0。使用当前策略的短测未出现按钮成功。各任务样本数和损失见 [smoke 原始数据](../results/push_elevator_unilab/smoke.json)。

GPU 表中的纯物理吞吐按 `worlds × 物理子步 / 秒`，完整吞吐按包含五轮 PPO 梯度更新的 `transitions / 秒`。计时包含 smoke 检查，因此与正式 RSL rollout logger 会有小幅差异。显存是 `nvidia-smi` 整卡峰值，包含桌面。Torch 分配量与保留量、主机 RSS、GPU 利用率、所有行和局部 Reset 耗时保存在 [GPU 原始数据](../results/push_elevator_unilab/gpu_benchmark.json)。

| 配置 | Envs | 物理 steps/s | 环境 transitions/s | PPO transitions/s | PPO s/iter | 整卡峰值 MiB | 全量 Reset ms | Overflow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| loco | 32 | 8,875 | 1,838 | 1,337 | 0.77 | 1060 | 6.98 | 0 |
| loco | 256 | 52,217 | 11,371 | 7,768 | 1.05 | 1094 | 6.72 | 0 |
| loco | 1024 | 103,528 | 24,003 | 16,069 | 2.04 | 1435 | 6.43 | 0 |
| loco | 2048 | 130,317 | 31,149 | 20,155 | 3.25 | 1807 | 6.46 | 0 |
| loco | 3072 | 137,594 | 33,343 | 21,450 | 4.58 | 2325 | 6.63 | 0 |
| loco | 4096 | 144,484 | 35,266 | 22,667 | 5.78 | 2816 | 6.51 | 0 |
| brace | 32 | 8,910 | 701 | 591 | 1.73 | 933 | 7.50 | 0 |
| brace | 256 | 52,030 | 4,360 | 3,499 | 2.34 | 1039 | 7.20 | 0 |
| brace | 1024 | 102,837 | 9,208 | 7,606 | 4.31 | 1367 | 8.45 | 0 |
| brace | 2048 | 123,252 | 11,660 | 9,458 | 6.93 | 1845 | 7.83 | 0 |
| brace | 3072 | 132,449 | 12,251 | 10,575 | 9.30 | 2267 | 13.44 | 0 |
| brace | 4096 | 140,447 | 13,550 | 10,962 | 11.96 | 2793 | 7.32 | 0 |
| button | 1024 | 102,985 | 9,388 | 7,734 | 4.24 | 1379 | 7.22 | 0 |
| loco 复测 | 3072 | 137,761 | 33,255 | 21,562 | 4.56 | 2293 | 6.65 | 0 |

3072 个环境与历史配置一致，Phase I 复测约 21,562 transitions/s、4.56 s/update、2,293 MiB 整卡峰值、76.8% 平均 GPU 利用率，选中行 Reset 6.24 ms。4096 的吞吐增益较小且单次更新更慢，所以正式 Phase I 选 3072。Mani 的每控制周期子步更多，还需要逐子步判断按钮事件，纯物理高吞吐不会直接转化成同等 PPO 吞吐。

交互 Viewer 用 CPU MuJoCo 打开 90° / 1.00 m，实际 Actor 驱动物理，渲染仅在独立显示副本接收仿真状态。另用两个 CPU world 做闭环视频拼接。它们均是工具链验证，运行记录在 `logs/push_elevator_unilab_checks/viewer.log` 与 `logs/push_elevator_unilab_checks/video/forward_05.mp4`。

## 正式运行停止状态与剩余验证

正式 Phase I 运行使用提交 `26793183ff3217475aeb4ac75a0006a122578b60`，3072 个 mjwarp world，从随机初始化的统一 Actor 和 Stage A 启动。按用户最新指示给这次运行发出 SIGTERM，当前 PPO 块完成后安全保存，进程已经退出。共完成 30 次更新、2,949,120 个 transitions，仍处于 Stage A。最后一个训练统计窗口记录 XY RMSE 0.443 m/s、静止均速 0.050 m/s、跌倒率 0%，未通过 0.18 m/s 晋级阈值。

退出前独立运行了 CPU MuJoCo 的 10 个固定命令评估。静止平均速度 0.036 m/s，0.2、0.5、0.8 m/s 前进的 XY RMSE 为 0.206、0.497、0.794 m/s，混合命令 XY/yaw RMSE 为 0.467 m/s、0.416 rad/s。0.5 m/s 工况实际平均速度 0.036 m/s、足端滑移均速约 0.023 m/s、动作饱和率 61.8%、峰值扭矩 22.65 N·m。固定评估未通过，暂未获得走路验收结果。Phase II 和 Phase III 未开展正式训练。mjwarp 的 per-world 姿态写入已在当前 eager 版本验证，其他版本与 CUDA Graph 模式仍需复核。CPU 回放使用固定任务模型，混合大批量训练使用 GPU 后端。35 mm 按钮的完整自主接近、搭墙、按压、恢复仍待后续策略训练与验收。

- 日志与 TensorBoard 位于 `logs/push_elevator_unilab/phase1_loco_20261208/train.log` 和 `logs/push_elevator_unilab/phase1_loco_20261208/loco/events.out.tfevents.*`。
- 停训 Checkpoint 为 `logs/push_elevator_unilab/phase1_loco_20261208/loco/latest.pt`。最终代码已验证可读取 Actor、Critic、优化器和课程状态，并输出有限的 12-D 动作。验证没有执行新的 PPO update。
- 第 30 次更新后的前进闭环视频保存在 `logs/push_elevator_unilab/phase1_loco_20261208/video/forward_05.mp4`。固定评估和停止记录保存在 [评估 JSON](../results/push_elevator_unilab/phase1_fixed_commands.json) 与 [停训 JSON](../results/push_elevator_unilab/phase1_stopped.json)。权重与视频保留在本机工作区。
- 此报告及停止记录随 `feat/push-elevator` 推送。报告提交可用 `git log -1 --format=%H -- docs/GO2_PUSH_ELEVATOR_UNILAB_TRAINING_REPORT.md` 查询，正式运行实际使用的 Commit SHA 固定保存在该次运行的 `loco/contract.json`。

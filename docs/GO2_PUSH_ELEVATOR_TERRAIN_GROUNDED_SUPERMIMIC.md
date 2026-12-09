# Go2 Push Elevator · Terrain-Grounded SuperMimic

2026-12-09。开发使用独立工作区 `/home/yifeiy/ws_supermimic_push_elevator` 和已有分支 `feat/push-elevator`。基线为 `8a15d27964033db8ae76a609a8671b49d5708420`，训练实现为 `a1e7260a4afee7744a8e89b65e0e22cb568aecf3`，诊断和 Viewer 更新为 `e84e322dfebf182f40604737bd5fcf6e4b55bf2d`。算法标识 `go2_terrain_grounded_impulse_bptt`，checkpoint 和采集文件 schema 为 `1`。实验 checkpoint 的 Git metadata 如实记录了采集时的 HEAD 及工作树状态。

**运控基线已恢复，真实采样、W8 自回归与 H32 BPTT 已在 CPU/GPU 跑通。** 3072 环境训练链短测没有接触容量溢出。当前模型仍然高估按钮载荷，长时误差偏大，混合短训未产生自主搭墙或有效按压。本轮只执行有限更新短测。

## 源码来源与历史契约

- 历史 Go2 以 `go2_old_34000_checkpoint_config.json` 及实际 `ckpt_0034000.pt` 为准。检查了 `world_model/`、`imagination/`、`policy/nets.py`、历史训练循环、速度奖励及动作映射。复用 `Policy`、37-D `StateSpec`、`RunningNorm`、速度及步态奖励和 SuperMimic 的折扣目标、λ-return。保留历史 W8、H32、5 帧 42-D term-major 历史和 Gaussian/OU 执行探索。历史配置的 Actor 和 WM micro-batch 都为 512，这里分别用 64、128，完整 batch 仍为 1024。[历史 checkpoint 配置](group_meeting_20261106/data/go2_old_34000_checkpoint_config.json)
- UniLab 迁移对照为 `experiment/go2-velocity-unilab` 的 `bc4d172d5c93239b0e50e32e3481cd83601dff76`。沿用当前任务已经接入的 joint/actuator 顺序、真实控制目标、独立坡度课程与选中世界 reset，采用先前 Go2 迁移验证过的 DR 写入接口。原有 PPO 入口仍可用于对照。[迁移审计](https://github.com/enffft/supermimic/blob/bc4d172d5c93239b0e50e32e3481cd83601dff76/docs/go2_unilab_migration_report.md)
- TGI 参考提交 `377204441d647cf694661a28f583e7c5f6cffd85`，MIT。对照了 ANYmal 的 geometry query、terrain/kinematics、`inputs`、`step_full`、collector/replay 与 `wm_loss`、`imag_step`、`wm_update`、`policy_update`。本实现借鉴解析几何约束、广义接触冲量和可微想象，代码针对 Go2 独立实现。高度栅格、落脚预测、感知扫描、对称增强和 ANYmal 专用采集器均未迁移。场景只有已知的地板、有限支撑面和滑块。[论文](https://arxiv.org/abs/2611.41771) · [源码与许可证](https://github.com/leggedrobotics/terrain-grounded-imagination/tree/377204441d647cf694661a28f583e7c5f6cffd85)
- 用现有 `go2_unilab` Conda 环境。UniLab 1.5.9、UniSim 2.7.1、MuJoCo / mjwarp 3.11.0、Warp 1.16.0、Torch 2.11.0+cu126。GPU 为 RTX 4070 SUPER 12 GB，Driver 535.230.02，Warp CUDA Graph 因驱动 12.2 使用 eager fallback。两个 Conda 环境、驱动和其他工作树均保持现状。

## 实现与数据契约

| 文件 | 职责 |
|---|---|
| `terrain.py`、`contact.py` | 编译场景和 Configuration Bank 的不可变 Tensor 表，解析有限盒体、当前滑块圆柱和地面，Go2 FK 与接触 Jacobian |
| `world_model.py`、`button_dynamics.py` | 自由运动增量、接触概率、受几何约束的力、广义冲量、滚动误差，以及双按钮可微弹簧阻尼 |
| `teacher.py`、`imagination.py`、`rewards.py` | Actor 迁移、统一目标和动作映射、可微任务进度、共享 Mani 奖励和 H32 rollout |
| `unilab/collector.py`、`replay.py` | reset 前采样、子步物理标签、独立 held-out 世界及分层窗口 |
| `trainer.py`、`terrain_training.py`、`terrain_cli.py` | 在线学习、固定时间阶段切换、指标、checkpoint、恢复、数据导出及评估入口 |
| `terrain_viewer.py` | 真实闭环与模型在相同控制目标下的对比，支持 MuJoCo Viewer 和并排视频 |
| `configs/push_elevator/supermimic.yaml` | 训练规模、探索、时间预算、模型和 warmup 参数 |

### 场景、机器人和 Impulse WM

- 保留原生 Go2 和 UniLab 场景。目标沿支撑面 0.90–1.10 m，垂直高度按 `distance × sin(slope)` 计算。30° 下 1 m 对应 0.50 m 安装高度。模型使用有限支撑盒与两个圆柱帽体，保留边、侧面和角的距离。从地面、支撑盒和两个按钮独立生成接触候选，同一身体部位可接触多个表面。
- 足端使用 22 mm 真实碰撞球心。使用原生 Go2 的四个大腿、四个小腿及机身碰撞几何中心，各以三个球近似其主要区域。点 Jacobian 覆盖世界线速度、机身角速度及 FL/FR/RL/RR 顺序的 12 个关节。输入使用 wxyz、世界根线速度和机身根角速度。髋、头、细小连杆和自碰撞仍由真实物理判定，未逐件进入模型。
- 动力学沿用历史 State37 和 canonical 增量。WM 输入包含当前及前一个实际 PD 关节目标、物理 Context16、实际物理步长、按钮状态及每个候选的间隙、法向、相对速度、摩擦和有效性。几何每步重算。法向载荷非负，切向力投影至表面切平面并约束至摩擦锥，因此垂直墙可以传递竖直切向力。
- 输出采用自由增量加受限的有效响应映射。将世界接触力通过 Jacobian 转为广义力，转换线速度增量对应的航向坐标后乘控制周期。使用对角项和低秩耦合响应 v/w/qd，位姿仍由 `StateSpec` 积分。该映射按接触动力学响应学习。Input/delta moments 由真实训练世界更新，验证与想象冻结。1024×3 为默认网络，小规模诊断也验证了 256×3。
- 按钮继续由 MuJoCo 实际 Slide Joint 驱动，直径 35 mm、行程 3.5 mm、阈值 2.5 mm、质量 0.035 kg、弹簧 1000 N/m、阻尼 3 N·s/m。模型对机器人侧同一接触反力沿滑块轴投影，用 10 个固定隐式子步和行程投影积分。分别更新两个按钮，记录末态及步内峰值。真实 MuJoCo 的软限位允许瞬时小幅越界，模型行程硬投影是有意简化。暂用控制周期平均预测力，无法还原真实子步力波形。

### 观测、动作、奖励与更新

- 统一 Actor 为 222→2048→1024→512→256→12，SiLU 与 tanh。输入为 210 本体历史加 12 任务通道。213-D checkpoint 的原列原层完整继承，新增九列零初始化。关节速度和基座角速度缩放保留 0.2 和 0.5，Actor 不读仿真真实接触力、按钮位移或任务进度。Student 首次观测锁存接口沿用现有实现。
- Loco 使用原 `q0 + .25a`、软限位、Kp 40/Kd 1。Mani 的动作范围在混合阶段从历史幅度渐变至完整范围，复用 0.15 rad/control-step 的限制。历史 Gaussian .1，25% Loco 世界采用 OU（σ .3、θ 2）。Mani Gaussian .05。记录 clean、executed 与物理目标，clean 用于历史和动作变化率。Loco DR 使用足端摩擦 0.3–1.2、encoder bias ±0.01 rad、基座 COM 每轴 ±0.025 m，三者进入模型上下文。Mani 按钮参数固定。
- Loco 六类命令、50 Hz、5 s 重采样及所有历史奖励权重保持一致。真值/模型共用 tracking σ² .09、零速基线、方向、姿态和 gait 公式。真实奖励使用执行器传感器，想象使用限幅 PD 力矩。关节加速度都按控制周期差分。Mani 真实/想象共用构型、对位、滑块、恢复及正则公式。真实事件用物理硬锁存，想象用连续承载、稳定时间、按钮峰值和概率近似。首次按压奖励从成功记忆的增量计算，事件奖励不乘 dt，密集项乘一次 dt。
- 85-D 独立 Critic 安装 256→128→1，加入 canonical 机器人状态、任务目标、归一化按钮及物理上下文、支撑构型误差、足载和任务记忆。BPTT 冻结 WM/Critic 参数并保留对输入的导数。Critic 回归 λ-return（γ=.99、λ=.95）。W8 自回归使用真实 joint target，模型每步重查几何。想象固定当前速度命令 0.64 s。软终止以真实任务阈值为中心。
- 默认真实控制 20 ms，纯 Loco 仿真子步 5 ms，混合 2 ms。真实阶段以 30 分钟 100% Loco 起步，随后进入固定 30% Loco / 70% Mani，Actor、WM、Critic 和优化器连续。改变物理步长和场景表时重建 Replay，短期优先更新 WM。真实按压成功才推进每环境的坡度，两次后晋一级，失败保留计数，90° 封顶。预搭墙初始化按压不计入自主坡度晋级。
- 默认 held-out H8 模型误差阈值为 1.0。纯 Loco 检查 Loco 分组，混合同时检查 Loco/Mani。超限期间继续真实采样和 WM 更新，固定时间阶段仍按计划切换。短测可显式设为 `null` 来验证反传路径，下面的容量短测即使用该方式。

### Replay 与 checkpoint

- 在动作前捕获 `state/button/progress`、clean 历史、两个控制目标的锚点、命令及物理上下文，在 UniLab 真实奖励计算后、命令重采样和 autoreset 前保存 `next_state/next_button/next_progress`、奖励、失败和时限。物理子步分别积累每个 collider 和接触对象的真实净力，写入控制周期平均值。同时保存步内按钮峰值、按压和误触事件、实际关节力矩、任务模式及 episode ID。真值合格按压依赖现有真实事件判定。
- 按时间和世界构成 GPU ring，场景存不可变 fixture index。多步窗口跨 episode 或夹具变化后 mask，训练按 Loco / Mani 自由运动 / Mani 接触丰富窗口分层，真实按压提议可小幅加权。每第八个世界留作自然分布验证。结束后训练 checkpoint 保存模型、优化器、归一化、时间、阶段、课程等级和计数、混合分配、动作 ramp、RNG、配置、静态表与机器人哈希。Resume 重建物理和 Replay 并重新采样 warmup，不能逐步确定性续跑。旧 PPO/历史 SM 完整状态不兼容，`--historical-actor`、`--actor-only`、`--init-model` 为明确的不同入口。

## 验证结果

### 历史 Actor 回归

源文件 `go2_velocity_diagonal_slip_3072_2p5h_20261103/ckpt_0034000.pt`，SHA256 `0b3d8e4bb26173d13a6ce0b99d5eecf43005927a8ab2e01947c4d0311009487a`。同一批观测迁移前后最大动作误差 `1.31e-6`。CPU MuJoCo 和 GPU mjwarp 分别执行 10 个固定指令、4 世界、每个 5 s，全部无跌倒，两后端下表精度相同。XY 为 m/s，yaw 为 rad/s。

| 指令 | 实测主分量 | XY RMSE | Yaw RMSE |
|---|---|---:|---:|
| 静止 | 平均平移速率 0.013 | 0.020 | 0.030 |
| 前进 0.20 | vx 0.200 | 0.034 | 0.027 |
| 前进 0.50 | vx 0.489 | 0.082 | 0.035 |
| 前进 0.80 | vx 0.784 | 0.138 | 0.044 |
| 后退 −0.30 | vx −0.262 | 0.061 | 0.032 |
| 左侧移 0.25 | vy 0.249 | 0.044 | 0.031 |
| 右侧移 −0.25 | vy −0.249 | 0.048 | 0.035 |
| 左转 0.50 | yaw 0.498 | 0.018 | 0.076 |
| 右转 −0.50 | yaw −0.467 | 0.021 | 0.082 |
| 混合 (0.45, −0.15, 0.40) | (0.451, −0.156, 0.407) | 0.080 | 0.070 |

3072 世界单次 Loco BPTT 后，5 s 闭环 10 命令仍然零跌倒。0.50 m/s 实测 0.498，XY RMSE 0.082，前进动作饱和 11.5%（迁移基线 10.6%）。右转 yaw RMSE 从 0.082 增到 0.144。混合 checkpoint 在 30°、1 m、从站立开始的 4 世界 × 5 s 中未跌倒，也未自主搭墙或按压。

### 几何、数据与梯度

- 平地及 30°、60°、90° 下，对照 MuJoCo 校验了 13 个中心位置、18 列接触 Jacobian、四足速度、支撑盒有限边界和按钮帽当前位置。测试中心位置容差 0.3 µm、Jacobian 0.6 µm 等效量级。按钮法向间隙对位移的导数为 1，与有限差分一致。垂直墙的竖直切向力保留，满足摩擦锥。
- 60° CPU 随机动作采集导出 64×8 条 transition，其中 4 次真实终止。单测人为缩短部分世界的回合，逐项核对终止前 next state、截断、其他世界与下一回合的隔离。GPU 固定时间换阶段后继续更新，真实 checkpoint 恢复从混合总更新 5 进入 6，训练累计时间由 23.83 s 续到 31.31 s。单测额外验证了非零坡度成功计数与动作 ramp 的恢复。
- 局部梯度测试覆盖 Loco 速度、Mani Base、支撑、对位、滑块位移及软按压记忆。实际 Actor 参数在 H32 更新后变化，WM 参数冻结测试通过。3072 平地、混合更新的 Actor 梯度范数分别为 0.222、0.093。模型短训中无 NaN。
- 按钮单独受力测试在编译出的真实滑块上比较加压、释放和限位。解析积分稳定，测试用的分段 0/3/6 N 平均位移差小于 0.35 mm。90° 原足端闭环诊断约 2.55 mm 峰值，独立 Viewer 回放比较获得 2.75 mm 真值峰值，模型却在 20 ms 时已预测 3.50 mm，且延迟释放。该片段只用于诊断，未进入训练 Replay。

### 持出预测与性能

NSE 为各 StateSpec 分量按历史误差尺度归一化后的平方误差均值。括号是该组有效样本数。分组记录自真实传感器，缺样本时留空。短训的按钮静止误差接近零，表中不将其用作真实按压精度。

| 持出分组 | H1 | H8 | H32 |
|---|---:|---:|---:|
| 3072 混合的 Loco | 1.027 (60) | 0.953 (59) | 7.075 (52) |
| 3072 混合的 Mani | 0.132 (196) | 2.617 (195) | 10.103 (180) |
| 3072 地面支撑 | 0.132 (196) | 2.230 (254) | 9.424 (232) |
| 3072 斜坡支撑 | 0.161 (46) | 10.724 (45) | 未验证 |
| 3072 支撑丢失 | 未验证 | 未验证 | 27.921 (43) |
| 64 混合的 Mani 无接触 | 0.824 (4) | 29.574 (7) | 332.154 (2) |
| 90° 固定双前足诊断 | 0.902 (8) | 未验证 | 未验证 |
| 90° 诊断的支撑丢失 | 未验证 | 20.384 (8) | 未验证 |
| 自主按钮按压 | 未验证 | 未验证 | 未验证 |

3072 混合持出 H1/H8/H32 接触 F1 为 0.312/0.510/0.134，法向力误差为 23.65/49.94/36.94 N，切向力误差为 8.59/12.85/7.89 N。90° 局部模型诊断 H8 接触 precision 0.768、recall 0.663，H8 的样本已经失去持续墙面支撑。真实按压正样本为零，无法评估学习到的按压 precision/recall 与误触率。相同控制下 0.64 s 平地对比的实际/模型累积奖励为 1.60/−0.35，显示当前动力学不宜直接用于无保护的长期 Actor 优化。

| 3072 环境容量短测 | 纯 Loco | 混合 |
|---|---:|---:|
| 真实采集 transitions/s（含传感器与 Replay） | 24,517 | 11,165 |
| 单次更新总耗时 | 27.38 s | 25.68 s |
| 单次 WM 拟合 | 4.77 s | 1.05 s |
| H32 Actor 前向 / 反传 | 7.62 / 10.07 s | 6.36 / 9.34 s |
| Torch peak allocated / reserved | 1.79 / 1.87 GiB | 1.85 / 1.91 GiB |
| Replay 张量 | 1.41 GiB | 1.41 GiB |
| 接触容量溢出 bitmask | 0 | 0 |

容量短测每次采集 32 controls，共 98,304 transitions，配置为一次 WM 拟合、完整 1024 样本 H32 和一次 Critic epoch，含第一次引导开销。正式配置每次 4 次 WM 拟合和 5 个 Critic epochs。上表采集吞吐与端到端训练吞吐应分开比较，短测端到端约 3.6k/3.8k transitions/s。Torch 显存口径不含全部 Warp 缓冲或桌面显存。

### 当前限制

47 项测试通过，包含旧构型与按钮物理回归。已有外部原生模型仅用于旧 CPU 构型测试，新任务可直接加载仓库内的 UniLab Go2 资产。MuJoCo 按钮按压验证成立，当前 WM 的按压时机、接触力及释放仍未达到任务精度。90° 的诊断姿态在 PD 下很快失去支撑，因此未获得充足的 H8/H32 垂直承载数据。少量更新只能证明形状、梯度和执行链成立。模型仍可能在接触、穿透或进度估计上过于乐观。当前短测没有验证自主恢复、正式长程收敛或多随机种子稳定性。GPU 路径以 eager 为基线，本轮未开启或调试 `torch.compile`。

## 复现命令

以下用同一个 shell。默认训练不启动旧 PPO 入口。

```bash
cd /home/yifeiy/ws_supermimic_push_elevator
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=2
GO2_UNILAB_PY=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
GO2_HISTORICAL_ACTOR=/home/yifeiy/ws_supermimic/logs/phase3_training/go2_velocity_diagonal_slip_3072_2p5h_20261103/ckpt_0034000.pt
GO2_TERRAIN_RUN=logs/go2_terrain_teacher
go2_sm() { "$GO2_UNILAB_PY" -m supermimic.push_elevator.terrain_cli "$@"; }
```

评估历史 Actor，运行几何、动力学和兼容性测试。

```bash
go2_sm evaluate "$GO2_HISTORICAL_ACTOR" --legacy --backend mujoco --phase loco --seconds 5
go2_sm evaluate "$GO2_HISTORICAL_ACTOR" --legacy --backend mjwarp --phase loco --seconds 5

GO2_ELEVATOR_ROBOT_XML=/home/yifeiy/ws_supermimic/external/go2_velocity/src/go2_velocity/go2/xmls/go2.xml \
  "$GO2_UNILAB_PY" -m pytest -q tests/test_push_elevator_terrain.py \
  tests/test_push_elevator_unilab.py tests/test_push_elevator_configuration.py
```

导出真实采样数据，短训平地 WM，或用已解双前腿构型采集 90° 承载诊断。所有命令有独立输出目录。

```bash
go2_sm train --backend mujoco --envs 8 --phase mixed --slope 60 \
  --historical-actor "$GO2_HISTORICAL_ACTOR" --collect-only --action-source random --updates 2 \
  --log-dir logs/go2_terrain_collect

go2_sm train --backend mjwarp --envs 256 \
  --historical-actor "$GO2_HISTORICAL_ACTOR" --wm-only --updates 3 \
  --log-dir logs/go2_terrain_wm_smoke

go2_sm train --backend mjwarp --envs 64 --phase mixed --slope 90 --diagnostic-brace-reset \
  --historical-actor "$GO2_HISTORICAL_ACTOR" --wm-only --updates 3 \
  --log-dir logs/go2_terrain_wall_diagnostic
```

正式 Teacher 入口从历史 Actor 开始，使用新 WM/Critic，默认 30 分钟后进入混合阶段，总预算 120 分钟。恢复时重复原运行的配置与时间参数。关闭终端前可用一次 Ctrl-C 在 update 边界保存进度。

```bash
go2_sm train --backend mjwarp --envs 3072 --historical-actor "$GO2_HISTORICAL_ACTOR" \
  --loco-pretrain-minutes 30 --total-training-minutes 120 --log-dir "$GO2_TERRAIN_RUN"

go2_sm train --backend mjwarp --envs 3072 --resume "$GO2_TERRAIN_RUN/checkpoint.pt" \
  --loco-pretrain-minutes 30 --total-training-minutes 120 --log-dir "$GO2_TERRAIN_RUN"
```

评估真实闭环。Mani 省略 `--slope` 时评估全部离散坡度与 90° 的其他沿面距离。

```bash
go2_sm evaluate "$GO2_TERRAIN_RUN/loco_checkpoint.pt" --backend mjwarp --phase loco \
  --output "$GO2_TERRAIN_RUN/loco_eval.json"

go2_sm evaluate "$GO2_TERRAIN_RUN/mixed_checkpoint.pt" --backend mujoco --phase button \
  --slope 30 --distance 1.00 --output "$GO2_TERRAIN_RUN/mani_30_eval.json"
```

键 `T` 切换真实/模型，空格暂停。Viewer 使用分离的渲染状态，真实序列由物理推进，模型接受同一控制目标。增加 `--video 输出.mp4` 可录制并排画面。按钮特写可在 `--slope 90` 下选 `--reset button-contact`，加载归档的局部诊断姿态。

```bash
go2_sm compare "$GO2_TERRAIN_RUN/loco_checkpoint.pt" --case forward_05 \
  --output "$GO2_TERRAIN_RUN/loco_compare.json" --viewer

go2_sm compare "$GO2_TERRAIN_RUN/mixed_checkpoint.pt" --slope 90 --reset brace \
  --output "$GO2_TERRAIN_RUN/wall_compare.json" --viewer

MUJOCO_GL=egl go2_sm compare "$GO2_TERRAIN_RUN/mixed_checkpoint.pt" \
  --slope 90 --reset button-contact --steps 12 \
  --output "$GO2_TERRAIN_RUN/button_compare.json" --video "$GO2_TERRAIN_RUN/button_compare.mp4"
```

## 文件与视频

- [实验结果、配置与日志快照](../results/push_elevator_terrain_grounded/)
- [平地行走对照](../results/push_elevator_terrain_grounded/loco_comparison.mp4) · [30° 双前足对照](../results/push_elevator_terrain_grounded/bracing_30_comparison.mp4) · [90° 双前足对照](../results/push_elevator_terrain_grounded/bracing_90_comparison.mp4) · [90° 按钮特写](../results/push_elevator_terrain_grounded/button_model_comparison.mp4)
- 完整短测 checkpoint、TensorBoard 和导出的 `replay.pt` 保存在本机 `logs/push_elevator_terrain/`。每个运行的 `resolved.json`、`metrics.jsonl`、`*_heldout.json` 或 `replay.pt` 给出对应参数与原始结果。正式运行目录由 `--log-dir` 指定。

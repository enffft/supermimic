# Go2 连续攀爬与双前腿搭墙

设计版本 `approach-brace/2`，开发基线 `f37a34ffd6838942ee085e3bc3557516aa7d980a`，分支 `feat/push-elevator`。上一轮 116 分钟训练在 30° 完成 55,984 个 Mani 回合，稳定搭墙成功为零。墙前闭环 26/32 次出现仰身，双前足同时有效承载为零。本轮把攀爬作为从运控延续的接触转移任务，沿用统一 Actor、UniLab + mjwarp、Terrain-Grounded Impulse WM、W8 训练和 H32 BPTT。 [上一轮训练复盘](GO2_PUSH_ELEVATOR_BRACING_TRAINING_REVIEW.md) · [Legs as Manipulator，§III-A](https://arxiv.org/html/2303.11330#S3.SS1)

## 引导、奖励与动作

**Goal A** 仍位于坡脚后 0.50–0.65 m。横向坐标来自对应的支撑构型，Yaw 指向坡面。远处使用比例反馈与原有速度限幅。距离由 0.35 m 缩短至 0.10 m 时，向上坡轴的指令平滑切换到 0.12 m/s。横向和 Yaw 误差继续修正，偏离朝向或横向通道时沿面推进减弱。越过 Goal A 后记忆继续有效，退回远区时恢复比例反馈及窄幅动作。接近 Goal B 的最后 0.12 m 平滑制动。两只前足的法向承载同时增长时指令逐渐降至零，卸载后根据当时的位置和朝向恢复推进。虚拟速度只供 Teacher 使用。

Mani 接近时保留运控跟踪、步态与站姿奖励。进入攀爬区后，水平朝向坐标系的速度跟踪和 Yaw 跟踪保留至原权重的 65%，Upright、竖直速度和对角步态约束逐渐退出。双前足刚承载时还有少量零速跟踪用于制动，稳定保持期间继续衰减至零。普通 Locomotion 的命令采样、奖励实现及窄幅映射沿用历史契约。

| 奖励项 | Resolved 初值与启用方式 |
|---|---|
| 前足接近 | 每只前足球形碰撞体的表面接触点到各自有限三维支撑点的距离，Gaussian 尺度 0.27 m，权重 1.4。远区留少量引导，接触后弱化粗引导并启用 0.13 m 精调 |
| 前足抬升 | 权重 0.25。近区、低于目标、向上运动且缩短目标距离时起效，按单足承载程度衰减，双足有效承载后关闭 |
| 承载 | 单足强度为 `clamp(Fn / 5 N, 0, 1)`。权重 0.9 乘两前足强度均值及后足地面支撑比例，权重 1.4 乘双足强度乘积、两后足支撑及连续稳态质量 |
| Root Pose | Goal B 的位置和四元数分别计分，权重基值 1.0 与 0.6。近区从 20% 随单足及双足有效承载升至 100%，双足承载时完整启用。参考关节角仅用于构型 FK 和渲染 |
| 安全与事件 | 保留滑移、非预期碰撞、误触及跌倒惩罚。稳定搭墙首次事件 +3，跌倒 −2 |

真实环境使用控制步边界的实测前足法向力，Imagination 从 Replay 起点读取同一边界的承载，后续每步使用 WM 预测的法向力。二者共用指令、奖励、动作映射和速率限制。分组接触预测、损失、归一化及 Replay 采样策略沿用现有实现。

远区使用软限位裁剪后的 `q0 + 0.25a`。近区将训练扩幅系数和连续区域权重相乘，保留每控制步 0.15 rad 的目标变化率限制。扩幅从 0.05 起，经最多 100 次合格混合 Actor 更新升至 1.0。每个安全窗口需要至少 32 个自主回合和 32 个攀爬结果，接近前跌倒率上限 10%，攀爬跌倒率上限 20%。攀爬结果包括近区跌倒，或已经越过 Goal A 0.10 m、向支撑区抬足、或取得单前足有效承载的回合。原地停留的近区回合不提供扩幅信用。WM warmup 或模型精度门槛暂停 Actor 时扩幅计数保持原值。

## 15° 到 90° 的完整课程

正式搭墙在 mjwarp 中按 `[15, 20, 30, 40, 50, 60, 70, 80, 90]` 晋级，分配 30% Loco、70% Mani。Mani 每个环境从 15° 起步，分别累计两次清洁的自主稳定搭墙结果，再在下一次 Reset 切换坡面几何、目标和构型。失败保留已有成功次数，90° 封顶。训练 Reset 各一半为普通站立和墙前站立。预搭墙诊断起点无晋级资格，按钮按压任务关闭。

沿用原成功条件，包括真实自主到达、两前足各至少 2.5 N、两后足触地、构型误差及速度和滑移门槛连续满足 1 秒，以及回合结算无跌倒、误触或非预期碰撞。单元测试人工结算成功事件，覆盖 15°→20°→30°、所有后续级别、失败保留计数、独立 reset 写入坡面、90° 封顶及 20° 一次成功时的 checkpoint 进度恢复。

15° 和 20° 各生成 30 条有效记录，覆盖五种沿面距离、三种横向偏移、两种标记腿。原求解器、静态力约束和已有 30° 到 90° 记录均保留。下表取沿面 1.00 m、横向 0 m 的 FL 名义记录。高度按坡面本身计算，按钮帽还有原有突出量。低坡度构型具有较小的机身仰角。

| 坡度 | 沿面 1.00 m 的高度 | 构型 Root Z | 构型机身仰角 |
|---|---:|---:|---:|
| 15° | 0.259 m | 0.229 m | 8.44° |
| 20° | 0.342 m | 0.281 m | 14.59° |
| 30° | 0.500 m | 0.295 m | 38.31° |
| 90° | 1.000 m | 0.445 m | 78.46° |

两级新增构型均通过现有几何、IK 和静力筛选。构型可行性与策略闭环稳定保持分别记录。 [构型覆盖](../results/push_elevator_configuration/brace_bank_summary.json)

## 目标构型 Play

真实或 WM 预测 Go2 使用正常材质，半透明青色 Go2 的 alpha 为 0.35。Ghost 从当前 TaskKey 所选的同一条 Configuration Bank 记录取 19 维 qpos，并在独立的 `MjData` 中做 FK。渲染器只追加 MuJoCo scene geoms。Goal A 画出水平朝向，Goal B 展示 Root 坐标轴，同时标注 FL、FR 支撑点和按钮目标。两视图及 MP4 共用同一构型。使用 `G` 切换 Ghost、`M` 切换标记、`T` 切换真实与预测、空格暂停。播放启动时打印选中构型，播放中每秒输出距离、虚拟速度、Root 误差、FL/FR 法向力、有效动作幅度和连续保持时间。对应数值也写入 JSON trace。

已渲染并检查 15°、30°、60°、90°，并验证 MP4 输出和按键回调。自动化检查 60° 时另外使用 1.05 m 沿面距离及 +0.10 m 横向偏移，逐网格核对 FK 并验证真实 qpos 与显示快照保持原值。 [15° 截图](../results/push_elevator_approach_brace/continuous_climb/ghost_15deg.png) · [90° 截图](../results/push_elevator_approach_brace/continuous_climb/ghost_90deg.png)

## 短程验证

- CPU MuJoCo 使用继承的纯运控 Actor，15° 每组 16 世界、10 秒。普通站立到 Goal A 的平均初距 0.370 m，平均最近 0.053 m，16/16 越过 Goal A 至少 0.10 m，5/16 出现双前足同时有效承载。墙前站立 16/16 越过 Goal A，16/16 出现双前足同时有效承载。两组均无跌倒，稳定保持均为 0/16。普通站立近区平均前进指令 0.120 m/s，双足有效承载时为 0，丢失双足承载后的首步均值为 0.088 m/s。
- 同一批普通起点和 2 秒预算，实际推进的折扣回报为 1.201，零动作站立为 0.291。可控的状态与承载探针验证抬足接近优于原地仰身，有效承载从零到单足、双足依次得分更高，倒地低于稳定支撑。真实与 Imagination 的主要成型奖励数值对齐，预测法向力与 H32 Actor 路径均得到有限非零梯度。
- GPU 短测为 128 个 mjwarp 世界、12 个收集更新周期、48 次 W8 WM 优化和 2 次实际 H32 Actor 更新。前 8 个周期用于 warmup，第 9 和第 12 个周期因 Mani H8 精度门槛暂停 Actor。两次 Actor 梯度范数为 1.022 和 1.071，权重实际改变。训练标量与三个模型参数均为有限值，接触容量溢出为零。用同一配置从第 12 次更新恢复到第 13 次，课程、成功次数和扩幅计数均保留。更改环境数量后严格恢复检查拒绝启动。
- 纯运控基线和短测策略均通过 10 组固定指令，每组 8 世界、5 秒，两次均无跌倒。平均 XY RMSE 由 0.088 升至 0.098 m/s，Yaw RMSE 由 0.102 升至 0.112 rad/s。RTX 4070 SUPER 的 CUDA 驱动为 12.2，mjwarp 此次以 eager 模式运行。短测用于验证训练链路，实际晋级到更高坡度仍需闭环学会稳定搭墙。 [验证结果](../results/push_elevator_approach_brace/continuous_climb/validation.json)
- 67 项测试通过，覆盖搭墙引导、课程、Terrain、UniLab、历史运控奖励及构型。

## 正式训练、恢复和 Play 命令

`--brace-from-loco` 校验机器人、Actor/WM/Critic 张量契约、仿真时步以及兼容场景，允许向纯运控源的坡度序列加入有效低坡度记录。保留 Actor、WM、WM 归一化、Critic 及 Actor/WM 优化器，重新初始化 Critic 优化器、Replay、课程、累计训练时间和扩幅。严格 `--resume` 仍匹配整个 resolved 配置和 bank hash，恢复逐环境坡度、成功信用及训练计数。旧 30° 搭墙运行继续存放在历史目录，正式命令使用独立目录和纯运控权重。

下面用绝对路径定位源码和 checkpoint，可以从 `~` 或其他目录执行。首次训练使用 `--brace-from-loco`。训练保存 `checkpoint.pt` 后，可用 `--resume` 继续同一次运行。

```bash
GO2_BRACE_ROOT=/home/yifeiy/ws_supermimic_push_elevator
GO2_BRACE_PY=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
GO2_BRACE_RUN="$GO2_BRACE_ROOT/logs/go2_terrain_continuous_climb"
GO2_BRACE_SOURCE="$GO2_BRACE_ROOT/logs/go2_terrain_teacher_150m_120m/loco_checkpoint.pt"
go2_brace() {
  PYTHONPATH="$GO2_BRACE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2 \
    "$GO2_BRACE_PY" -m supermimic.push_elevator.terrain_cli "$@"
}

go2_brace train --phase approach_brace --backend mjwarp --envs 3072 \
  --brace-from-loco "$GO2_BRACE_SOURCE" --total-training-minutes 120 \
  --log-dir "$GO2_BRACE_RUN"

go2_brace train --phase approach_brace --backend mjwarp --envs 3072 \
  --resume "$GO2_BRACE_RUN/checkpoint.pt" --total-training-minutes 120 \
  --log-dir "$GO2_BRACE_RUN"

GO2_BRACE_CHECKPOINT="$GO2_BRACE_RUN/approach_brace_checkpoint.pt"
go2_brace play "$GO2_BRACE_CHECKPOINT" --slope 15 --distance 1.0 --reset standing --steps 500 \
  --output "$GO2_BRACE_RUN/evaluation/play_15deg.json"
go2_brace play "$GO2_BRACE_CHECKPOINT" --slope 30 --distance 1.0 --reset standing --steps 500 \
  --output "$GO2_BRACE_RUN/evaluation/play_30deg.json"
go2_brace play "$GO2_BRACE_CHECKPOINT" --slope 90 --distance 1.0 --reset standing --steps 500 \
  --output "$GO2_BRACE_RUN/evaluation/play_90deg.json"
```

正式训练保存首个 checkpoint 前，可将 Play 命令中的 `GO2_BRACE_CHECKPOINT` 设为 `$GO2_BRACE_ROOT/logs/go2_terrain_continuous_climb_checks/smoke/approach_brace_checkpoint.pt` 来查看本机短测结果。将 `play` 换为 `compare` 并传入 `--video <path.mp4>` 或 `--screenshot <path.png>` 可后台录制，两种输出均包含 Ghost 和目标标记。正式训练启动时打印完整课程状态，并写入配置、TensorBoard 和逐更新指标。正式 120 分钟训练等待确认后执行。 [正式 Resolved 配置](../results/push_elevator_approach_brace/continuous_climb/resolved.json) · [短测 Resolved 配置](../results/push_elevator_approach_brace/continuous_climb/smoke_resolved.json)

## 低按钮训练和预览

低按钮库覆盖全部九个坡度，每个坡度使用沿面 0.70、0.75、0.80 m 三档。名义距离为 0.75 m，对应 90° 时按钮帽中心高 0.750 m，15° 时高约 0.198 m。使用原构型求解器重新生成了 162 条有效记录，并在 MuJoCo 中核对全部 27 组名义横向配置的按钮高度和前足目标 FK。 [低按钮配置](../configs/push_elevator/low_button_preview.yaml) · [构型覆盖](../results/push_elevator_configuration/low_button_preview/brace_bank_summary.json)

训练时用 `--low-buttons` 选取 0.75 m 名义构型，从 15° 到 90° 的九级课程保持启用。首次运行使用新目录和 `--brace-from-loco`，保存后用同一几何设置及 `--resume` 续训。1.00 m 的历史 checkpoint 按其原设置严格恢复。

使用正式的 3,072 环境设置验证了 0.75 m 冷启动和一次恢复更新。2,150 个 Mani 环境从 15° 开始，记录从第 1 次更新续至第 2 次，接触容量零溢出。遗漏 `--low-buttons` 时，Resume 会拒绝不同的场景和构型库。

0.75 m 正式运行于第 66 次更新停止，累计 28 分 39 秒。真实回放定位了动作扩幅的触发作用，以及停训策略和 H32 预测各自的退化。 [低按钮训练复盘](GO2_PUSH_ELEVATOR_LOW_BUTTON_TRAINING_REVIEW.md)

```bash
GO2_BRACE_LOW_RUN="$GO2_BRACE_ROOT/logs/go2_terrain_continuous_climb_low_buttons"
go2_brace train --phase approach_brace --backend mjwarp --envs 3072 --low-buttons \
  --brace-from-loco "$GO2_BRACE_SOURCE" --total-training-minutes 120 \
  --log-dir "$GO2_BRACE_LOW_RUN"

go2_brace train --phase approach_brace --backend mjwarp --envs 3072 --low-buttons \
  --resume "$GO2_BRACE_LOW_RUN/checkpoint.pt" --total-training-minutes 120 \
  --log-dir "$GO2_BRACE_LOW_RUN"
```

使用上面定义的 `go2_brace` 在 90° 观察真实机器人、半透明支撑构型与降低后的按钮。`--slope` 可替换为课程中的任意一档，`--distance` 可设为三个沿面距离之一。

```bash
GO2_BRACE_PREVIEW="$GO2_BRACE_ROOT/logs/go2_terrain_continuous_climb_checks"
GO2_BRACE_LOW_BANK="$GO2_BRACE_ROOT/results/push_elevator_configuration/low_button_preview/brace_bank.json.gz"
go2_brace play "$GO2_BRACE_PREVIEW/smoke/approach_brace_checkpoint.pt" \
  --bank "$GO2_BRACE_LOW_BANK" --slope 90 --distance 0.75 --reset wall_front --steps 400 \
  --output "$GO2_BRACE_PREVIEW/low_button_play.json"
```

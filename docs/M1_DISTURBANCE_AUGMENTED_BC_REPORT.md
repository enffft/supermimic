# M1 CoMotive 扰动增强 BC 与闭环稳定性

## 物理扰动及专家标签

本轮按 DART 的数据采集思路，在冻结的 Teacher #1300 执行时注入扰动，采集 Teacher 从受扰真实状态发出的纠错动作。Teacher 继续以 50 Hz 使用 B 表、原 PPO 权重及真实抓取后的持球辅助。扰动配置使用固定的轻度与标准两档，轻度为标准幅度的 0.5 倍。[DART 论文](https://proceedings.mlr.press/v78/laskey17a.html)

| 标准扰动 | 每通道幅度上限 |
|---|---:|
| 出生 X、Y | 0.03 m |
| 出生 yaw | 0.10 rad |
| 出生 roll、pitch | 0.025 rad |
| 出生腿部关节位置 | 0.02 rad |
| 出生水平速度 | 0.05 m/s |
| 出生世界坐标偏航角速度 | 0.10 rad/s |
| 腿部位置命令 | 0.04 rad |
| 轮速命令 | 0.60 rad/s |
| 机械臂位置命令 | 0.015 rad |

每个布局用确定性独立随机流采样出生状态和执行扰动。出生只更新机器人状态，保留场景和任务目标。使用编译后的 MuJoCo 模型检查关节范围、碰撞深度和状态有限性，拒绝不合格样本并重采样。更新状态后刷新 FK、接触及 TCP，结合 TCP Jacobian 与广义速度计算首帧 TCP 速度。

每场第一次执行扰动在第 5–16 步启动。每次在一个控制分组上施加 5–15 步的正弦平方包络。腿部分为独立关节和左右不对称两种模式。轮速分为同向、差速及单侧三种模式。腿、轮、臂分组的事件概率分别为 50%、42%、8%。接近、转向及出生后前 3 秒内的事件使用 25–33 步间隔，其余使用 68–75 步间隔。夹爪命令按原计划执行。

控制时刻的观测读取真实状态及上一帧实际动作。冻结 Teacher 由这个物理状态生成未扰动的 `teacher_exec41` 和 `teacher_motor23`。最终运动命令叠加物理单位扰动并投影到已有执行边界，每步另存 `executed_motor23`、请求及实际扰动、事件分组和强度。两次合同检查分别核对 `compose_motor23(teacher_exec41)` 和 `teacher_motor23`，以及 `executed_motor23` 和 `lane.last`。训练打包时逐帧验证下一观测中的上一动作与实际执行历史完全一致，并校验从专家命令到实际动作的物理差值。

## Teacher 扰动预验证

从原训练集按球数各抽 10 个布局，共 40 场。两档使用相同布局和随机种子。干净结果来自同场原始示教。

| Teacher 条件 | 首球双指接触 | 首球抬升 | 整场完成 | 跌倒 | 掉球 |
|---|---:|---:|---:|---:|---:|
| 干净 | 40/40 | 40/40 | 38/40 | 0 | 0 |
| 轻度 | 40/40 | 40/40 | 35/40 | 0 | 0 |
| 标准 | 40/40 | 40/40 | 36/40 | 0 | 0 |

以 Teacher 当时的参考帧为基准，在扰动开始、结束及结束后 0.30 s 读取跟踪误差。轻度 3,073 个完整事件中，腿部均值从结束时 0.04042 rad 降至 0.04012 rad。标准 3,198 个完整事件中，腿部从 0.04173 降至 0.04084 rad，yaw 从 0.04526 降至 0.04489 rad。底盘 XY 及 TCP 误差均值没有同步下降。两档均达到首球和整场门槛，按预验证幅度进入正式采集。事件中约 45% 开始于物理接近或转向期，低于约 60% 的设计建议。每场在出生后的 0.32 s 内单独覆盖一次早期执行扰动。[逐项采集与恢复数据](results/m1_disturbance_augmented_bc/collection.json)

## 正式示教

原训练分区的 800 个布局各采一条轻度和一条标准轨迹，并保留 800 条干净轨迹。另对原验证分区的 100 个布局各采两档独立轨迹，使用独立种子。800/100/100 的布局分区按原 checkpoint 核对，固定和随机外部测试布局沿用旧报告的集合。

| 示教条件 | 轨迹 | 实采帧 | 首球抬升 | 整场完成 | 跌倒 | 掉球 |
|---|---:|---:|---:|---:|---:|---:|
| 轻度训练 | 800 | 4,005,256 | 800 | 761 | 0 | 0 |
| 标准训练 | 800 | 3,998,044 | 800 | 758 | 0 | 1 |
| 轻度验证 | 100 | 507,141 | 100 | 96 | 0 | 0 |
| 标准验证 | 100 | 500,529 | 100 | 91 | 0 | 0 |

正式新增 1,800 条轨迹，共 9,010,970 帧。标准训练中 1 场掉球，监督掩码排除终止前最后 25 帧，其余受扰和恢复过程仍保留。轻度和标准训练分别记录 64,315 和 64,219 次扰动，其中 44.9% 开始于接近或转向阶段。所有场景首次扰动早于旧 Student 的 0.54 s 偏离中位数。整次采集中，专家分解重建和实际执行动作检查的最大归一化误差均为 0。

## 旧权重的输入敏感性

在 24 个原验证布局抽取 384 次正负探针，保持各样本的前 32 帧历史与其余观测不变。改变本体时，roll、pitch、yaw 幅度分别为 0.02、0.02、0.08 rad，并同时给水平速度和偏航速度加入小幅偏移。表中为扰动前后的动作差 RMS。此测试测量局部输入敏感性，物理恢复情况以闭环评测为准。

| 当前观测内被改动的字段 | Action 腿部 rad | Action 轮速 rad/s | Torque N·m | 合成腿部 rad | 合成轮速 rad/s |
|---|---:|---:|---:|---:|---:|
| 上一帧腿部目标，±0.04 rad | 0.01347 | 0.08271 | 6.971 | 0.03732 | 0.08271 |
| 上一帧轮速目标，±0.60 rad/s | 0.00347 | 0.23347 | 3.530 | 0.01686 | 0.23347 |
| 本体姿态和速度 | 0.00164 | 0.04900 | 1.600 | 0.00791 | 0.04900 |

完整响应包括机械臂和夹爪通道。[输入探针数据](results/m1_disturbance_augmented_bc/input_sensitivity.json)

## 继续训练协议

从 `student_best.pt` 加载完整网络、观测和动作归一化以及原三项损失尺度。AdamW 重新建状态，学习率 1e-4，梯度范数限为 1.0。干净、轻度、标准数据每批分别取 205、154、153 个完整 32 帧序列，对应 40.04%、30.08%、29.88% 的有效监督帧。序列不跨回合，使用同回合的前 32 帧实际执行历史作无梯度 burn-in。训练窗口给出生后前 3 秒、执行扰动及恢复窗口更高的抽样权重，并使用上一轮的阶段损失权重。验证使用全部有效窗和带掩码的尾段。三项损失等权监督未扰动的目标、完整等效力矩与合成命令。原动作和观测归一化全程沿用。

打包数据用 CPU 磁盘映射存储，每次只将一个 batch 传入显存。每 5 个 epoch 保存独立权重，监督最佳权重按干净 40%、轻度 30%、标准 30% 的验证损失加权选择。先在固定 20 场对照 epoch 10、20、30 和监督最佳。闭环选择依次比较整场成功、抬升、双指接触、5 秒无跌倒、最近 TCP 距离及首次偏离时间。随机 40 场及保留 100 场只评估固定集选出的权重。闭环 Student 使用原始物理观测、动作历史、物理辅助及换球逻辑。

## 拟合结果

30 个 epoch 共 18,270 次更新。拟合循环耗时 303.86 s，PyTorch 峰值显存分配 368 MiB。旧归一化下，干净和扰动验证集中触发 ±15 裁剪的观测分量分别占 0.00180% 和 0.00182%。末轮裁剪前 GRU、Action Head、Torque Head 的平均梯度范数分别为 0.0551、0.0380、0.0342。

| 权重 | 干净总 MSE | 扰动 Action MSE | 扰动 Torque MSE | 扰动 Motor23 MSE | 扰动总 MSE | 加权验证 |
|---|---:|---:|---:|---:|---:|---:|
| 初始化 | 0.004462 | 0.001124 | 0.009599 | 0.001836 | 0.012559 | 0.009337 |
| 验证最佳，epoch 28 | 0.003147 | 0.000606 | 0.003063 | 0.000738 | 0.004406 | 0.003905 |
| 最终，epoch 30 | 0.003178 | 0.000598 | 0.003107 | 0.000732 | 0.004437 | 0.003936 |

从初始化至验证最佳，扰动验证接近、转向、扰动发生、扰动后 15 帧的 Motor23 MSE 分别由 0.002746、0.002005、0.005466、0.002071 降至 0.001078、0.000894、0.001792、0.000658。训练产物最初的指标字段含 NumPy 标量，阻断了默认安全加载。修正字段序列化后，验证了七份快照与原训练张量逐一相等，原始快照另存于 `bc/raw_checkpoints/`。[每轮损失、物理单位 RMSE、梯度和 checkpoint 校验值](results/m1_disturbance_augmented_bc/training.json)

## 固定集权重选择

| 权重 | 5 s 无跌倒 | 最终跌倒 | 最近 TCP 距球中位数 | 首次显著偏离中位数 |
|---|---:|---:|---:|---:|
| epoch 10 | 18/20 | 14/20 | 585 mm | 0.93 s |
| epoch 20 | 20/20 | 11/20 | 637 mm | 1.02 s |
| epoch 30 | 19/20 | 5/20 | 723 mm | 0.96 s |
| 验证最佳 epoch 28 | 20/20 | 3/20 | 703 mm | 0.95 s |

四个权重的真实抓取、抬升与整场完成均为 0/20。按预定顺序，epoch 20 与 epoch 28 在 5 s 无跌倒数上持平，epoch 20 的 TCP 更接近首球，因此用 `student_20.pt` 做随机集和保留集评估。若单看固定集最终跌倒数，epoch 28 最少。

## 独立闭环结果

以下结果使用第 20 epoch 权重。三组均按正常出生条件运行，持球辅助仍需真实抓取和抬升后才会触发。Teacher 与原 Student 的基线指标由对应布局的归档回放重新计算。

| 评测集 | Teacher 整场完成 | 原 Student 首球抬升 | 扰动增强 Student 首球抬升 | 原 Student 跌倒 | 扰动增强 Student 跌倒 |
|---|---:|---:|---:|---:|---:|
| 固定 20 场 | 19/20 | 0/20 | 0/20 | 18/20 | 11/20 |
| 随机 40 场 | 39/40 | 0/40 | 0/40 | 34/40 | 14/40 |
| 保留 100 场 | 96/100 | 0/100 | 0/100 | 82/100 | 48/100 |
| 合计 | 154/160 | 0/160 | 0/160 | 134/160 | 73/160 |

| 指标和评测范围 | Teacher | 原 BC | 扰动增强 BC |
|---|---:|---:|---:|
| 1 s 无跌倒，160 场 | 160/160 | 160/160 | 160/160 |
| 3 s 无跌倒，160 场 | 160/160 | 160/160 | 160/160 |
| 5 s 无跌倒，160 场 | 160/160 | 158/160 | 159/160 |
| 首次显著偏离中位数，160 场 | — | 0.54 s | 1.04 s |
| 实际双指接触，160 场 | 160/160 | 0/160 | 0/160 |
| 首球真实抬升，160 场 | 160/160 | 0/160 | 0/160 |
| 整场完成，160 场 | 154/160 | 0/160 | 0/160 |
| 实际落框球数，160 场 | 394 | 0 | 0 |
| 发生跌倒，160 场 | 0/160 | 134/160 | 73/160 |
| 掉球事件，160 场 | 0 | 0 | 0 |
| 首球最近 TCP 距离中位数，外部 60 场 | 4.0 mm | 552.9 mm | 613.0 mm |
| 腿臂实际关节加速度 RMS 中位数，外部 60 场 | 4.840 rad/s² | 21.737 rad/s² | 7.273 rad/s² |
| 轮速命令变化率 RMS 中位数，外部 60 场 | 2.241 rad/s² | 15.250 rad/s² | 4.763 rad/s² |
| 接地侧滑 RMS 中位数，外部 60 场 | 0.0097 m/s | 0.0682 m/s | 0.0272 m/s |

扰动增强推迟了误差累积并减少了跌倒。仅在各自发生跌倒的回合中，跌倒时间中位数由 44.24 s 延后至 78.20 s。外部 60 场前 5 s 最大倾斜角的逐场中位数由 11.96° 降至 5.30°。与此同时，首球最近距离中位数增加 60 mm，依然没有双指接触或抬升。1 s 和 3 s 存活率原本已达 100%，这两个阈值看不出改善。

### 误差累积与首次偏离

为沿用旧口径，首次显著偏离定义为连续 5 帧至少满足以下一项并取首帧。机身位置差超过 0.10 m，TCP 位置差超过 0.06 m，或目标序号不同。新权重的 160 场首次偏离均由 TCP 条件触发，其中 158 场在 Teacher 的接近阶段。这个指标度量同步轨迹差。跌倒和首球最近距离分别衡量姿态失控和实际接近结果。

外部 60 场的 TCP 偏差中位数，在 0.20–1.00 s 区间的平均增长速度由 0.114 m/s 降到 0.060 m/s。在相同仿真时刻和相同目标序号上对齐，两代 Student 的逐场 RMS 中位数如下。

| 时间窗 | 偏航角 RMS，原 BC → 扰动增强 | 腿部合成目标 RMS，原 BC → 扰动增强 | 轮速目标 RMS，原 BC → 扰动增强 |
|---|---:|---:|---:|
| 前 1 s | 0.078 → 0.051 rad | 0.100 → 0.115 rad | 1.067 → 1.142 rad/s |
| 前 3 s | 0.298 → 0.118 rad | 0.178 → 0.146 rad | 2.254 → 1.391 rad/s |
| 前 5 s | 0.433 → 0.128 rad | 0.214 → 0.143 rad | 2.539 → 1.272 rad/s |

| 首次偏离时的逐场中位数，外部 60 场 | 原 BC | 扰动增强 BC |
|---|---:|---:|
| 机身绝对偏航差 | 0.100 rad | 0.105 rad |
| Action Head 腿部目标 RMS | 0.098 rad | 0.101 rad |
| Action Head 机械臂目标 RMS | 0.024 rad | 0.013 rad |
| Action Head 夹爪目标绝对差 | 0 m | 0 m |
| Torque Head 误差 RMS | 12.887 N·m | 12.164 N·m |
| Motor23 腿部合成目标 RMS | 0.124 rad | 0.151 rad |
| Motor23 轮速目标 RMS | 1.389 rad/s | 1.591 rad/s |
| Motor23 臂部合成目标 RMS | 0.024 rad | 0.013 rad |

首次偏离在新权重上更晚到来，但两组到达各自偏离时刻时，腿轮输出仍有较大误差。逐场数据另含碰撞、倾角、跌倒时间、任务阶段与偏离触发条件。[配对评测数据](results/m1_disturbance_augmented_bc/evaluation.json)

### 恢复分布与失效诊断

从每档训练数据按球数各抽 20 个布局，在 0.54 s 与同布局干净 Teacher 比较。表中 Student 两列来自外部 60 场，均与该场的 Teacher 对照。标准扰动覆盖了新权重的典型偏航与 TCP 偏差，但新旧 Student 的腿部实际位置、轮速及动作历史偏差均超出标准扰动的第 95 百分位。这些是同一时刻的边缘分布，还需用实测闭环轨迹判断各误差是否同时出现。

| 0.54 s 的偏差 | 轻度扰动第 95 百分位 | 标准扰动第 95 百分位 | 原 Student 中位数 | 扰动增强 Student 中位数 |
|---|---:|---:|---:|---:|
| 偏航 | 0.034 rad | 0.066 rad | 0.098 rad | 0.034 rad |
| TCP 位置 | 0.016 m | 0.029 m | 0.065 m | 0.025 m |
| 腿部实际位置 | 0.013 rad | 0.026 rad | 0.090 rad | 0.063 rad |
| 实际轮速 | 0.311 rad/s | 0.606 rad/s | 1.063 rad/s | 1.249 rad/s |
| 上一帧腿部目标 | 0.012 rad | 0.024 rad | 0.118 rad | 0.092 rad |
| 上一帧轮速目标 | 0.490 rad/s | 0.925 rad/s | 1.288 rad/s | 1.290 rad/s |

- **双 Head 的先后顺序。** 在 60 个外部场景中，两代策略均先在 Torque Head 越过连续 5 帧 0.025 rad RMS 的等效位置误差阈值。新权重的 Torque 和 Action 越限中位时间分别是 0.08 s 和 0.20 s，原权重是 0.06 s 和 0.14 s。该诊断使用 Torque 除以执行增益后的等效位置与对应 Action 通道，给出了首批值得检查的动作。
- **上一动作依赖。** 在相同的验证输入探针上，上一帧腿部扰动引起的 Torque 变化由 6.971 降到 5.404 N·m，上一帧轮速扰动引起的轮速输出变化由 0.233 增到 0.251 rad/s，本体姿态与速度扰动引起的 Torque 变化由 1.600 降到 0.477 N·m。当前权重仍对上一动作有明显响应。[扰动增强权重的输入探针](results/m1_disturbance_augmented_bc/input_sensitivity_augmented.json)
- **GRU 隐藏态。** 在首次偏离时刻，同一网络读取 Teacher 历史和自身闭环历史的隐藏态差 RMS，中位数由 0.577 增至 0.650。由于网络权重和偏离时刻均不同，这个数值只说明新策略发生偏离时仍出现明显的历史分布差异。它无法单独确定 GRU、双 Head 或物理状态之间的因果方向。[早期覆盖与隐藏态诊断](results/m1_disturbance_augmented_bc/early_diagnostics.json)

下一阶段的 DAgger 设计可以由 Time-to-divergence 与覆盖结果约束。在训练布局上优先保存出生后 0–3 s 的实际 Student 状态、执行历史和 GRU 预热窗口，从 Torque 首次越限到 TCP 首次越限之间提高采样密度。对这些真实状态调用冻结的 #1300 Teacher，单独检查其能否恢复支撑和接近，再决定怎样纳入监督数据。保留当前数据划分，分别跟踪最近 TCP 距离、接触和跌倒，避免把仅延长存活时间当作接近改善。

### 代表性回放

- 固定三球场景 `e7eaee7d9066-31e0539b3332-3-00000000000164a6` 在批量评测中完成整个 11,100 步预算且无跌倒，最近距首球 153 mm，仍未发生双指接触。
- 固定一球场景 `e7eaee7d9066-31e0539b3332-1-00000000000163e1` 在批量评测中约 7.18 s 跌倒。可视化单场回放已运行 600 步，未接触目标。单场与批量环境的终止轨迹有差异。
- 三组评测没有抓取成功的 Student 场景。

## 复现命令

在工作站启用以下环境。示教、训练权重、逐帧回放和训练日志保存在 `logs/m1_multiball/student_disturbance.10nHtjvN/`。原始示教与权重分别位于 `$old/demos`、`$old/bc/student_best.pt`。新采集数据分别位于 `light_train/`、`standard_train/`、`light_validation/` 和 `standard_validation/`。选中、监督最佳和最终权重分别位于 `bc/student_20.pt`、`bc/student_best.pt` 和 `bc/student_30.pt`。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
old=logs/m1_multiball/student_bc.VE5O70DU
teacher=logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt
run=$(mktemp -d logs/m1_multiball/student_disturbance.XXXXXXXX)

collect_level() {
  local name=$1
  shift
  python -m supermimic.sugarv2.student_train collect --teacher "$teacher" --clean-data "$old/demos" \
    --disturbance "$name" --split train --per-count 10 --seed 2390 --cpus "$@" \
    --output "$run/preflight_$name"
  python -m supermimic.sugarv2.student_train collect --teacher "$teacher" --clean-data "$old/demos" \
    --disturbance "$name" --split train --seed 4182 --batch 80 --cpus "$@" \
    --output "$run/${name}_train"
  python -m supermimic.sugarv2.student_train collect --teacher "$teacher" --clean-data "$old/demos" \
    --disturbance "$name" --split validation --seed 5182 --batch 50 --cpus "$@" \
    --output "$run/${name}_validation"
}
collect_level light 0 2 4 6 8
collect_level standard 10 12 14 16 18

python -m supermimic.sugarv2.student_train diagnose-inputs --checkpoint "$old/bc/student_best.pt" \
  --data "$old/demos" --output "$run/input_sensitivity.json"
python -m supermimic.sugarv2.student_train fit --initialize "$old/bc/student_best.pt" --data "$old/demos" \
  --light-data "$run/light_train" "$run/light_validation" \
  --standard-data "$run/standard_train" "$run/standard_validation" \
  --learning-rate 1e-4 --epochs 30 --sequence 32 --batch 512 --save-every 5 --output "$run/bc"
```

```bash
run=logs/m1_multiball/student_disturbance.10nHtjvN
out=$(mktemp -d)
random_root=logs/m1_multiball/teacher_full_residual_dynamic_bank_240min/eval_final.4Mudn8Jl
fixed=()
random=()
for count in 1 2 3 4; do
  fixed+=(--bank "logs/m1_multiball/eval_$count")
  random+=(--bank "$random_root/random_$count")
done
for tag in 10 20 30 best; do
  python -m supermimic.sugarv2.student_train evaluate --checkpoint "$run/bc/student_$tag.pt" \
    --teacher-results "$old/eval_fixed" "${fixed[@]}" --batch 20 --cpus 0 2 4 6 8 \
    --save-traces --output "$out/fixed_$tag"
done
checkpoint="$run/bc/student_20.pt"
python -m supermimic.sugarv2.student_train evaluate --checkpoint "$checkpoint" \
  --teacher-results "$old/eval_random" "${random[@]}" --batch 40 --cpus 0 2 4 6 8 \
  --save-traces --output "$out/random"
python -m supermimic.sugarv2.student_train evaluate --checkpoint "$checkpoint" \
  --demo-test "$old/demos" --batch 50 --cpus 0 2 4 6 8 10 12 14 16 18 \
  --save-traces --output "$out/held_out"

pytest -q tests/test_m1_student_bc.py tests/test_m1_dynamics_prior_ppo.py tests/test_m1_dynamic_multiball.py
```

在同一环境中运行以下命令查看已验证的固定一球场景。

```bash
python -m supermimic.sugarv2.student_train play \
  --checkpoint logs/m1_multiball/student_disturbance.10nHtjvN/bc/student_20.pt \
  --bank logs/m1_multiball/eval_1 \
  --reference e7eaee7d9066-31e0539b3332-1-00000000000163e1 \
  --steps 600 --cpus 19 --output "$(mktemp -d)/student_disturbance_play"
```

保留集首次汇总因两个归档索引复用变量而退出。修复后完整重跑并得到 100 场结果。交付代码已通过 Ruff 检查及 10 项单元测试。数据、训练权重和完整轨迹保留在工作站。

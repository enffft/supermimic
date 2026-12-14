# M1 CoMotive 双 Head Student BC 实验报告

## 示教与动作合同

示教使用冻结的 B 表 PPO Teacher `teacher_1300.pt`，从该权重保存的 1000 条活动 Motion Bank 参考启动，每条参考从完整出生状态运行一次。Teacher 在 50 Hz 下输出确定性均值动作。环境沿用真实双指接触及抬升后才允许接合的 CONNECT 持球辅助，并在合法开爪后由 MuJoCo 求解球体运动、篮底支撑和落框稳定。采集时逐条核对前馈缓存身份与 Teacher checkpoint 记录。

每个控制时刻先保存 Student 观测、Teacher 投影后的 `exec41`、完整 `motor23` 和当前目标，再执行物理步，记录真实接触力、状态、抓取和落框事件及终止标记。轨迹以场景为单位分文件，附带 Episode ID、Reference ID、布局哈希和数据集分区。失败轨迹保留到首次终止或 11,100 步预算。拟合时屏蔽跌倒或掉球前最后 10 帧，以减少失败后的控制指令对示教的影响。

`exec41[:23]` 是加入参考动作、几何反馈、夹爪预压和 PPO 修正后，按现有执行约定投影的完整运动目标。12 个腿部及 6 个臂部通道以 rad 表示，4 个轮子通道以 rad/s 表示，夹爪通道以单指开度 m 表示。后 18 维是与该位置投影配套的等效前馈力矩，单位 N·m，含参考速度补偿。该力矩来自控制器的执行分解。Student 通过 `compose_motor23()` 合成总命令，保持相同 Kp、位置及轮速限制。

1000 场采集中，从 `exec41` 重建 `motor23` 的最大归一化误差为 0。另将固定四球场景的已记录 Teacher 电机序列交给 Student 的物理入口，完成 4 次真实抬升、4 次辅助接合、4 次落框和 3 次换球。该场景中读回的 22 路 MuJoCo 腿、轮、臂目标与合成目标最大误差为 0。这次检查覆盖辅助接合、主动释放、落框和换球路径。

## Student 网络与拟合

122D 观测包括机身高度、姿态、机身坐标系速度、关节位置与速度、上一帧归一化的实际执行动作、相对机身的 TCP 位姿和速度、目标球相对位置和速度、篮筐开口相对位置和尺寸、双指接触、持球和释放状态、物理阶段及任务进度。轮子的连续旋转角度按现有状态约定置零，保留轮速。球体与机器人状态使用仿真精确读数。

网络为 `MLP 256 → 128 → GRU 128 → MLP 256 → 128`，最后输出 23D 运动目标及 18D 等效前馈。每帧求三个等权 MSE，分别计算完整运动目标、完整前馈及其合成的归一化 `motor23`。各通道用训练集标准差和单位相关的尺度下限归一化。下限为 0.04 rad、0.20 rad/s、2 mm，前馈下限为每关节 `0.01 × Kp`，motor23 下限为对应物理尺度换算后的归一化值。

按球数分层后用布局哈希分组，比例约 80%/10%/10%，同一布局的全部帧归入同一分区。拟合使用 AdamW、学习率 3e-4、梯度范数裁剪 1.0 和 30 个 epoch。每个梯度窗口 32 帧，每批最多 512 个窗口。非首个窗口使用同一回合的前 32 帧无梯度预热 GRU，回合末尾的填充帧从损失排除。闭环时隐藏态每个 episode 清零，并随整个多球 episode 连续推进。样本中较少见的物理阶段按频率平方根反比加权，上限 4。最优权重按验证集三项归一化 MSE 之和选择，另每 5 个 epoch 保存周期权重。

## Student 闭环协议

闭环启动只从场景资产读取布局、静态目标顺序、篮筐几何和第 0 帧出生状态。后续动作由 Student 的物理观测和 GRU 历史生成。仿真物理入口复用 MuJoCo 执行器、接触传感器和三帧开爪释放规则。真实双指接触持续 12 帧、球心与 TCP 距离小于 45 mm、相对速度低于 0.35 m/s，并且球相对初始高度上升至少 35 mm 后才能获得持球辅助。释放位置与落框稳定条件沿用 Teacher 的几何和物理阈值。Student 的换球和终止取决于球稳定落框、夹爪撤离及任务完成状态。整个回合的兜底预算为 11,100 个控制步。Teacher 的参考时钟仍用于生成对照轨迹，Student 的任务推进则依据实际交互事件。

固定 20 场和随机 40 场按同一布局、出生状态、确定性动作、控制步预算及持球辅助条件配对。独立测试使用示教数据中预先保留的整场布局，Teacher 指标来自该批实采轨迹。关节平滑性统计每场命令变化率和关节加速度 RMS，侧滑只计入传感器确认轮地接触的控制步。抓取精度取真实抬升事件时的 TCP 到球心距离，释放及落框精度取其事件时的球心与篮筐中心 XY 距离。

首个显著偏离定义为配对物理时间中持续五帧满足任一条件的首帧，条件为机身位置差超过 10 cm、TCP 位置差超过 6 cm，或当前任务序号发生分岔。记录该帧双方的物理阶段、位置差、接触状态、腿部和臂部目标差、轮速差、夹爪目标差和前馈差。逐场结果给出偏差的坐标分量，便于定位发生在闭爪前还是运输中。

## 拟合与闭环结果

示教共采集 5,022,440 帧、1000 个互不重复的布局，首球真实抬升 1000/1000，整场完成 945/1000。55 场失败包含 46 场投放阶段超时、5 场后续抬升超时和 4 场最终球未保留。训练、验证和测试分别为 800、100、100 场，帧数为 4,013,470、507,132、501,838，各分区内 1–4 球场景等量。固定及随机外部测试与全部示教布局均无重叠。

采集耗时 848 秒。RTX 4070 SUPER 上拟合 30 个 epoch，累计 7,380 次优化器更新，循环耗时 40.8 秒。第 30 个 epoch 的验证总损失最低，权重保存为 `student_best.pt`。

| 数据 | Action MSE | Torque MSE | Motor23 MSE | 三项之和 |
|---|---:|---:|---:|---:|
| 验证，第 1 个 epoch | 0.071853 | 0.075805 | 0.061034 | 0.208692 |
| 验证，第 30 个 epoch | 0.000533 | 0.003273 | 0.000656 | 0.004462 |
| 保留测试，第 30 个 epoch | 0.000546 | 0.003253 | 0.000660 | 0.004459 |

归一化监督误差下降后，Student 在 160 场独立闭环中仍未触发真实双指接触、抬升或落框。外部 60 场的 Teacher 对照复现了 60 场首球抬升、58 场完整成功及 148 颗球落框。

| 评测 | 策略 | 首球双指接触 | 首球抬升 | 整场完成 | 实际落框 | 换球 | 跌倒 | 掉球 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 固定 20 场 | Teacher | 20 | 20 | 19 | 49 | 30 | 0 | 0 |
| 固定 20 场 | Student | 0 | 0 | 0 | 0 | 0 | 18 | 0 |
| 随机 40 场 | Teacher | 40 | 40 | 39 | 99 | 60 | 0 | 0 |
| 随机 40 场 | Student | 0 | 0 | 0 | 0 | 0 | 34 | 0 |
| 保留 100 场 | Teacher | 100 | 100 | 96 | 246 | 150 | 0 | 0 |
| 保留 100 场 | Student | 0 | 0 | 0 | 0 | 0 | 82 | 0 |

外部 60 场中，Teacher 各球数的整场完成场次依次为 15/15、14/15、14/15、15/15。保留 100 场依次为 25/25、25/25、25/25、21/25。Student 各球数完成场次均为 0，134 场以跌倒结束，其余 26 场耗尽步数预算。Student 没有可用于计算抓取、释放及落框精度的事件。

| 外部 60 场指标 | Teacher | Student |
|---|---:|---:|
| 首球最小 TCP 距离，逐场中位数 | 4.0 mm | 552.9 mm |
| 抬升时 TCP 至球心距离，事件中位数 | 6.4 mm | — |
| 释放时球心至篮筐中心 XY 距离，事件中位数 | 122.7 mm | — |
| 落框时球心至篮筐中心 XY 距离，事件中位数 | 136.6 mm | — |
| 腿臂目标变化率，逐场 RMS 中位数 | 0.526 rad/s | 1.282 rad/s |
| 腿臂实际关节加速度，逐场 RMS 中位数 | 4.840 rad/s² | 21.737 rad/s² |
| 轮速目标变化率，逐场 RMS 中位数 | 2.241 rad/s² | 15.250 rad/s² |
| 轮地侧滑，接触帧逐场 RMS 中位数 | 0.0097 m/s | 0.0682 m/s |

## 首次闭环偏离

160 场均越过偏离阈值，首次偏离的中位时间为出生后 0.54 秒。首次偏离时 157 场 Teacher 仍处在接近阶段，125 场 Student 已出现超过阶段阈值的机身偏航角速度。外部 60 场对应的机身位置差中位数为 1.36 cm，TCP 位置差为 6.31 cm，球心位置差中位数为 0。此时最明显的控制差异集中在腿部目标、轮速和等效前馈。

在外部 60 场的首次偏离帧，用同一权重重读 Teacher 的真实观测序列和上一帧电机历史，再和 Student 自己闭环产生的动作对照。以下为各场通道 RMS 的中位数，两个条件均与对应时刻的实采 Teacher 命令比较。

| 首次偏离帧动作误差 | Student 读取 Teacher 历史 | Student 独立闭环 |
|---|---:|---:|
| 合成腿部电机目标 | 0.0031 rad | 0.1240 rad |
| 合成机械臂电机目标 | 0.0050 rad | 0.0244 rad |
| 轮速目标 | 0.0274 rad/s | 1.3893 rad/s |
| 单指目标开度 | 0 mm | 0 mm |
| 等效前馈力矩 | 0.379 N·m | 12.887 N·m |

该对拍显示策略在示教分布附近可重建目标，但离开专家状态和动作历史后，误差迅速增大。独立闭环同时改变了物理状态与上一帧动作，因此本轮无法量化两者各自的贡献。对后续 DAgger，诊断证据指向出生后首秒的接近控制和偏航恢复，早于闭爪、辅助持球和换球。逐场偏差与两种输入条件的汇总均已存档。

## 复现命令与本地文件

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
teacher=logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt
run=$(mktemp -d logs/m1_multiball/student_bc.XXXXXXXX)

python -m supermimic.sugarv2.student_train collect --teacher "$teacher" \
  --device cpu --batch 125 --cpus 0 2 4 6 8 10 12 14 16 18 --output "$run/demos"
python -m supermimic.sugarv2.student_train fit --data "$run/demos" --output "$run/bc" \
  --device cuda:0 --epochs 30 --sequence 32 --batch 512 --learning-rate 3e-4
```

```bash
run=logs/m1_multiball/student_bc.VE5O70DU
teacher=logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt
weights="$run/bc/student_best.pt"
random_root=logs/m1_multiball/teacher_full_residual_dynamic_bank_240min/eval_final.4Mudn8Jl
out=$(mktemp -d)
fixed=()
random=()
for n in 1 2 3 4; do
  fixed+=(--bank "logs/m1_multiball/eval_$n")
  random+=(--bank "$random_root/random_$n")
done

python -m supermimic.sugarv2.student_train evaluate --checkpoint "$weights" --teacher "$teacher" \
  "${fixed[@]}" --batch 20 --cpus 0 2 4 6 --save-traces --output "$out/fixed"
python -m supermimic.sugarv2.student_train evaluate --checkpoint "$weights" --teacher "$teacher" \
  "${random[@]}" --batch 40 --cpus 8 10 12 14 16 --save-traces --output "$out/random"
python -m supermimic.sugarv2.student_train evaluate --checkpoint "$weights" --demo-test "$run/demos" \
  --batch 50 --cpus 1 3 5 7 9 11 13 15 17 19 --save-traces --output "$out/held_out"

pytest -q tests/test_m1_student_bc.py tests/test_m1_dynamics_prior_ppo.py tests/test_m1_dynamic_multiball.py
```

本轮示教、权重和回放文件位于 `logs/m1_multiball/student_bc.VE5O70DU/`，可从 `bc/student_best.pt` 加载最优权重，`bc/student_{5,10,15,20,25,30}.pt` 保存训练过程。逐场摘要、验证结果和 checkpoint 校验值位于仓库的 [结果目录](results/m1_dual_head_student_bc/)。

下列命令打开已核实的四球失败案例。单场查看与批量运行都在接近阶段跌倒，单场和批量的终止帧有所差异。使用滚轮缩放，按 Esc 关闭。

```bash
python -m supermimic.sugarv2.student_train play \
  --checkpoint logs/m1_multiball/student_bc.VE5O70DU/bc/student_best.pt \
  --bank logs/m1_multiball/eval_4 \
  --reference e7eaee7d9066-6e7213b7f572-4-000000000001650a \
  --steps 500 --cpus 18 --output "$(mktemp -d)/student_play"
```

定向测试 8 项通过。可视化实测用最终权重正常打开并退出。训练数据、完整物理轨迹和权重留在本机，逐场摘要和校验值随代码提交。

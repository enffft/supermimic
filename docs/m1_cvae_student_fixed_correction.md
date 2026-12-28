# M1 CVAE Student 固定纠偏训练与运动表征审计

以 CVAE Final Teacher 和 Best8467 为基线，沿用 rolled Motion Bank、原控制合同及固定 20 场验证。前一轮已验证在八个失败快照中换用 Teacher 运动 latent 可恢复七条完整任务，本轮测试 Conditional Prior 能否从固定偏离状态学到这部分控制。[Teacher 训练](m1_cvae_teacher_training.md) · [专家混采前序实验](m1_cvae_student_expert_replay.md) · [原同状态接管实验](m1_cvae_student_latent_audit.md)

## 参考衔接的结构和实际时钟

以下以首球撤离结束、第二球成为活动目标的时刻为零点。定义明显转向为命令 `|wz| ≥ 0.20 rad/s`，定义明显平移为 `norm(vx, vy) ≥ 0.10 m/s`。原始命令由运动学参考的 `base_command_body` 及相对参考机身的 TCP 构造，实际命令来自原 Teacher 与 Best8467 出生回放中经过 Gate 的输入。

| 布局 | 明显转向开始–结束 | 明显平移开始 | 转向和平移重叠 | 机械臂开始展开 | 第二球参考抓取 |
|---|---:|---:|---:|---:|---:|
| 352 | 1.08–8.68 s | 10.02 s | 0 s | 9.30 s | 14.10 s |
| 588 | 1.92–8.22 s | 3.08 s | 5.06 s | 9.60 s | 14.48 s |
| 77 | 1.08–8.72 s | 10.06 s | 0 s | 9.30 s | 14.14 s |

352 和 77 在明显转向结束后才进入明显平移。588 有主动转弯与平移耦合，其中 `vx ≥ 0.10 m/s` 与明显转向重叠 3.54 s，首次明显移动时机身方向距目标方位约 73°。三场的机械臂展开和抓取准备均晚于明显转向段。首球到第二球的开关处，三个布局的原参考均保持四轮接触，开关前后各 0.5 秒内无计划接触模式切换。实际控制命令在该开关处的单步变化最大约 0.000118 m/s、0.0000069 rad/s，TCP 命令变化小于 0.005 mm。Task 的模式从放置切换到接近，目标相对位置变化 2.77–3.03 m，符合目标由篮筐切到另一颗球的语义。

Best8467 在 352 和 588 接管点后 4 秒的 TCP 跟踪误差分别为 125 和 84 mm，对应 Teacher 为 13 和 9 mm。两场 Student 参考帧一直推进，在第二球抓取前就因严重偏差终止。77 顺利进入接近段，随后在第二球抓取末帧冻结 180 个控制步，约 3.60 秒，Teacher 同场捕获且无该冻结。三个布局支持区分两种现象：旋转中偏差随正常参考时钟推进而累计，以及进度已经错位后原抓取 Gate 等待。588 的转走耦合增加了动作组合复杂度，352 和 77 的失败表明分段明确的参考同样可能超出当前 Student 的闭环能力。

[352 衔接曲线](results/m1_cvae_student_fixed_correction/handoff_352.png) · [588 衔接曲线](results/m1_cvae_student_fixed_correction/handoff_588.png) · [77 衔接曲线](results/m1_cvae_student_fixed_correction/handoff_77.png) · [参考事件、Task 跳变和时钟统计](results/m1_cvae_student_fixed_correction/handoff.json)

## 固定纠偏数据

所有动作均由冻结的 Best8467 在 MuJoCo 中执行。每隔两个控制步记录一次实际 History、Task、Command、Teacher 使用的 Future Reference、两套确定性 latent 和动作、所执行的 Motor23，以及球序、阶段、参考帧、跟踪误差和事件偏移。Teacher 标签按该步的实际状态与原参考时钟重算。源 RSI 池的 Teacher、Controller、载入顺序和分片合同经过校验。每个有数据的布局、目标和阶段抽取一个真实 RSI 起点，每个起点最多续跑 128 个控制步。训练筛除了持续严重偏差及明显越界的候选步，终止规则仍由原控制链执行。

| 训练来源 | 轨迹／起点 | 有效监督行 | 第一球 | 第二球 | 第三球 | 第四球 |
|---|---:|---:|---:|---:|---:|---:|
| 出生 | 800 | 715,856 | 650,494 | 62,941 | 2,349 | 72 |
| Physical RSI | 15,780 | 980,751 | 364,824 | 306,599 | 207,429 | 101,899 |
| 合计 |  | **1,696,607** | 1,015,318 | 369,540 | 209,778 | 101,971 |

出生和 RSI 分别执行 1,458,150 和 1,961,494 个活跃物理步，均无非法物理转移。出生候选中剔除 13,215 条接近终止或超过误差筛选阈值的样本。第四球 RSI 含 16,708 条转向、2,290 条抓取、2,320 条抬升和 498 条投放阶段样本。训练布局与固定 20 场严格不相交。独立验证保留了 12,601 条正常 Teacher 状态和 18,564 条 Student 出生状态，其中 Student 第二球状态 2,240 条。衔接子集使用实际首次到达第二球后五秒内的接近及转向状态。Student 出生验证未到达第三、第四球，这两球的纠偏泛化需结合完整物理接管结果。

[数据合同、分片哈希和完整球序／阶段覆盖](results/m1_cvae_student_fixed_correction/data_manifest.json) · [采集日志](results/m1_cvae_student_fixed_correction/collect.log)

按 `max(XY, TCP)` 衡量偏离，训练集中约 9.66 万条超过 60 mm。其中出生回放约 9.58 万条，RSI 只有 741 条；98.3% 的 RSI 样本低于 30 mm。128 步 RSI 续跑有效补足后续球和阶段，但主要补到轻偏附近。这次混合训练在纠偏半批内按行均匀抽样，各偏离程度采用数据的自然比例。

新采集的三个接管快照属于 26–30 mm 的轻偏。完整 Teacher 在三个起点都完成剩余任务，原 Student 完成一个；另两个分别在更后续操作中掉球和抓取超时。较大偏离的证据来自上一轮相同模型的八个快照，其中 588 的旋转偏离可恢复，77 晚介入时完整 Teacher 同样抓取超时。这些接管验证了部分标签的闭环效用，高偏离训练分片的整体可恢复比例仍未测量。

[偏离量分箱统计](results/m1_cvae_student_fixed_correction/coverage_by_deviation.json) · [新 RSI 快照及 Teacher 接管](results/m1_cvae_student_fixed_correction/recovery_coverage.json)

## Prior 可拟合性与验证误差

冻结 Teacher、Student Decoder 和 Jaw Head，仅更新 Conditional Prior。优化目标为腿、轮、臂分组动作误差的均值加 0.1 倍确定性 latent MSE。AdamW 学习率 1e-4、batch 2048，每 200 步复核固定输入。Jaw 误差照常记录；Prior 改动仍会改变 Jaw 的输入。

小实验从纠偏训练集按来源、球序、阶段和偏离量分层抽取 6,144 条，更新 800 步。该训练子集 latent MSE 从 0.07870 降到 0.02884，动作归一化损失从 0.001666 降到 0.000551，分别下降约 63% 和 67%。独立偏离验证动作损失在第 200 步最低，800 步时回升至 0.001661，正常动作损失升到 0.000349。当前优化可以明显拟合固定样本，单独使用小纠偏子集的泛化不足。

完整混合从原始 Best8467 重新初始化，执行 3,000 步，每批固定 1,024 条纠偏和 1,024 条正常专家样本。按独立纠偏验证动作损失选出第 2,400 步。正常域同时纳入验收。

| 固定验证指标 | Best8467 | 混合 Best2400 | 混合 Final3000 |
|---|---:|---:|---:|
| 正常 latent MSE | 0.000914 | 0.001632 | 0.001563 |
| 正常动作损失 | 0.00001762 | 0.00003509 | 0.00003146 |
| 纠偏 latent MSE | 0.09599 | 0.06870 | 0.06864 |
| 纠偏动作损失 | 0.001912 | 0.001288 | 0.001294 |
| 纠偏腿 RMSE（rad） | 0.07138 | 0.06115 | 0.06111 |
| 纠偏轮速 RMSE（rad/s） | 0.75668 | 0.56267 | 0.56687 |
| 纠偏臂 RMSE（rad） | 0.02362 | 0.01603 | 0.01600 |
| 纠偏 Jaw RMSE（mm） | 0.623 | 0.613 | 0.606 |
| 第二球接近 latent MSE | 0.16567 | 0.14348 | 0.14192 |
| 切换后前五秒 latent MSE | 0.20556 | 0.18978 | 0.18748 |
| 切换后前五秒动作损失 | 0.003423 | 0.003161 | 0.003121 |

混合 Best 的纠偏动作损失降低 32.6%，纠偏 latent MSE 降低 28.4%。正常动作损失约翻倍。前五秒衔接子集的收益只有约 7.7%，小于整体纠偏集。

![固定数据训练曲线](results/m1_cvae_student_fixed_correction/prior_training.png)

[每 200 步验证数据](results/m1_cvae_student_fixed_correction/validation_curve.json) · [实际拟合合同](results/m1_cvae_student_fixed_correction/fit_contract.json)

## 闭环与原八个接管快照

| 真实物理验收 | Best8467 | 混合 Best2400 | 混合 Final3000 |
|---|---:|---:|---:|
| 固定 20 场完整任务 | 4/20 | 0/20 | 0/20 |
| 首球捕获／抬升 | 18／18 | 0／0 | 0／0 |
| 总投放 | 13/50 | 0/50 | 0/50 |
| 到达第二球 | 9/15 | 0/15 | 0/15 |
| 严重跟踪终止／抓取超时 | 8／3 | 12／8 | 15／5 |
| 原八个快照完成第二球 | 0/8 | 0/8 | — |

正常评估入口独立复现了混合 Best 的 0 次捕获、0 次投放和 12 场严重偏离。新 Best 的完整出生回放仅布局 11 曾进入 45 mm，持续 25 帧，最近 32.8 mm，但没有一帧同时满足合法辅助捕获条件。其余 19 场未进入半径。固定纠偏集的 Jaw 误差略降，新 Best 实际访问状态上的 Jaw 目标误差从 0.622 mm 升至 2.713 mm；冻结 Jaw 参数仍允许 latent 改变实际输出。

对齐相同物理时间后，出生首步的 latent MSE 可从 0.00169 降到 0.00134，1–3 秒区间却从 0.0695 升到 0.2382，TCP 跟踪 RMSE 从 15.6 mm 升到 39.7 mm。新 Best 自身实际访问状态的全程 latent MSE 达 0.3129。原八个快照的 A 分支与拟合 Prior 均为 6 场严重偏离、2 场掉球；拟合 Prior 在首秒减少了平均 TCP 跟踪误差（92.8 → 71.7 mm），但起点的同状态 latent MSE 从 0.1521 升到 0.1867，随后没有恢复第二球。原 Oracle Motion 在完全相同的八个起点完成 7 次第二球投放。快照关键张量恢复一致；沿用原生时钟和求解器 warmstart 无法恢复的限制。

[20 场及接管汇总](results/m1_cvae_student_fixed_correction/closed_loop.json) · [同一物理时间前缀](results/m1_cvae_student_fixed_correction/paired_prefix.json) · [Best 正式验证](results/m1_cvae_student_fixed_correction/standard_best.json) · [Final 正式验证](results/m1_cvae_student_fixed_correction/standard_final.json) · [352 旋转接管视频](results/m1_cvae_student_fixed_correction/episode_352_second_yaw_drift_snapshot_4.mp4) · [741 持球接管视频](results/m1_cvae_student_fixed_correction/episode_741_first_carry_drift_snapshot_1.mp4)

## 强化学习后的运动表征

联合预训练 Best 与 RL Final 的正式 Motion Decoder 逐张量一致。用相同的 History、Task、Command、Future Reference 查询两套 Posterior。正常样本由已经核验的 Teacher 物理回放重建 History 与未来参考，复算 latent 与归档值最大绝对差 9.66e-6。偏离子集取 Student 状态中 `max(XY, TCP) > 60 mm` 的记录。衔接窗口为参考切换前 1 秒至后 5 秒。

独立诊断 Decoder 使用正式 Motion Decoder 的同一结构和随机初始化。冻结 RL Posterior，从训练布局的固定 Student 纠偏池抽取 179,996 条真实样本，按照布局划分探针训练和选模，再在原固定 20 个布局上测试。探针更新 1,500 步，其权重只用于重建诊断。

| 同一输入组 | 条数 | 联合预训练 Posterior + 原 Decoder | RL Posterior + 原 Decoder | RL Posterior + 重新拟合探针 |
|---|---:|---:|---:|---:|
| Teacher 正常 | 25,213 | 0.001060 | 0.044292 | **0.001152** |
| Student 全程 | 18,564 | 0.002481 | 0.046266 | **0.001785** |
| Student 偏离超过 60 mm | 2,775 | 0.007446 | 0.056816 | **0.005305** |
| Teacher 首球至第二球衔接 | 1,190 | 0.000676 | 0.039821 | **0.001459** |
| Student 首球至第二球衔接 | 1,452 | 0.002524 | 0.037042 | **0.001909** |

上表为 12 组等权归一化 MSE。以下是 Student 大于 60 mm 偏离子集的原物理单位 RMSE。

| 物理组 | 联合预训练 | RL 原 Decoder | RL 独立探针 |
|---|---:|---:|---:|
| 腿位置／速度（rad／rad/s） | 0.100／0.284 | 0.210／0.937 | 0.056／0.332 |
| 轮速（rad/s） | 0.960 | 2.020 | 0.565 |
| 臂位置／速度（rad／rad/s） | 0.051／0.127 | 0.480／0.480 | 0.055／0.127 |
| 机身线速度／角速度（m/s／rad/s） | 0.058／0.039 | 0.120／0.092 | 0.031／0.072 |
| 相对 XY／航向（m／°） | 0.079／11.27 | 0.099／10.20 | 0.059／7.31 |
| Jaw 滑移位置／速度（mm／mm/s） | 2.14／13.95 | 11.33／30.82 | 4.46／12.58 |

正常状态重新解码后与预训练重建水平接近，也保留了偏离状态和衔接段的大量参考信息。原 Decoder 的高残差主要支持 **RL 后的 latent 与旧 readout 不再匹配**。部分通道及正常衔接段仍比联合预训练误差大，现有诊断未证明所有参考信息都保持同等可解码性。

[所有物理分组重建结果](results/m1_cvae_student_fixed_correction/reconstruction.json) · [探针合同](results/m1_cvae_student_fixed_correction/probe_contract.json) · [探针曲线数据](results/m1_cvae_student_fixed_correction/probe.jsonl)

## 相似部署输入与 Teacher 标签

在固定物理验证状态上用 Decoder 原归一化构造 790D 输入，以逐维 RMS 距离找近邻。排除同布局配对，并将每个布局的重复参考帧去重。

| 配对方式 | 配对数 | 输入 RMS 距离中位数 | Teacher latent RMS 差中位数 | 腿／轮／臂标签 RMS 差中位数（SI） |
|---|---:|---:|---:|---:|
| 第二球与第一球同阶段 | 1,200 | 0.381 | 0.625 | 0.141／1.533／0.026 |
| 切换后同阶段 | 675 | 0.059 | 0.336 | 0.075／0.562／0.009 |
| 切换后与切换前 | 675 | 0.378 | 0.421 | 0.115／1.582／0.012 |
| 同阶段偏离与正常 | 1,200 | 0.348 | 0.492 | 0.126／1.629／0.039 |
| 旋转时相反计划对角相位 | 1,200 | 0.193 | 0.670 | 0.145／1.225／0.018 |
| 旋转时相同计划对角相位 | 1,200 | 0.119 | 0.287 | 0.049／0.607／0.011 |

一个接近的配对发生在 588 第 1965 帧与 387 第 1958 帧，均在切换后约 1.4 秒。两条物理回放最近十步都四轮接地，命令 yaw 速度分别为 −0.120 与 −0.121 rad/s。实际相对参考 XY 约 13.7 与 12.0 mm，yaw 误差均小于 0.03°。归一化输入 RMS 距离只有 **0.00875**，Teacher latent RMS 差为 **0.696**，腿位置目标差为 **0.132 rad**，轮速目标差为 **0.413 rad/s**。参考在当前步分别要求四轮接地与对角支撑，随后 0.7 秒的支撑交换也错开。实际过去接触近似相同，私有未来参考中已有不同的步态时序。

切换时的 Task 跳变可被输入观察到。切换后即使 Task、Command 和运动历史接近，未来参考相位仍可能不同。这支持部分可观测性是候选因素；配对不是相同输入，且相反相位组的输入距离也更大，数据不足以证明标签不可辨识或量化其对全部闭环回退的贡献。

[近邻分布及代表样本](results/m1_cvae_student_fixed_correction/neighbors.json) · [物理接触历史与参考未来支撑](results/m1_cvae_student_fixed_correction/neighbor_support.png)

## 结论与产物

**已验证。** 现有 Prior 可以降低固定真实纠偏样本的误差；本次均匀 50/50 混合提高了固定纠偏验证表现，却损害正常拟合并在闭环中丢失首球捕获。结果符合“固定数据拟合改善，实际闭环仍差”。RL latent 的独立重建恢复到接近联合预训练水平，原来的重建损失不能直接视为运动信息丢失。

**有数据支持的解释。** 短 RSI 段补足球序覆盖，但偏离强度较小。新 Prior 在执行后很快偏离固定数据所代表的轨迹，结合近邻中的参考相位差，数据覆盖与部署输入可观测性都值得进一步区分。首球到第二球存在不同的参考运动组合和可观察的任务切换，未发现这三个布局在切换瞬间发生速度或 TCP 指令突变。依据本轮数据无法确认单一结构缺陷导致全局失败。

本地运行目录是 `logs/m1_multiball/cvae_student_fixed_correction_20261228_090635`。混合训练 Best 为 `fit/mixed/best.pt`（2,400 步），Final 为 `fit/mixed/final.pt`，隔离的诊断 Motion Decoder 为 `representation/probe_best.pt`。35 项定向回归通过。完成固定数据与闭环审计后暂停。

[完整运行和复跑命令](results/m1_cvae_student_fixed_correction/commands.md) · [权重 SHA-256](results/m1_cvae_student_fixed_correction/checkpoints.sha256) · [测试日志](results/m1_cvae_student_fixed_correction/pytest.log)

# CoMotive M1 Teacher–Student 蒸馏机制专项审计

实验目录为 `logs/m1_multiball/student_distillation_audit_20261222_134705/`，基线 Git HEAD `13b5b1e`。读取旧实验 `student_dagger_formal_20261221_144416` 的完整历史及最新实验 `student_latest_teacher_20261222_103611`。物理对照使用固定 validation 和新旧共有的训练布局。新增训练仅为两组 131 Block 的 latent 权重消融。

## 1. 旧 Best 的成功机制

### 核心发现一

**旧 Student 的首球运输和投放能力建立较早，完整多球任务能力在后期明显提升，但学习过程波动。新版 Teacher 的迁移使初始策略能力下降，后续训练没有恢复旧 Best 的完整任务成功率。**

| 实际合同 | 旧实验（761bea7） | 新实验（f0f0e13） |
|---|---|---|
| Teacher | C Final，原始 latent | 阶段 2 Best33373 |
| Decoder | 原 C 冻结 | 最新 Teacher 冻结 |
| Encoder/Jaw | 随机初始化 | 继承 Best5220 |
| Optimizer | 新 AdamW，3e-4 | 新 AdamW，3e-4 |
| 输入 | 10×78 History、4D Task、6D Command | 相同 |
| 输出 | 64D latent、22D 运动目标、自主 jaw | 相同 |
| Loss | Action + .1 Latent + Jaw | 相同 |
| Replay | 131072，普通 50/50 近期及全池 | 131072，85/10/5 普通及两个专项窗口 |
| RSI | 原 C 真实物理池 | 最新 Teacher 新物理池 |
| 采集 | 1024 lane、8 步、4×2048 更新，Teacher=0 | 相同 |
| 初始化配比与困难衰减 | 30/30/40，.995 | 相同 |
| 终止 | sustained XY .35、SO(3) .75、TCP .30，20 步 | 相同 |
| Motion Bank | 原 800 | 600 旧＋200 新 |
| 参考时钟及 PD/辅助合同 | C 协议 | 相同 |
| 评估 | 4 场开发集，约 5 min | 16 场开发集，初始及迁移检查后约 15 min |

已核对两版 Git 源码，`command_latent.py`、`tracking_rsi.py`、`dynamic_reference.py`、`dynamic_unilab.py` 和 `ball_teacher.py` 在这两个训练版本之间无差异。Student 代码差异集中在 Replay 元数据与专项采样、初始化、保存/评估和统计。初始迁移实测固定输入 latent 差异 .2244，原 Best 换 Decoder 后四场从 2/4 降为 0/4。当前两轮对比含多个变量，无法独立确定 warm start、Teacher 改变、bank 更新或阶段采样的贡献。新旧训练的完整恢复合同、各阶段参数漂移和 Adam 步数已从实际 state.pt 提取。[Checkpoint 合同](results/m1_student_distillation_mechanism_audit/checkpoint_contracts.json) · [原迁移报告](m1_student_latest_teacher.md)

### 固定 16 场历史复测

使用实际存在的原始权重，不同训练时期重新运行完全相同的 16 场 validation。旧 25/40 分钟对应最接近且已保存的 26.35/43.38 分钟。新实验直接使用归档的同一 16 场评估。

| 旧 Student 时间 min | 首球捕获 | 首球抬升 | 首球投放 | 多球完成 | 总成功/16 | 投放 | 覆盖 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| .05 | 0 | 0 | 0 | 0 | 0 | 0 | 5.46% |
| 10.42 | 3 | 3 | 3 | 0 | 2 | 3 | 24.18% |
| 26.35 | 11 | 11 | 10 | 1 | 4 | 18 | 57.34% |
| 43.38 | 14 | 14 | 14 | 1 | 4 | 25 | 72.09% |
| 48.84 | 14 | 14 | 14 | 8 | 12 | 26 | 79.60% |
| 50.29 | 9 | 9 | 9 | 2 | 4 | 13 | 46.55% |

| 新 Student 时间 min | 首球捕获 | 首球抬升 | 首球投放 | 多球完成 | 总成功/16 | 投放 | 掉球 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| .09 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 6.30 | 12 | 12 | 11 | 0 | 1 | 11 | 0 |
| 15.28 | 9 | 9 | 6 | 0 | 2 | 6 | 0 |
| 30.20 | 15 | 15 | 2 | 0 | 2 | 2 | 10 |
| 45.29 | 13 | 13 | 4 | 0 | 1 | 4 | 6 |
| 60.29 | 8 | 8 | 5 | 0 | 2 | 5 | 0 |
| 75.29 | 7 | 7 | 4 | 0 | 2 | 4 | 1 |
| 90.29 | 16 | 16 | 15 | 0 | 3 | 15 | 0 |
| 105.29 | 15 | 15 | 15 | 0 | 3 | 15 | 0 |
| 120.58 | 15 | 15 | 12 | 2 | 5 | 19 | 2 |

首球捕获/抬升数据按完整出生场数计。多球完成只计两个及以上球的完整任务。旧 Student 约 10 分钟时少数成功操作已经能完成运输和投放，26 分钟首球抬升后投放率达到 10/11，43 分钟为 14/14。约 43 分钟时整体覆盖已经较好，Best 的主要改善来自连续多球完成率。新 Student 约 30 分钟出现显著的抬升后运输/释放失败，90–105 分钟恢复首球成功投放，但后续球串联较弱。旧 Best 在固定 16 场重新达到 12/16，支持该保存点学到真实闭环能力。Final 的波动及 69% 独立测试也支持对最优保存点谨慎解读。没有多随机种子证据证明这一训练能稳定重现 69%。新实验测试点间隔更宽，未保存间隔中权重，无法判断是否错过最佳策略。[逐阶段汇总](results/m1_student_distillation_mechanism_audit/summary.json)

![新旧 Student 学习过程](results/m1_student_distillation_mechanism_audit/learning_comparison.png)

### 真实采样和优化过程

| Phase | 旧全部采集 % | 新全部采集 % | 新实际 SGD % |
|---|---:|---:|---:|
| 接近 | 18.79 | 19.56 | 23.80 |
| 转向 | 13.09 | 13.08 | 11.11 |
| 抓取 | 4.15 | 5.77 | 8.62 |
| 抬升 | .63 | .46 | .88 |
| 运输 | 17.42 | 16.59 | 15.40 |
| 对准 | 36.27 | 35.33 | 31.08 |
| 投放 | .26 | .32 | .61 |
| 撤离 | 9.39 | 8.87 | 8.50 |

旧实验实际 SGD 索引缺失。此前保存点 ring 重构的 Best 采样期望抓取/抬升为 1.51%/.25%，不能与新全程实际 SGD 直接等同。新实验阶段统计真实记录，专项提升抓取/抬升/投放附近覆盖。旧 Best 掉球少、新策略掉球多的现象仍然存在。旧完整出生回合结束时长在 0–10 分钟平均 15.58s、30–40 分钟 87.23s，新实验相应为 23.70s、32.99s，90–100 分钟为 40.60s。统计只含该窗口结束的回合，存在长度截尾选择效应。初始采样配比的实际累计次数旧 Best 为 8397/8194/11335，新 Best 为 22723/23010/30142；各类启动比例接近目标配比。RSI 分阶段初始化原始计数保留在 checkpoint 合同审计文件。无法从历史 Replay 完整恢复每条样本的纠偏有效性或 CONNECT 前后关系。

旧、新全程梯度裁剪均为 0 次，最大记录梯度范数 .7716/.0543，未产生非有限梯度。旧 Best→Final 的 Encoder/Jaw 相对 L2 改变 7.46%/5.80%。新版从迁移起点至 6 分钟为 25.97%/31.61%，6→30 分钟为 41.23%/41.62%，90→120 分钟仍为 23.81%/22.09%。旧训练首个 10 分钟与新版对应窗口的 Action MSE 分别 .00345/.00112，末期监督 loss 较低的现象与完整任务失败并存。具体每 10 分钟的采集失败率、终止来源、loss 和梯度数据留在汇总 JSON。现有数据支持持球完整回合能力的学习差异，不能单独归因于采样或参数幅度。[训练统计](results/m1_student_distillation_mechanism_audit/summary.json)

## 2. 新 Student 的物理失败根因

### 核心发现二

**首球抬升之后、投放之前的失败是新旧成功率差异的主要来源。在两例真实掉球中，机器人在参考释放时刻已经产生较大的底盘与 TCP 位置偏差，命令打开触发了合法区域外的 CONNECT 解约束。**

100 场独立测试使用原归档，未修改任何测试场景。每个任务节点使用 per_target 真实事件字段计算，首球条件率如下。

| 节点 | 旧 | 新 |
|---|---:|---:|
| 成功捕获 / 出生 | 79/100 | 93/100 |
| 抬升 / 捕获 | 78/79 | 93/93 |
| 稳定 held / 抬升 | 78/78 | 93/93 |
| 合法辅助释放 / 抬升 | 78/78 | 58/93 |
| 投放 / 合法辅助释放 | 78/78 | 58/58 |
| 开始后续任务 / 多球首球投放 | 53/53 | 39/39 |
| 全部完成 / 多球首球投放 | 44/53 | 10/39 |

旧 Student 78 场首球抬升全部投放，新 Student 93 场仅 58 场投放，其中 35 场抬升后失败。33 场掉球中 31 场发生在首次投放前，旧为 1/4。历史汇总中未保存每场完整的合法释放区域进入与持续时刻，运输到篮筐节点单独的条件率不可由 per_target 推导。稳定 held 是至少一次原协议稳定持球事件，不能视为持续持球整个运输阶段。

| 球序 | 旧到达/捕获/抬升/投放 | 新到达/捕获/抬升/投放 |
|---:|---|---|
| 1 | 100/79/78/78 | 100/93/93/58 |
| 2 | 53/49/49/49 | 39/25/25/25 |
| 3 | 31/31/31/30 | 20/8/8/8 |
| 4 | 14/14/14/10 | 4/3/3/1 |

### 辅助释放合同

`assist_control` 根据当前球中心与篮筐 XY 半宽判断完整球体是否位于开口内，同时要求球底高于篮筐 rim 和 PLACE mode。被 CONNECT 约束的球在目标 jaw slide ≥30 mm 连续三控制步时，根据以上区域谓词判定合法释放或 assist_drop。命令而非实测 jaw 决定计数。物理实测开度仍影响捕获夹缝条件。CONNECT 锚定实际捕获时的球在工具坐标内的位置。上述协议在新旧训练间完全相同。[释放实现](../src/supermimic/sugarv2/dynamic_reference.py#L775) · [计数器](../src/supermimic/sugarv2/ball_teacher.py#L447) · [CONNECT 锚点](../src/supermimic/sugarv2/dynamic_unilab.py#L239)

### 代表验证布局的闭环实验

选择 541、11、741、82、588、789、352、514，五组均从同样出生状态开始各自闭环。新 Teacher 8/8、旧 Teacher 7/8、旧 Student 6/8、新 Student 2/8。新 Student 的 Oracle Jaw 路径在这 8 场结果与自主控制一致。这里特意包含失败病例，不用于估计总体成功率。

两例第一球掉球详细时间及几何数据如下，显著偏离的诊断阈值取持球中 XY 或 TCP 参考误差 >100 mm。

| 数据 | 741 | 82 |
|---|---:|---:|
| 首次显著偏离 s | 30.86 | 32.28 |
| 第一次 held-ball 开启 s | 34.28 | 35.54 |
| 开启 frame | 1714 | 1777 |
| 参考 release frame | 1709 | 1772 |
| 掉球 frame | 1716 | 1779 |
| 掉球时 XY 误差 mm | 123.66 | 118.51 |
| TCP 误差 mm | 135.98 | 121.09 |
| 球与篮筐 X 安全边界余量 mm | -45.34 | -42.79 |
| 球底高于 rim mm | 130.99 | 130.58 |
| Student/Teacher jaw 命令 mm | 33.19/35.67 | 32.01/35.67 |
| 真实 jaw mm | 31.68 | 31.15 |

两场均在参考 release frame 之后开启，连续三步触发掉球时开口 XY 谓词为 false，球底高度合格。新 Teacher 完整回放同场景释放前的 TCP 误差约 3.8/1.8mm，篮筐边界余量为正。新 Student 捕获锚点的工具坐标分别为 (-1.87,8.59,132.50) 和 (4.55,-4.50,133.78) mm，捕获时球相对 TCP 的距离约 9/6mm。未见这两场由于夹爪过早打开或捕获锚点异常而直接失败的证据。实际运动偏差发生于夹爪命令打开之前。其他严重偏离病例 541 于 25.44s，TCP 达 .350m，588 于 44.22s，TCP 达 .517m。后续抓取失败 789、514 均已经投放两个球，最终 TCP 参考误差约 .212/.227m。不同失败仍可能对应不同上游因素。[释放原始数据](results/m1_student_distillation_mechanism_audit/release_evidence.json) · [全部配对回放](results/m1_student_distillation_mechanism_audit/physical.json)

![场景 741 释放窗口](results/m1_student_distillation_mechanism_audit/release_741.png)

[场景 82 释放曲线](results/m1_student_distillation_mechanism_audit/release_82.png) · [场景 741 Teacher/Student 同阶段并排物理回放视频](results/m1_student_distillation_mechanism_audit/741_release.mp4)

同状态分支在上述六个失败病例中取终止前约 20–30 步的物理快照。现有 snapshot 协议恢复 qpos、qvel、实际控制与动作历史、参考时钟、Gate、CONNECT active 和 anchor。MuJoCo 原生积分时钟及求解器 warmstart 未单独归档，因此分支初始状态的比较精度受此限制。四种分支均重新计算实际历史与 Teacher/Student 输出，Teacher motion + Student jaw 保留完整 Student forward 的 jaw。所有分支在 22–30 步左右重现原失败类型。另对 741 与 82 在持球后 TCP 偏差首次超过 75mm 时截取物理状态（29.70s、30.50s），执行最长 400 步。两场的自主、Oracle Jaw、Teacher motion + Student jaw、完整 Teacher 分支全部出现区域外释放，完整 Teacher 接管持续约 4.62/5.08s 后仍掉球。Teacher 在正常出生轨迹上成功执行同场景，而对这些已偏离状态的逐步标签和接管不足以立即恢复全局任务。结论限于上述两例早期偏差与六例临近失败状态，尚无总体恢复概率。[近终止分支](results/m1_student_distillation_mechanism_audit/branches.json) · [早期恢复分支](results/m1_student_distillation_mechanism_audit/early_recovery.json)

## 3. Latent 蒸馏机制

### 核心发现三

**Teacher latent 的改变显著影响迁移起点。当前固定输入梯度和单变量消融没有确认 latent Loss 是长期性能退化的主要原因。**

固定输入来自上述五类真实物理回放及共有训练布局上的最新 Teacher RSI 快照。按来源和阶段最多抽取 512 条，保存历史、Task、Command、future 与两组 Teacher 标签。比较双方均使用同一真实 state 和同一未来参考帧。表中动作 RMSE 均相对最新 Teacher 真实 SI 目标。

| Phase | 样本 | Teacher latent RMSE | 旧 Student＋新 Decoder 轮速 RMSE | 新 Student 轮速 RMSE | 新 Student 腿/臂目标 RMSE rad |
|---|---:|---:|---:|---:|---:|
| 接近 | 2523 | .215 | 1.324 | .676 | .0349/.0341 |
| 转向 | 1910 | .279 | 1.309 | .955 | .0689/.0334 |
| 抓取 | 331 | .203 | 1.403 | .780 | .0397/.0452 |
| 抬升 | 81 | .179 | 1.299 | .729 | .0318/.0397 |
| 运输 | 2262 | .209 | 1.281 | .523 | .0326/.0228 |
| 对准 | 2561 | .236 | 1.040 | .760 | .0615/.0468 |
| 投放 | 35 | .240 | 1.052 | .519 | .0274/.0219 |
| 撤离 | 1176 | .263 | 1.713 | .501 | .0255/.0273 |

轮速单位 rad/s。实际保存 10,879 条固定输入（各阶段计数见原始数据）。Teacher latent 维度相关系数、均值、标准差及范围，两个 Teacher latent 与两个 Decoder 的交叉结果、旧 Student 原 Decoder、新 Student 输出全部保留于 JSON。旧 Teacher 目标与新 Teacher 目标本身亦不同。新 Student 在这些固定状态上平均更接近新 Teacher，物理任务成功却更低，说明小的一步模仿误差不保证全回合控制质量。投放阶段样本少，解释需谨慎。[固定输入及梯度](results/m1_student_distillation_mechanism_audit/fixed_audit.json)

### Command 与可观测信息

`conditions` 在采集一步之前使用实际 state、实际上一 Motor23、clip/frame/gate 同时构造共享 history/task/command，Teacher 另取 future。当前显式 Command 为参考 heading 平面线速度及 yaw 速度与参考机体系 TCP 目标。Task 为实际机体系中的球或投放目标位置及 PLACE mode。参考时间受抓取、抬升、篮筐航向和撤离事件约束，冻结时把相应参考速度置零。实际状态偏离增大时，参考 Command 仍表达参考运动目标，未来轨迹特征给 Teacher 提供额外的相对参考误差，而 Student 依赖共享 Task 和历史。审计源码无坐标重排或两网络命令分歧证据。[输入构造](../src/supermimic/sugarv2/command_latent.py#L141) · [实际任务目标](../src/supermimic/sugarv2/dynamic_reference.py#L711)

固定输入中按实际归一化及 ±15 截断构造 790D 向量，在不同场景的同阶段样本中搜索近邻，距离为逐通道 RMS。运输的 352/frame5752 和 789/frame1680 距离 .01591，Teacher latent RMSE .01107，轮目标差 .0588rad/s。两者的前向速度约 .214m/s、TCP 机体系目标约 (.695,0,-.078)m，实际投放目标位置也相近。投放的 352/frame3801 和 588/frame1740 距离 .06410、latent RMSE .1423、轮目标差 .8655rad/s、臂目标差 .0386rad、jaw 差 7.98mm；相近输入仍存在不同的接触状态和未来操作时序。这里的输入距离不是严格相同的可观测状态，教师标签差异可能来自真实差异和未来时刻。尚无充分证据确认当前 Command 信息不足，或据此修改输入结构。具体状态、Task、Command、动作和近邻距离见汇总文件。

### 分项梯度与消融

下表为新 Student Encoder 在共享固定输入的各阶段子批（最多 512 条）上的梯度。按照已归档混合来源顺序取前 512，存在来源偏重，具体数值用于局部诊断。Latent 梯度已乘 .1。

| Phase | Action norm | Latent norm | Jaw norm | cos(Action,Latent) | cos(Action,Jaw) | cos(总,Action) |
|---|---:|---:|---:|---:|---:|---:|
| 接近 | .00651 | .00693 | .000011 | .693 | .032 | .915 |
| 转向 | .01019 | .01268 | .000063 | .635 | -.156 | .881 |
| 抓取 | .02077 | .01588 | .01058 | .643 | .027 | .877 |
| 抬升 | .01705 | .01708 | .000030 | .505 | -.042 | .867 |
| 运输 | .01758 | .01535 | .000947 | .854 | .028 | .966 |
| 对准 | .00761 | .01306 | .000333 | .859 | -.027 | .942 |
| 投放 | .01529 | .00916 | .07576 | .608 | .431 | .634 |
| 撤离 | .01005 | .01007 | .00231 | .820 | -.031 | .948 |

旧 Student 的同口径梯度另存 JSON。新 Student 的加权 latent/action 范数比约 .60–1.72，不同于此前旧 ring 局部诊断的数倍。两梯度在这些阶段子批的余弦均为正，无法确认方向冲突导致动作学习受抑。投放的 35 条样本 Jaw 梯度约为 Action 4.96 倍，该稀少样本中的幅度值得进一步分析。其总体代表性仍未知。

两组均从新 Best12088 的完整状态恢复，使用同一 Teacher、冻结 Decoder、Replay、优化器、随机数、物理状态、RSI、采样及 LR。显式 `--diagnostic-latent-ablation` 仅允许原 .1 权重恢复成 0，旧合同的缺省权重为 .1，其他字段逐一验证。两组各 131 Block、524 次更新、1,073,152 真实有效转移，零无效转移。35 项回归测试通过。

| 16 场固定验证 | 起点 | A .1 latent | B 0 latent |
|---|---:|---:|---:|
| 成功 | 5 | 3 | 3 |
| 投放 | 19 | 13 | 14 |
| 首球抬升 | 15 | 15 | 14 |
| 掉球 | 2 | 2 | 0 |
| 跌倒 | 0 | 0 | 0 |
| TCP RMSE mm | 56.81 | 86.89 | 75.33 |
| 腿 RMSE rad | .08582 | .10226 | .09531 |

固定输入 Action MSE（含原始验证及 RSI 状态）

| 阶段 | 起点 | A | B |
|---|---:|---:|---:|
| 抓取 | .001380 | .001412 | .001370 |
| 抬升 | .001059 | .001189 | .001064 |
| 运输 | .000661 | .000612 | .000577 |
| 对准 | .001734 | .001745 | .001768 |
| 投放 | .000568 | .000715 | .000692 |

B 的若干固定动作误差和闭环掉球有所改善，完整成功数与 A 相同，均低于起点。仅凭这组 131 Block 对照无法确认去除 latent Loss 会稳定提升任务能力。在线访问状态随更新自然变化。两个末期策略及完整状态保留供复核，本轮不继续扩大训练规模。[消融逐阶段结果](results/m1_student_distillation_mechanism_audit/summary.json)

## 下一阶段优先验证

1. 在 **当前 Teacher 实际偏离状态的纠偏能力** 上做优先对照。使用真实抓取后、前往篮筐时以及释放前的状态，评估 Teacher 在同一时钟下是否能够将球送入合法释放区域。优先验证问题是否源于参考时钟相对于运动进度的提前推进，同时测量捕获锚点及投放相对几何。现有 release 测试证实两例区域外解约束，尚未证明需要修改 Gate 或 Teacher。验收标准为固定验证布局中抬升后到合法释放的条件成功率、真实球体 XY 安全余量、Teacher 纠偏后完成率与掉球数，保持原辅助释放判据。
2. 使用相同完整状态及固定验证集做 **关键运输/对准/释放状态的监督数据质量与稳定性对照**。先记录每条操作窗口样本在实际输入、Teacher 动作、球与篮筐几何及接管结果上的对应关系，确保标签具有实际物理纠偏价值。优先控制阶段采样及短期更新引起的输出漂移，持续记录固定输入运动误差和完整任务成功，判断是否能够保持原始能力。现有证据不足以支持立即移除 latent Loss、扩充 Command 或解冻 Decoder。

## 复现及归档

本轮使用 `go2_unilab`、seed 731、CUDA 及逻辑 CPU 0–18 偶数编号。旧、新 Teacher 及 Student Best 的真实文件路径固定在诊断脚本中。新 Teacher SHA256 为 `2ddc9142df785e70f30e0e3e595c666e5160d5b45e5a69941c2b58f744d0eaf2`，旧 Teacher 为 `bb883aec855d073188b04d56907ccac6561a671304811249e9fc95b7d9439bfa`。原始 40 条物理全轨迹、fixed.pt、完整消融 checkpoint、历史 16 场复测和所有训练日志保存在本地实验目录，入库保存关键窗口及汇总、历史复测逐场结果、两组消融逐场结果与完整采集/更新日志（gzip）。原始大体积全轨迹和 fixed.pt 可从上述本地实验目录复核。[逐场评估与消融日志](results/m1_student_distillation_mechanism_audit/evaluation/)

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=logs/m1_multiball
out="$logs/student_distillation_audit_$(date +%Y%m%d_%H%M%S)"
mkdir "$out"
for block in 00000000 00001168 00002893 00004635 00005220 00005351; do
  python scripts/m1_student_dagger.py evaluate \
    --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
    --clean "$logs/student_bc.VE5O70DU/demos" \
    --checkpoint "$logs/student_dagger_formal_20261221_144416/train/checkpoint_$block/student.pt" \
    --output "$out/history_$block" --split validation --per-count 4 --device cuda --batch 16
done
python scripts/audit_m1_distillation_mechanism.py --output "$out/physical"
python scripts/audit_m1_distillation_early_recovery.py --output "$out/early"

source="$logs/student_latest_teacher_20261222_103611"
for group in A B; do
  extra=()
  if [[ "$group" == B ]]; then extra=(--diagnostic-latent-ablation); fi
  python scripts/m1_student_dagger.py train \
    --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
    --clean "$logs/phase_replay_teacher_20261221_193804/rolled_bank" \
    --teacher "$logs/phase_replay_teacher_20261221_193804/teacher_2/best/teacher.pt" \
    --pool "$source/pool" --resume "$source/train/best_state/state.pt" \
    --output "$out/ablation_$group" --max-minutes 180 --additional-blocks 131 \
    --dev-per-count 4 --eval-every-minutes 60 --grasp-fraction .10 --lift-release-fraction .05 "${extra[@]}"
done
python scripts/summarize_m1_distillation_mechanism.py --run "$out" --output "$out/results"
python scripts/render_m1_distillation_audit.py --trace-dir "$out/physical" --output "$out/results"
```

[实际诊断脚本](../scripts/audit_m1_distillation_mechanism.py) · [恢复分支](../scripts/audit_m1_distillation_early_recovery.py) · [训练与固定输入统计](../scripts/summarize_m1_distillation_mechanism.py) · [测试日志](results/m1_student_distillation_mechanism_audit/tests.log)

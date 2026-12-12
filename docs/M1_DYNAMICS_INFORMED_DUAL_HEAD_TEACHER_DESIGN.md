# CoMotive M1 运动学与动力学双先验 Teacher 架构审计与实施设计

2026-12-12 · 审计基线 [ea2657d](https://github.com/enffft/supermimic/tree/ea2657d797421d611b97b734cda2e9390c9abac5) · `feat/sugarv2-m1-student` · M1 + Piper-X · UniLab CPU MuJoCo 3.11.0 / PyTorch 2.11.0+cu126

本次只交付设计文档。下文的接口、配置、脚本名与门槛是下一轮的开发规格。证据分为 **[源码]** 仓库及运行库、**[历史]** 已归档实验、**[实测]** 本轮只读统计或临时数值验证、**[文献]** 原文及注明的实现、**[假设]** 尚需试验。**[决策]** 表示建议执行的方案，不代表已通过训练。所有抓取数字均来自仿真。

## 1. 决策摘要

**[决策] 先把可抓球的控制器变成可复现的基准，再检验学力矩有没有增益。** 首选运动残差加完整前馈（方案三）。唯一长期对照为同一动作残差网络加冻结的标定表。首轮关闭抓后辅助和在线替换，只做分阶段短测。第一轮只回答两个问题。

1. 同一物理状态、同一时钟下，能否从旧标定准确拆出前馈并无损执行，然后让监督策略独立复现它？
2. 同等物理步数下，网络预测和更新前馈，能否在固定前馈已经能抬球的基础上，延长持球、改善运输并保持接近能力？

| 决定 | 第一版规格 | 证据或止损条件 |
|---|---|---|
| Actor | 共享编码与主干，23D 运动残差，18D **完整**腿臂前馈。固定底盘差速与肩部 J1 反馈置于网络外，两组始终同用 | [历史] 去掉位置补偿，固定集从 16 次抬升降至 0。没有证据表明必须学习全部补偿 |
| 标签 | 方案 A，按实际锚点裁剪恢复的等效总前馈，单位 N·m，含速度前馈。部署契约 `qd_des=0` | [实测] 全库对角两轮支撑帧仅 0.42% 通过原筛查。完整逆动力学 B 先做离线对照 |
| 执行 | 路径 D，固定增益下先合成等效位置，再沿现有 24 路 actuator 执行，每 20 ms 保持指令，4 个 5 ms 子步重算 PD | [实测] 原场景独立常数力项与折算位置的 10 步数值对照见第 4 节 |
| 时钟和夹爪 | 每球单独 `safe_lift+12`，保留真实 35 mm、闭爪等待和篮框朝向门槛。下一帧标定，保留最多 5 mm 单指预压 | [实测] 全库 2,500 个事件加 12 帧后升高 74.0–78.8 mm |
| WM | 接口接收裁后 23+18，固定可微层折算到实际执行的 23D，再进 79+23 模型。Replay 同存分解和执行值。Previous Action 仍为执行 23D | [推导] 固定增益下同一等效目标诱导相同的子步控制律。只有未合成的 23D 会漏掉力矩 |
| 学习 | 组合控制器真实闭环采集，分组监督，冻结策略预热新 WM 和 Critic，通过干预测试后才允许 4 步 BPTT。RL 保留小权重、高置信邻域监督 | [假设] 学习前馈的价值取决于闭环表现。策略拟合或 WM 不合格时保留查表版 |
| 成功 | 主目标无辅助完整出生，跟踪到首球、持球 2/5 秒、到框、留篮及整场全部成功分别报告 | [历史] 31/40 首球抬升全部以掉球结束，仍为 0 次投放 |

**不做** Student、夹爪结构或力控、运输路径重排、全套奖励重调、在线 QP、同时维护三套训练器。任何 Gate 失败都停在该层，不以增加训练时长代替修正。

## 2. 从提交、任务条件和结果还原退化

### 2.1 哪一次是真的“参考加残差”

| 版本与资料 | 控制和实验边界 | 结论 |
|---|---|---|
| `fb7e1f1 / 43a4c8f / 4e58936`，[UniLab 训练](M1_UNILAB_TRAINING_REPORT.md)、[迁移](M1_UNILAB_MIGRATION.md) | #295 已能 8/8 抓起。1,024 环境、64 步、PPO 续训，新增 65,011,712 步，#1049 为选出的中间权重。原报告说明当时含工作树改动 | [历史] 旧任务按球独立重置，训练三个源场景，八段来自 ep_012、ep_026，均有历史选模使用 |
| `ce08749` [Tracker](M1_TRACKER_FOLLOW_HOLD_EVALUATION.md) 与 `1d2a3ef` [多任务](M1_MULTITASK_SUPERMIMIC.md) | #2000 的抓持门槛、跟随训练和网络不同。#2747 从 #1049 系列迁移 | [历史] Tracker 关辅助 25/30 抬升、21/30 持两秒、0/30 放框。多任务开辅助四球合计 4/8 颗入框，关闭 0/8 |
| `d4fb08f → 820b9f6 → d115eff`，[动态库](M1_DYNAMIC_MOTION_BANK_TEACHER.md)、[早期退化](M1_DYNAMIC_MULTIBALL_TEACHER_REGRESSION.md) | 新建 CommandTeacher、直接输出，早期 5 步想象。末轮 #4079 换回 #3376 腿动作即可去掉 20/20 失稳 | [历史] 早期倒地问题已和当前远离目标分开 |
| `afcc6ee → 41a9ed4 → a02264e → f62248d`，[对齐](M1_SUPERMIMIC_TRAINING_ALIGNMENT.md)、[轮心与探索](M1_WHEEL_TRACKING_AND_AR1_EXPLORATION.md)、[交互](M1_INTERACTION_ADAPTIVE_TRACKING.md)、[姿态](M1_GRASP_POSTURE_AUDIT.md)、[稳定性](M1_STABILITY_SLIP_WAIT_OPTIMIZATION.md) | #382 接近但张爪，#483 闭爪四轮同时接地仅 36.1%。#513 只有夹爪走参考残差，腿臂轮直接预测 | [历史] #483 / #513 / #575 固定抬升 0 / 6 / 0。#575 XY 更准，抓取退化。把 #513 的腿或臂硬投影到新残差范围均变 0/20 |
| `5b7a5e5 → a55bda4 → ea2657d`，[四小时](M1_FULL_RESIDUAL_DYNAMIC_BANK_TRAINING.md)、[上轮复盘](M1_TEACHER_RESIDUAL_RETROSPECTIVE.md) | #575 只供清单和元数据。重建网络、换动作中心、扩库和时钟。#357 累计 17,547,264 个控制步、1,649 次 Actor 更新 | [历史] 27,294 个结束回合零抬升，32 次失稳。#23 后无新增双指回合。不能据此判定 PPO 胜过 BPTT 或全身残差无解 |

[源码] 对比 `git diff 4e58936..ea2657d -- src/supermimic/sugarv2/ball_teacher.py`，单球标定和锚点保留，后续差异涉及多任务模型掩码等。旧 [Teacher](../src/supermimic/sugarv2/ball_teacher.py#L64) 用 72D 篮框相对状态、23D 历史和六帧 252D 目标的 64D 编码。`action_prior` 取下一帧，`Teacher.forward` 在 atanh 空间加 decoder，采集保存高斯 raw 和 logp，执行 tanh。`update_from_rollout` 对真实 GAE 标准化、概率比截至 0.8–1.2，3 轮、每轮约 8 批，Critic 拟合真实回报。正式辅助续训走 PPO。

[历史] 旧八段闭爪前均 150 帧、直行 0.562 m。新固定 20 场需 306–555 帧、0.918–1.451 m，15 场累计转角 48°–77°。工具点从 [0,−16,108] mm 改到约 [0,0,134] mm，[运动生成记录](M1_MOTION_GENERATION.md) 的两种 TCP 要按字段区分。旧 [BallTask](../src/supermimic/sugarv2/ball_task.py#L455) 要求双指且球心高于半径加 50 mm 连续 12 帧，之后才接合 CONNECT。当前资格、实际升高和等待是分开判断的。不能横比百分比。

### 2.2 原始数据交叉核对

[历史＋实测复核] 本轮读取下列 11 份 JSON，按场景复核事件和计数。第 4 节另列新增数值实验。

* [history](results/m1_teacher_review_20261212/history.json) 与本轮重放均为原网开关辅助各 8/8 抬升，开辅助最终落框 8/8，严格稳定且不碰框 3/8，关辅助最终 0/8。仅标定先验开关均 8/8 抬升，开辅助落框 1/8。未补偿参考在旧段也有 7/8 抬升。
* [fixed](results/m1_teacher_review_20261212/fixed.json)、[random](results/m1_teacher_review_20261212/random.json)、[random_513_full](results/m1_teacher_review_20261212/random_513_full.json) 中 #513 固定 13 双指、6 抬升，随机 22 双指、9 抬升、1 持两秒。#357 两集均零双指。固定首抓开始时 #357 底盘 XY 错 81.4 cm、TCP 距球 107.8 cm，标定先验的 XY 错 10.9 cm。这里是事件帧中位数。
* [gate_fixed](results/m1_teacher_review_20261212/gate_fixed.json) 中闭爪前 150 帧重置、单用标定先验，停止点 +0/+6/+12/+24 帧分别 0/0/17/17 次抬升，完整出生均为 0。[components](results/m1_teacher_review_20261212/components.json) 的组合反馈去位置补偿为 0 双指、0 抬升，去预压为 3、0，改当前帧为 17、16，持两秒降至 10。
* [feedback_fixed](results/m1_teacher_review_20261212/feedback_fixed.json)、[feedback_random](results/m1_teacher_review_20261212/feedback_random.json) 对照见下表。[carry_fixed](results/m1_teacher_review_20261212/carry_fixed.json)、[carry_random](results/m1_teacher_review_20261212/carry_random.json) 继续到终止，47 次抬升全部掉球，随机组中位 2.12 s。末帧两指法向力均为零，仍命令 22.5 mm。滑移起因未确定。
* [learning](results/m1_teacher_review_20261212/learning.json) 中 #1–13 与 #14–23 各新增 66 和 10 个双指回合，后续 1,603 次更新没有新增。回合首事件按发生块计，不除以同块结束回合。

| 完整出生、无辅助，均为首球 | 固定 20，双指 / 抬升 / 持 2 s | 随机 40，同口径 |
|---|---:|---:|
| 标定 + 纵向，+12 | 4 / 4 / 4 | 3 / 3 / 2 |
| 再加差速，+12 | 5 / 5 / 4 | 10 / 9 / 9 |
| 纵向 + J1，+12 | 14 / 13 / 5 | 26 / 26 / 7 |
| 纵向 + 差速 + J1，原上限 | 16 / 0 / 0 | 33 / 0 / 0 |
| 纵向 + 差速 + J1，+12 | 16 / 16 / 14 | 33 / 31 / 24 |

[历史] 按 [评测脚本](../scripts/compare_m1_full_residual.py) 的全程口径，#513 / 全身零残差 / #357 的 Base XY RMSE 为 7.72 / 67.97 / 59.66 cm，轮心为 9.60 / 3.67 / 3.90 cm，TCP 为 5.94 / 108.46 / 97.80 cm。各策略含不同等待时长。轮心是机身系 FK，无法体现整机航向、滑移积分和路径误差。应先解决接近，再看上提，最后看运输。把 31 次抬升归给单一前馈项没有配对证据。

## 3. 现有代码和实际控制链

| [源码] 入口 | 现有契约及改动风险 |
|---|---|
| [Reference 与 MotionBank](../src/supermimic/sugarv2/dynamic_reference.py#L117) | `record.accepted && geometric_checks_passed`，按任务顺序读取事件。FP32 75D 帧按 offset/length 连排，启用 heading 速度时改写末 3 列。`condition` 取偏移 [0,2,5,10,20,35] 的 6×42。等待会掩去根速度、轮速、command，未清全部关节速度 |
| 同文件 `observation / CommandTeacher` | 93D = 根 10、位置与爪 19、速度与爪 23、last 23、TCP 9、球相对 6、双指和资格 3。目标 4、速度 3、future 经 252→192→128→64 和 tanh，拼为 164→256→192→128→23。实际传感与名义附着不同 |
| [动作](../src/supermimic/sugarv2/dynamic_actions.py)、[控制](../src/supermimic/sugarv2/dynamic_control.py)、`execute` | 当前帧几何角加 ±0.35 rad、轮速加 ±3 rad/s，单指加 ±15 mm。出生中心 c，full residual 尺度 s 扩至覆盖两侧限位。`(target-c)/s` 按物理界裁剪，轮 ±9，爪 [0,0.05] m。观测的 center/scale 另存。零残差未含旧补偿 |
| [Lane](../src/supermimic/sugarv2/interaction_unilab.py#L191)、[多球](../src/supermimic/sugarv2/dynamic_unilab.py#L235) | `apply_action` 保存 last 后解码、按 motors 重排、复制两指，写一次再 step(4)。步后 qpos/qvel 与最后子步派生传感有时相差，复核要保持一致。训练约 45% RSI，限首球接触前，有出生扰动。评估从 frame 0、无扰动 |
| [学习器](../src/supermimic/sugarv2/dynamic_learning.py#L221)、[网络](../src/supermimic/world_model/dynamics.py) | Replay 192 帧/环境，16 行留作内部验证，均匀时间抽窗，跨块，保留终止转移，屏蔽换球和其后。canonical WM 去世界 XY/yaw，79+23→1024×3→72，积分根速度，轮角置零，接触增量截到 [0,1]。未显式建模球自旋、其他球、框碰撞上下文和求解器内部状态 |
| [采集与保存](../src/supermimic/sugarv2/dynamic_train.py#L181)、[探索](../src/supermimic/sugarv2/dynamic_exploration.py)、[配置](../configs/m1_supermimic_full_residual.yaml) | 2048×24 / 块，真实采集在 tanh 前加 AR(1)，ρ=.95，稳态 σ=.12，reset 重采。每学习周期 10 次 WM，H=8、2048/512，replay ratio 16，预热 64 周期。策略 H=32、4096/1024，冻结 WM/Critic 参数，经软生存及末端 V 反传，Critic 输入 352D，imagined GAE，γ=.99、λ=.95、5×4 更新 |
| [课程](../src/supermimic/sugarv2/dynamic_curriculum.py#L101)、[轮地](../src/supermimic/sugarv2/dynamic_wheels.py)、[轨迹](../src/supermimic/sugarv2/dynamic_policy_trace.py) | 依据 ID 掌握后退出采样，等 Lane 和 Replay 不再占用才回收并重映射。一切按旧 slot 存的新缓存都会串数据。`verify_mastery / run_policy / diagnose_world_model / replay` 与训练都要版本分派，包含 [播放入口](../scripts/play_m1_dynamic_teacher.sh) |

[源码＋假设] 当前奖励对齐尺度 45 mm，误差 0.2 m 时直接对齐项约 $5.3\times10^{-9}$。硬门控不提供连续梯度。0.275 m 蹲姿的 32 步软生存乘积约 0.49，0.325 m 约 0.91，可能鼓励高站姿。只监控，先不改奖励。若模型能保持双指却错估首次接触或脱离，平均损失仍可很低。

## 4. 力矩标签的定义、等效性和本轮验证

**[决策] 优先得到方向可靠、量级有用的补偿。** 标签只对指定增益、控制时序和执行器成立。首版接受接触分配近似、未建模负载及非零基座残差。需要严格保证的是执行语义、数据对齐与物理安全边界。评价依据为补偿前后配对的姿态、接近、双指、抬升和持球。无需让逆动力学求解通过才开始监督。

### 4.1 A 的来源

[源码] [`reference_motor_targets`](../src/supermimic/sugarv2/ball_teacher.py#L64) 按名字映射关节地址与 actuator。历史重放直接调用原函数并保留传入数组 dtype。新库适配以 `Reference.frames` 的 FP32 构造 `root/joints/velocities`。

1. 写自由根、22 关节位置速度，世界角速度旋回机身。两滑指未写入标定的 MjData，保留默认状态。`mj_forward` 的 `qfrc_bias` 是重力、科氏、离心等速度偏置项，有机械臂构型和运动耦合，不含 $M\ddot q$、被动阻尼、约束力或 actuator 力。球是独立自由体，未把持球载荷传给手臂。
2. 轮胎圆柱中心 $p_i$，轴 $a_i$ 取 geom 旋转矩阵第 3 列，半径 r、半宽 b。$d_i=r\sqrt{\max(0,1-a_{iz}^2)}+b|a_{iz}|$。旧式支撑判断 $p_{iz}-d_i<0.009$，假定零地面，当前地面为零。非零地面需新版本并减去 floor。没有读取实际轮载。
3. 支撑轮构成矩阵，列为 $(p_{ix}-c_x,p_{iy}-c_y,1)$，c 为 BASE_LINK 子树 COM。最小二乘拟合 $(0,0,1)$，截到 [0,1] 后重归一，乘 $-m g_z$。无支撑或权重全零取零并标记异常。剪裁后力矩平衡未必成立。用 $p_i-d_i e_z$ 处 `mj_jac` 的 z 行，仅施加竖直力。
4. 对腿臂 P 算 $T^*=h_P-\sum_i J_{i,z,P}^{T}F_{iz}+K_d\dot q^{ref}_P$。它把速度前馈合进总补偿。旧算法未显式处理 gear、关节被动项或力矩上限，最终执行器另有限幅。轮在此处被显式排除。
5. 单指开度 $g=(q_7+q_8)/2$，$g_p=g-0.005\,\mathrm{clip}((0.045-g)/0.015,0,1)$，单位 m。27.5 mm 得 22.5 mm。45 mm 以上不加预压。旧归一化再截 ±0.97，故 50 mm 名义全开映为 **49.25 mm**。这是位置偏置，不能保证夹持力。静止且开度固定时 5 mm 对应每指约 4.25 N 的额外驱动力请求，接触法向力需另测。

### 4.2 严格恢复什么量

以下逐关节运算，$C$ 为归一化 ±0.97 裁剪，$D(x)=c+s x$，$N=D^{-1}$，$L$ 为对应版本物理命令界（含启用的 ctrl 限制），$k$ 为实际取表帧。下标 a 是标定锚点，0 是未补偿锚点。

$$
x_a=C(N(q_k^{ref}+\mathrm{clip}(T^*/K_p,-0.22,0.22))),\quad
x_0=C(N(q_k^{ref})),\quad
u_a=L(D(x_a)),\quad u_0=L(D(x_0)).
$$

**旧任务复现** 固定运动标签为 $q_d=u_0$，监督量 $T_A=K_p(u_a-u_0)$。若选择未裁剪的几何角当 $q_d$，同一控制律必须改用 $K_p(u_a-q^{ref})$，禁止混用这两种分解。锚点夹到关节限位时，标签可能远小于原计算。对原网络输出 $z$，令

$$
x_\pi=\tanh(\mathrm{atanh}(x_a)+z),\quad u_\pi=L(D(x_\pi)).
$$

离线对账取 $q_d=u_0+(u_\pi-u_a)$ 且 $T=T_A$，于是 $q_d+T/K_p=u_\pi$。若分解后的 $q_d$ 自身越界，改取 $q_d=L(q_d)$ 并重算 $T=K_p(u_\pi-q_d)$，注明这只用于对账。旧网络下一步仍读原 $x_\pi$，不可把物理裁剪值反编码回历史网络。`tanh(atanh(x_a)+z)` 的零点斜率为 $1-x_a^2$，网络反馈不能按 $K_p s z$ 线性剥离。

**当前库组合反馈** [诊断脚本](../scripts/audit_m1_teacher_transfer.py#L261) 在 ±0.97 锚点之后、最终物理界之前加 J1 和轮速反馈。为精确保序，新库缓存 $T_A^{pre}=K_p[D(x_a)-D(x_0)]$，运行时先算 $b=D(x_0)+f_{geom}$，再按第 5 节投影。无反馈且两锚点都合法时与上式一致。若有限位，保存 `T_label_pre` 和投影后的 `T_exec`，监督前者，执行及蒸馏用后者。不得把反馈导致的限幅误认成动力学真值。旧 #1049 用其原 envelope，新库用 #357 的 action_definition，绝不交换。

对同一子步状态 $q,v$，位置伺服与独立总前馈的限幅前请求满足

$$
K_p(u-q)-K_d v = K_p(q_d-q)-K_d v+T,\quad u=q_d+T/K_p.
$$

如果以后电机显式输入 $v_d$，独立字段应发 $T-K_d v_d$。若要补被动阻尼，必须先定义 $T_{dyn}$ 是否已扣除 `qfrc_passive`。不要把 actuator 的 $-K_d v$ 再当关节阻尼。以上是**等效请求**。对称饱和函数 S 后实际增量为 $S(PD+T)-S(PD)$，随状态变化，一般不等于 T。只要两路先合再以同样顺序限幅，总力仍等价。

### 4.3 新增的轻量物理验证

**[实测]** 本轮在 `go2_unilab`、单线程 BLAS、无训练下运行。代码只在进程内做对照，未改变资产、MJCF 文件或仓库脚本。以下结果不包括学习网络的新成绩。

| 试验 | 方法和结果 | 适用范围 |
|---|---|---|
| 旧八段 | 复用 [历史脚本](../scripts/audit_m1_teacher_history.py) 的任务、#1049、原网与仅先验，开关辅助各一次。四组抓起均 8/8，最终落框分别为开 8、1，关 0、0。用实际解码限幅后的动作做 FP64 分解，再合成位置最大差 $1.09\times10^{-19}$ rad 以内 | 仍由旧动作驱动物理，分解是并行核算，未声称新执行器闭环已上线 |
| 当前标定幅值 | 固定 20 场每条从首帧至首个 safe_lift+100，11,872 帧。腿峰值约 51.05 N·m，J2 峰值 7.04，J1 仅约 0.0056。18 维有 4,884 个关节帧满足等效偏移绝对值 >0.219999 rad。此样本无腿臂锚点 ±0.97 或最终位置再截断 | 要给 J2 的输出留裕量，不能用统一 180 N·m 归一化。一次标定墙钟约 2.08 s，仅供估算 |
| 显式常数力项 | 在 #357 的四球 XML 上复制独立 MjModel。20×6 个初态各执行 10 个周期、每周期 4 子步。一路发送补偿位置，另一路发几何角，另模型的 affine `actuator_biasprm[a,0]` 每周期写入独立 T，原速度项和隐式求解保留。首周期最大 actuator force、广义驱动力差均 $5.69\times10^{-13}$ 以内。全程两种力差均 ≤ $4.02\times10^{-12}$，qpos、qvel 分量最大差分别 ≤ $6.0\times10^{-14}$、$8.08\times10^{-12}$ | 短轨迹腿臂无力饱和。另用 ±5 rad 人工请求，对侧 ±4.8 rad 加 ±0.2 Kp，腿/臂分别截到 ±180/100，广义驱动力差为零。改模型常数只适用独立测试，批量共用模型时会串环境 |
| 组合闭环 | 复用 `gate_probe`，固定集完整出生、关闭辅助。FP32 先由表拆出 T 再合回，最大归一化差 $5.96\times10^{-8}$，原版与往返版抬升场景 ID 一致，见下表 | 这是路径 D 的近抓取闭环对照。未测新训练器、多球后半程或实机 |

| 仅改变表内腿臂总补偿倍率，保持下一帧、预压、组合反馈、+12 | 双指 / 抬升 / 持 2 s，分母均 20 |
|---|---:|
| 原表，未拆分 | 16 / 16 / 14 |
| 拆分再合成，1.00 | 16 / 16 / 14 |
| 0.99 / 1.01 | 16 / 15 / 13　和　17 / 17 / 12 |
| 0.95 / 1.05 | 15 / 15 / 11　和　18 / 17 / 10 |
| 原表，仅在 `stationary` 为真时清空轮速基值，再加反馈 | 16 / 16 / 14 |

[判断] 粗略方向已能帮助抬升。5% 统一增益偏差也会损失 3–4 次持球。测试仅覆盖同方向缩放，不能外推到逐帧随机误差、错相或反号。冻结对照未覆盖篮框等待，不能据此更改正式冻结策略。

**复核步骤** 使用 [上轮运行环境](M1_TEACHER_RESIDUAL_RETROSPECTIVE.md#7-复现与证据边界) 与 `scripts/audit_m1_teacher_transfer.py:main` 的固定库加载、线程和种子。新试验没有另存原始文件，以下为重建规格。

```python
# 闭环测试，每个倍率均从原表重新构造，P 是下文的 18 个逻辑索引组成的 list
q = legacy.data["joints"][..., P]
orig = legacy.calibrated.clone()
T = kp * (lane.center[P] + lane.scale[P] * orig[..., P] - q)
for r in (1., .99, 1.01, .95, 1.05):
    legacy.calibrated = orig.clone()
    legacy.calibrated[..., P] = (q + r*T/kp - lane.center[P]) / lane.scale[P]
    result = gate_probe(lane, legacy, None, None, 12, "combined")
```

显式力项测试的六个起点为 0、floor(grasp_start/2)、grasp_start、grasp_end、safe_lift、safe_lift+12。新建两份 MjData，机器人按参考填根与 24 关节，角速度旋回局部，球放场景初始位置，未用球留模型默认。只测动力学映射。各周期用下一帧表，先按 FP32 解码旧命令 u，转换 FP64 后取 $T=K_p(u-q^{ref})$。两份轮、指命令一致，四次 `mj_step` 后逐子步对比 `actuator_force / qfrc_actuator / qpos / qvel`。另做正负人工饱和的 `mj_forward`。历史对账使用 $q^{ref}$ 作分解基点，保留旧网络历史。

## 5. 双头 Actor 的控制定义

### 5.1 选型和可辨识性

| 候选 | 初始控制、探索及蒸馏 | 取舍 [决策] |
|---|---|---|
| 直接预测两个完整量 | 无参考捷径，Student 接口直接，但 41 维随相位变化，预训练一开始连站姿和轮速都没保证 | 暂缓。Teacher 允许参考，蒸馏可保存合成后的绝对标签 |
| 两个量都加残差 | 零输出严格恢复表，探索小。监督零残差无法证明网络学到了前馈，仍需部署时查表 | 只保留其最简单特例，T 直接查 A 表、无力矩残差，Action 可学。共用执行和 WM |
| **运动残差 + 完整总前馈** | 零运动输出保留几何控制，力矩必须预训练。推理无力矩表输入，无在线逆动力学。Teacher 仍依赖运动参考 | **主线**。先过闭环监督门槛，失败保留查表，禁止靠混入表掩饰独立预测失败 |

对任意 $\delta$，$(q_d+\delta,T-K_p\delta)$ 与 $(q_d,T)$ 在未裁剪区不可辨识。奖励和 WM 只能识别合成量。这套架构的预期收益来自**监督分工和更好的初始化**。通过固定基准、分头监督、有限控制范围、冻结对照和可测的抵消率约束分工。若纯预测只重现查表，优先保留更稳的查表 Teacher，并继续导出两种标签。RL 后 T 可以含状态反馈，不能再解释为唯一的逆动力学分解。

### 5.2 索引、输入、输出

[源码＋决策] 所有索引从 0 开始。逻辑顺序遵循 `M1_JOINTS`，与 MJCF actuator 顺序不同。

| A23 逻辑位 | T18 位 | 关节顺序 | 运动残差半幅，建议值 |
|---|---|---|---|
| 0,1,2 / 4,5,6 / 8,9,10 / 12,13,14 | 0:12 | FAR、FBL、RAR、RBL 各 ABAD、HIP、KNEE | 0.10 rad |
| 3,7,11,15 | 无 | 同序 FOOT | 1.5 rad/s |
| 16:22 | 12:18 | piper_x_joint1…6 | 0.10 rad |
| 22 | 无 | joint7、8 同一单指位移 | 0.005 m |

以上幅度是**已有反馈以外**的纠偏预算，分别相当于腿 25、臂 3.2、轮 0.75 N·m 和每指约 4.25 N 的未饱和增量。若有持续撞界，按组核查误差和任务后果，禁止统一放大。

[决策] 保留 `condition` 的四元组，另加 `prior_features[B,46]`。取与命令同帧的 18 位置（观测 center/scale）、18 速度（腿 /5、臂 /4）、机身系重力方向 3、机身系角速度 /2 共 3、A 的名义支撑位 4。支撑位由轮胎净空的无动力学 FK 得到，用 [wheel_contact_kinematics](../src/supermimic/sugarv2/dynamic_wheels.py) 或离线预存 4 位，并用标定函数逐帧校验。严禁将 T、带补偿电机目标或未来实测接触直接喂给网络。冻结等待时仍读命令帧的原始特征。

* future 保持 252→192→128→64，末端 tanh。共享主干输入 93+4+3+64+46=210，Linear+SiLU 三层 256、192、128。Action 线性 128→23，权重和 bias 全零。Torque 线性 128→18，正交 gain 0.01，bias 零。均输出未压缩 logits，映射在 FP32 完成。Critic 拼未编码特征 93+4+3+252+46=398→256→192→128→1。
* 运动残差 $r=S_a\tanh z_a$。完整前馈 $T=B\tanh z_T$。首版固定 $B=(66\ \text{腿},8.448\ \text{臂})$ N·m，即 $1.2 K_p\cdot0.22$，避免标定峰值恰落在 tanh 渐近线。用于损失的逐关节尺度另算。查表对照直接取 $T_A^{pre}$，不叠加网络力矩。新网络未经预训练即使零输出也**不**恢复 A。
* 第一版腿臂 18D。旧轮是速度伺服，只给目标角速度。腿补偿可改变法向载荷和轮轴姿态，J1 与转向反馈能减小相对位置误差。仅凭全局轨迹差不能证明缺轮驱动力矩。轮轴 $K_v=0.5$，额外 1 N·m 等效 +2 rad/s，和速度残差也冗余。只有持续接地、无明显滑移、速度误差和牵引不足同时存在，且配对轮速增量试验有效，才评估 22D。滑移、悬空或速度命令饱和先查轮地和控制余量。夹爪保持位置预压，单独记录两指传感。

### 5.3 固定反馈与时钟

[决策] **保留简单几何反馈作为 Teacher 正式名义控制器**，采集、预训练回放、RL、查表对照、评估共用。监督的运动头学其上的修正，蒸馏时导出含反馈的绝对目标。严格区分当前帧 f 的反馈、下一帧 k 的标定和步后评分帧。

1. `i=gate[:,TASK]`，按任务序号取 events，访问球几何用 `order[clip,i]`。新增并行 `lift_cap[clip,i]=min(safe_lift+12,lift_end,release-1)`，从 record 读取 lift_end，缺失回退至 release−1 的上界并记录；若停止点参考升高不在 65–90 mm，隔离复核。保持原 events 和 safe_lift。`interaction` 的 limit 与 waiting、`get_future` 的 PICK 终点同时改，等待从新上限开始计，50 步超时；另测从旧停止点计时来分离时间效应。
2. 仍需双指各 >0.05 N、距离 <45 mm、相对速度 <0.35 m/s、连续 12 步，且过 grasp_end、实测升高 ≥35 mm。闭爪等待最多 250 步。保留转向结束时 20° 门槛及现有 `heading_count > 250` 判定。物理与想象共用判据，后者接触为预测值。禁用 CONNECT。
3. 命令表 `k=min(f+1,segment_end)`，非末球 segment_end 为 RECOVER，末球为 length−1。忠实复现探针，闭爪冻结与 LIFT 停驻时重复 k，LIFT 处允许命令看后一帧，future 仍按本节第 1 条截断。篮框朝向等待期间 k 取当前帧且轮速基值清零，保留差速纠偏，关闭纵向反馈以免冲框。此处为新约定，尚无运输成功验证。`stationary` 的观测、奖励掩码保持原实现，显式区分命令表。换球后下一控制步重取 i，绝不跨球预读。
4. 令 $(e_x,e_y)=R_z(-\psi)(p^{ref}_{xy,f}-p_{xy})$，$\epsilon=\mathrm{wrap}(\psi_f^{ref}-\psi)$。轮速增量 $\mathrm{clip}((3e_x+[1,-1,1,-1]\cdot1.5(\epsilon+e_y/0.75))/0.0975,-3,3)$。这是已测经验增益，不能直接当作底盘角速度指令。
5. 同一参考夹持中心 $p^*_{tcp,f}$ 在实际和参考机身下分别投影成 $l=R^T(p^*_{tcp,f}-p)$，方位 $\beta=\mathrm{atan2}(l_y,l_x-0.155)$。J1 加 $\mathrm{clip}((f-impact_i+100)/50,0,1)\cdot\mathrm{clip}(\mathrm{wrap}(\beta_{act}-\beta_{ref}),-0.35,0.35)$。延续原探针到该球结束。分母与分子同时趋零时用安全输入 (0,1) 并记无效。Torch 向量化，禁止用评测的 `lane.rows` 代替训练 `reference`。

## 6. 动力学标注和库管理

### 6.1 已有资产值得复用到哪一步

[源码] [生成器](../tools/ball_collection/dynamic_bank.py#L162) 已调用 [analyze_dynamics](../tools/ball_collection/generate.py#L90)。[dynamics.py](../tools/ball_collection/dynamics.py#L115) 的 `screen / allocate_pair / allocate_contacts / torques` 已实现质心力矩平衡、双点摩擦区间、多点伪逆、MuJoCo RNE、接触 Jacobian、带球惯性及浮基残差。多点伪逆后检查摩擦，不保证找到存在的可行解。`estimated_joint_torque` 按生成模型 DOF 去自由根后排列，含轮与滑指，单位混合，未含本项目速度补偿。`dynamics_frame_passed` 来自质心筛查，不等于 18 关节力矩验收。`analytical_repair` 会重合成运动，不在本轮自动开启。

[实测] 按 #357 checkpoint 的 `metadata.references` 逐条扫 NPZ 和 record。1,000/1,000 均有 `estimated_joint_torque, contact_force_world, floating_base_residual, dynamics_frame_passed, contact_mask, base_ang_acc`，整条 `analytical_dynamics_screen_passed` 均为 false。固定集首条重建 [Robot](../tools/ball_collection/scene.py#L275) 与训练模型机器人子树质量均约 47.278 kg，前者 nq/nv=31/30，后者含四自由球为 59/54。这不保证惯量、摩擦和 DOF 顺序均相同。

| 集合、按计划 contact_mask 计 | 样本帧 | 原筛查通过 | 通过率 | 固定集浮基转动残差范数 P50 / P95，N·m |
|---|---:|---:|---:|---:|
| 全库，四轮 | 3,653,597 | 3,643,597 | 99.73% | — |
| 全库，双轮 | 1,389,740 | 5,898 | 0.42% | — |
| 固定 20，四轮 | 73,403 | 73,203 | 99.73% | 0.000054 / 0.00448 |
| 固定 20，双轮 | 27,522 | 124 | 0.45% | 4.98 / 11.26 |

固定集双轮接触矩阵秩全是 5，四轮为 6。两个点力无法独立产生绕两接触点连线的力矩。误差还可能来自参考加速度、点接触假设、轮胎接触面和求解方式。不能从筛查失败推断这些运动一定做不到，更不能把失败标签直接当真值。**A 路不按该掩码丢掉转弯训练数据。** 全库 2,500 个事件的 lift_end 比 safe_lift 晚 35–37 帧，+12 的升高中位 76.33 mm。原始轮速绝对峰值 5.743 rad/s。

复核方法如下，在仓库根目录执行，仅读本机资产。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/go2_unilab/bin/python"
"$py" -B - <<'PY'
from collections import Counter
from pathlib import Path
import json, numpy as np
from supermimic.sugarv2.dynamic_train import checkpoint
run = Path("logs/m1_multiball/teacher_full_residual_dynamic_bank_240min")
meta = checkpoint(run/"teacher.pt", metadata_only=True)
for paths in (list(map(Path, meta["references"])),
              [d/key for i in range(1,5) for d in [run.parent/f"eval_{i}"]
               for key in json.loads((d/"index.json").read_text())]):
    counts, rise, moments = Counter(), [], {2:[], 4:[]}
    for path in paths:
        rec = json.loads((path/"record.json").read_text())
        counts["whole"] += int(rec["quality"]["analytical_dynamics_screen_passed"])
        with np.load(path/"episode.npz", allow_pickle=False) as z:
            n, ok = z["contact_mask"].sum(1), z["dynamics_frame_passed"]
            for a in (2,4):
                counts[a] += int((n==a).sum())
                counts[a,"pass"] += int(ok[n==a].sum())
                if len(paths)==20:
                    moments[a].extend(np.linalg.norm(z["floating_base_residual"][n==a,3:],axis=1))
            for b in rec["scene"]["task_order"]:
                ev = rec["events"].get(str(b),rec["events"])
                rise.append(z["ball_reference_positions"][ev["safe_lift"]+12,b,2]
                            -rec["scene"]["balls"][b]["position"][2])
    print(counts, len(rise), np.percentile(rise,[0,50,100]))
    for a, values in moments.items():
        if values:
            print(a,np.percentile(values,[50,95]))
PY
```

### 6.2 数据契约与生命周期 [决策]

原始 `Reference.frames[N,75]` 不扩列。0:13 根世界位置、wxyz、世界线角速度，13:37 关节位置 24，37:61 速度 24，61:68 新 TCP 位姿，68:71 当前球，71:72 名义附着，72:75 command。跟踪、重置和 FK 都用原几何。按 reference ID 旁挂版本化文件，以下维度均以时间 N 为首维。

| 数据 | 类型与单位 | 存放 |
|---|---|---|
| `tau_total_pre[N,18]` | float32 N·m，P 顺序，A 的 $T_A^{pre}$ 或 B 经过命令域转换的同义量 | 分离缓存及设备连续表 |
| `valid_bits[N] / support_bits[N] / flags[N]` | int32 低 18 位有效，uint8 低 4 位 A 支撑，uint8 依次记录切换邻域、偏移截断、锚点截断、物理裁剪、异常、B 回退 | 同偏移连续表，用 int32 解位。异常与正常截断分开 |
| `lift_cap[R,4]` | int64，每条按执行顺序，未用填 −1 | 事件旁表，add/compact 同步 |
| `q0[18], wheel_base[4], jaw_pre[1]` | rad、rad/s、m。用原帧即时计算 $D(x_0)$、轮速归一后截 ±.97 再解码、预压和爪锚点 | 派生，不存第二份全库。闭环标签另存至监督样本 |
| `qacc[nv_robot], contact_mask[4], point[4,3], force[4,3], residual[6]` | m/s² 或 rad/s²、bool、世界 m、世界 N、基座广义 N 和 N·m | B 审计按需读 NPZ 或生成，附关节名、方向和处理版本，不常驻 GPU |
| manifest | schema、id、layout_hash、原 NPZ/record SHA256、配置和算法 hash、dt、P/轮序、模型及依赖资产 hash、Kp/Kd/gear、限位、center/scale、TCP、负载假设、缓存校验和 | 独立 JSON，A/B 缓存分键。模型签名用稳定的机器人参数，排除临时 XML 路径 |

首版 **A 可单独上线**。离线只读元数据清单，分批 8 条，2 个 CPU worker 起步，复用每进程 MjModel。原函数作金标准，复用相同支撑轮与偏移计算并增加诊断输出。按 5,043,337 帧计，新增 78 B/帧，约 375 MiB/设备，不含扩容和对齐。按本轮小样本速度串行约 15 分钟，属估算。原生成记录 `timing.dynamics_s` 中位 0.61 s/条，P95 1.25 s/条，含现有解析筛查，未测新增 QP。用 20 条实测每千帧耗时、峰值 RSS、缓存命中再开全量。

```text
annotate(ref, compiled_spec, version) -> Sidecar
prepare(ref, sidecar) -> validate hash, length, finite, joint order, DT, cap
publish(tmp_dir, key) -> fsync + atomic rename, then write ready index
admit_ready(ids) -> CPU and GPU reserve, copy same slices, commit used and ids
retire(id) -> exclude new sampling -> drain -> compact both -> remap handles
```

在线在生成完成后独立排队标注，原生成索引只表示几何审核，训练消费者另外要求 ready。缺文件或哈希不符重算，绝不静默补零。先验表增长、重排和回收在现有同步点一起做，校验 CPU/GPU 的 id、offset、length、事件和抽帧 hash。失败不发布新 used。`dynamic_curriculum.reclaim` 保留原 Lane/Replay 排空机制，第 9 节接触缓存不存可复用 slot。离线监督行按不可变 ID+hash 寻址。重启按活动清单验证，旧清单和实验保持只读。

### 6.3 B 的研究边界和后续对照规格

**[可选，非首轮依赖]** 若 A 已稳定且误差按加速度或负载呈系统性偏差，再启用 B。先重用现有数组做筛选和符号核对。仓库的 [ground_wbc](../src/supermimic/sugarv2/ground_wbc.py)、[prior_wbc](../src/supermimic/sugarv2/prior_wbc.py) 有 bias/32 近似。[Go2w + Piper](GO2W_PIPER_MOTION_GENERATION.md) 可参考轮轴、接触和 FK 验证，轮径为 86 mm，载荷与 M1 不同。当前仓库未找到能直接替代此链的 Pinocchio 或 M1 完整约束 QP。保留 MuJoCo 作为基准，避免引入第二套模型。

1. 从 [合成器](../tools/ball_collection/synthesis.py) 和 [差分代码](../tools/ball_collection/trajectories.py#L42) 读世界系 $\omega=\mathrm{vee}(\mathrm{skew}(\dot R R^T))$。MuJoCo free joint 位姿 xyz+wxyz，速度 $[v_W,R^T\omega_W]$，加速度 $[a_W,R^T\alpha_W]$。用 `mj_differentiatePos` 校验，轮用规划 wheel_qd，禁对四元数分量直接二阶差分。Pinocchio free-flyer 若以后引入用 xyz+xyzw、局部线角速度，局部线速度导数 $R^Ta_W-\omega_B\times v_B$。位置、参考点与坐标统一后再对照 RNEA，不能只换四元数。
2. 50 Hz 关节速度中心差分，端点二阶单边，另用同相位内 7 帧三阶 Savitzky–Golay 导数对照，不跨接触、附着或释放。固定集逐帧最大绝对腿/臂加速度的 P95 约 25.12/2.71 rad/s²，峰值 32.43/10.25。若平滑前后力矩差超过该关节监督尺度的 25%，标低置信，保留原始值供查因。
3. 复用 [plan_wheel_rates](../tools/ball_collection/contact_planner.py#L25) 的世界轴、接触点、滚动和横滑残差。核对训练几何，点 Jacobian 在轮体上取，含自转列。接触点材料速度 $J_p v$ 分别投影到竖直、轴水平投影和滚动方向。滚动时轮心可以移动，接触点速度近零。禁止把轮心固定或将轮速贡献再加一次。摆轮力为零，切换前后两帧不作高置信标签。
4. 在机器人 DOF 上 $b=M a+h-Q_{passive}+J_{tcp}^T W_{load}$。用 `mj_mulM` 与 bias 作含 armature 的对照，避免重复；静态 50 g 球的向上支撑需求约 0.491 N。仅在名义携带且评估了负载可信度时加入 $[m(a_{ball}-g),I\alpha+\omega\times I\omega]$，力矩参考点不同须平移。若球已并入刚体惯量不再加。运输掉球后不能继续声称实测附着，切换段回退 A。
5. 可选小规模 OSQP。$G=J_c^T$，$e=b_b-G_bF$，$\tau=b_j-G_jF$。最小化 $\|[e_F/(mg),e_M/(mg\,l)]\|^2+10^{-4}\|F/(mg)\|^2+10^{-3}\|(F-F_{prev})/(mg)\|^2$，初始 $l=0.4$ m。新接触从零热启动，离地立即清零。约束 $F_z\ge0,\ |F_{roll}|+|F_{lat}|\le0.6F_z$，关节总请求在 actuator 与 joint 交集内，另验 $q^{ref}+(\tau+K_d v^{ref})/K_p$ 的位置界和轮速等效请求 $\omega^{ref}+\tau_w/K_v$ 的 ±9 可达性。0.6 为保守标注假设，当前 XML 胎面与地面滑动摩擦参数均 1。轮与爪只做可行性诊断。
6. 用已有筛查的 0.1 N、0.1 N·m 作为 B 的初始残差报告界，任何求解失败、未通过、量纲不符或严重滑移帧回退 A 并标记。有效帧先算 $T_B=\tau_P+K_d v_P^{ref}$，沿 A 的相同偏移、锚点、最终命令界转换后对照，报告截断率、连续段长度、B 覆盖率和回退占比。切换区用 A，邻接有效段首尾各两帧以 1/3、2/3 权重过渡。混合结果明确称 B+A 回退，不宣称完整 B 全程可行。

## 7. 监督预训练

### 7.1 从哪个分布采集

| 来源 | 能提供 | 使用决定 |
|---|---|---|
| 名义参考帧 | q、v、规划接触、FK 和 A 表。缺少历史执行、实际球速、指力、失败后的 gate | 做标注单测与尺度统计。不可将 Attached 填成 CONTACT，不造虚假的完整网络输入 |
| 标定先验纯物理回放 | 有实际观测和历史，近起点覆盖好，完整出生导航偏差大 | 保留失败与失配作为压力测试，不能把偏离时的开环命令当成恢复专家 |
| **组合反馈物理回放** | 有真实到位、等待、抓取、滑落分布，名义分解已知 | **主训练集**。监督时查询同一帧的反馈基准，保留失败样本做 WM，不能将掉球恢复动作凭空标成成功示范 |

[决策] 按布局 hash 分组、球数分层、固定拆分种子 20261212。1,000 条中按组近似 90% 学习、10% 内部验证，同布局和其扰动不可跨集。先做每类 20 条小样本以及 8 条过拟合，再上全库。每条至少 1 个完整出生、1 个抓取前 25–150 帧均匀 RSI，另抽 25% 完整场景用原训练扰动。无辅助、无探索，运行至首球终止或切换，单次上限按参考长度加各等待预算计算，超限记为截尾。后续球若没有真实起点就标暂无覆盖。

```text
obs_t = condition(s_t, last23, ref, f, gate) + prior_features(k)
base_t = nominal(s_t, ref, f, gate)          # 几何反馈只在这里加一次
teacher = project(base_t, zeros23, A[k])   # 监督来源
s_next, events = lane.step(teacher.motor23)
save(pre_state, last23, id, f, k, gate, base23, A18, valid, flags,
     teacher.exec41, teacher.motor23, s_next, events, done, switch, seed)
```

`s_t` 必须在 step 前复制，使用真实 TCP、aperture、接触和球速度。按场景分片，状态 FP32，gate、帧和 id 保持整数或字符串，存 label version、phase、是否 RSI/辅助、split 和归一化 hash。训练可从冻结清单重建特征并抽查等价。采集时夹爪标签是单指目标。预训练策略回放必须切断查表通路，保留 A 仅作离线评估。若出现闭环分布偏移，只追加一次在策略访问状态查询组合控制器的重标注，按场景重放验收，禁止给未来信息。

### 7.2 损失与优化

[决策] 动作按腿、轮、臂、爪四组等权平均。因为固定反馈已在外层，当前专家运动标签就是基准 b，运动残差监督为零，**不能把它说成学会了导航**。零初始化使这一项主要防漂移。Torque Head 必须独立输出非零完整补偿。用裁剪前输出算监督，另报裁剪后物理误差，避免撞界后 MSE 梯度也消失。

$$
L_a=\tfrac14\sum_g \mathrm{mean}_{g}\left[((b+r-a^{lab})/S_a)^2\right],\qquad
L_T=\tfrac12\sum_{g\in\{leg,arm\}}
\frac{\sum_{ij\in g}m_{ij}[(T_{ij}-T^{lab}_{ij})/s_j]^2}{\max(1,\sum_{ij\in g}m_{ij})}.
$$

* $a^{lab}=b$，$T^{lab}=T_A^{pre}$。$s_j=\max(P_{95}(|T^{lab}_j|),s_{min})$ 只用训练集，腿下限 2 N·m，臂 0.10 N·m。统计值随 checkpoint 冻结。$m$ 为有效位乘切换权重，支撑切换 ±2 帧为 0.5，其余 1。普通偏移限幅本身是有效标签，保留并计数。非有限、支撑全空、索引错误或超出 $0.22K_p+10^{-4}$ 的 A 标签隔离，把错误记录到 manifest；禁止对 NaN 直接乘零。全组无有效值跳过该组。
* 预训练 $L=L_a+L_T$。AdamW，lr 3e−4，betas (0.9,0.999)，weight_decay 1e−4，batch 4096，可分 4×1024，范数限 1，FP32。采样按接近、闭爪及等待、抬升、抓后各 25%，组内均衡球数，空桶重新分配且报警。训练集内包括支撑切换，WM 另保留掉球负例。
* 每 epoch 验证，每 2 epoch 或验证明显改善时做确定性物理评估，最多 20 epoch，连续 4 次物理评估无提升早停。按 Gate 3 物理表现保存 best。先用 8 条做过拟合检查，若非零前馈学不到，检查取表帧、支撑位、尺度与标签泄漏。可在测试时随机改写 A 表的 T 列，策略输出必须不变。
* RL 全撤监督存在早期遗忘风险，全局固定强监督会把偏离状态拉回错误标签，按时间衰减无法适应不同接触覆盖。选**固定弱权重 + 邻域掩码**。每次 Actor 更新附加独立 1,024 条真实起点条件，位置 XY 误差 ≤0.15 m、航向 ≤0.2 rad、TCP 跟踪误差 ≤0.08 m、未掉球、标签有效才纳入。`loss = -mean(imagined_return) + 0.05*(La+LT)`，不随时间变化。0.05 为小规模起点，记录两项未裁剪梯度范数；若监督主导或几乎为零，单独校准一次并重跑全部对照，不加在线调权机制。查表版仅保留 $L_a$，冻结头不计算其梯度。

## 8. 物理执行接口

### 8.1 实际限制

[实测] 编译了历史两份 XML 与当前训练场景。24 路都是单位 gear、无激活动态，`actuator_ctrllimited=false`，即便 ctrlrange 数组有数值也未启用。软件仍裁到关节范围和轮速界。训练 XML 启用下表 actuator force 限制，22 个旋转关节还有同值 joint actuator force 限制。对旧 XML 另读各自限制，禁止跨版本硬编码。

| 物理槽 | gain / biasprm 前三项 | actuator 力界 | 附加说明 |
|---|---|---|---|
| 0:12 腿 | 250 / [0,−250,−9] | ±180 N·m | 12 个位置伺服 |
| 12:16 轮 | 0.5 / [0,0,−0.5] | ±28.68 N·m | $0.5(\omega_d-\omega)$ |
| 16:22 臂 | 32 / [0,−32,−1] | ±100 N·m | J2 [0,3.14]，J3 [−2.9671,0] rad |
| 22:24 指 | 850 / [0,−850,−4] | ±15 N | 两路滑指，各有被动阻尼 0.4 和 armature 0.0005 |

[源码] `unisim/backend/mujoco/tensor_io.py:343 write_control` 严格要求同设备、连续、有限 FP32 `[num_envs,num_actuators]`。只写 ctrl，再由 step(nsteps=4) 执行。当前没有逐环境传入五元组的接口。一般标量传动 $l=gq,\dot l=g\dot q$，广义力来自传动矩阵转置乘 actuator force，再受关节聚合力界约束。固定 gain G 下改控制量 $\Delta u$ 只在未限幅时贡献 $gG\Delta u$。本版启动断言 joint transmission、无动态、线性 gain/bias、gear=1、每关节一对一，变化即拒绝此适配器。参见 [MuJoCo actuation](https://mujoco.readthedocs.io/en/stable/computation/index.html#actuation-model)、[MJCF 限制与执行器](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator)。

### 8.2 执行路径取舍

| 路径 | 数学及限幅 | 工程代价和兼容性 |
|---|---|---|
| A 额外 motor | PD 先饱和再加力与总和饱和不同。要配置合计 joint 限制并重审单路限制 | 新 MJCF 变 42 路，旧单 actuator 查找会失败。可批量，接近独立 FF 接口，保留旧模型回放 |
| B 显式 PD 加 FF 后发 torque | 每个 5 ms 重新读 q/v，统一限幅。若改显式积分，隐式阻尼导数可能改变 | 改 MJCF 与原生子步代码。Python 每步回传四次代价高。适合作未来 MIT 控制对拍，旧模型隔离 |
| C `qfrc_applied` | 外加广义力不经过原 actuator 和 joint actuator 的合计限幅。需逐子步扣剩余力矩，清除持久状态 | 后端有 applied 绑定，packed ctrl 未提供这一附加字段。场景可不改，需自定义批量同步及 reset，限诊断 |
| **D 折算位置** | 先合再限，保留原伺服、每子步状态反馈和求解器。受等效目标可达区间约束 | 不改 MJCF，仍一次批量写入，历史回放不变。独立保存 T，未来 MIT 发拆开的命令，需重做驱动器对拍 |

### 8.3 唯一执行契约 [决策]

```python
# 输入 pre: b23 是未加学习残差的几何基准，含轮/J1反馈与爪预压
# map_control 是采集 / 想象 / 评估共享的纯 Torch 函数
z_a, z_T = actor(*features)
r = Sa * tanh(z_a + noise_a)
T = table_T if fixed else B * tanh(z_T + noise_T)
a_req = b23 + r
u_P = clamp(a_req[P] + T/kp, low[P], high[P])
q_d = clamp(a_req[P], low[P], high[P])
T_exec = where(both_in_bounds, T, kp * (u_P - q_d))
a_exec = scatter_position_and_limit_wheel_jaw(q_d, a_req[W], a_req[22])
exec41 = cat(a_exec, T_exec)                   # SI，分解后的物理命令
motor23 = normalize(pack(u_P, a_exec[W], a_exec[22]))
return Exec(exec41, motor23, clip_flags)
```

上面 both_in_bounds 表示逐关节位置请求和合成请求都在界内，P、W 表示末轴 gather，pack 按第 5 节交错重排。采用先求总和再投影的顺序，$T_{exec}$ 仅在总目标或分解位置越界时调整，投影只会减小绝对幅度。严格在界内直接保留 T，避免 FP32 相减抵消小力矩。轮裁 ±9，爪裁 [0,.05]，后者归一为 $g/.025-1$。位置和轮用冻结 c,s 归一。`motor23` 是 Lane、last、交互判定、奖励和 WM 内层的执行值。模型适配器从 exec41 复算 motor23 与缓存逐元素对拍，统一同一 FP32 合成顺序。Lane 按原解码再裁，若实际受二次裁剪改变超 2e−6 就停止检查。

逻辑 22 到物理槽实测映射为 `[0,1,2,12,3,4,5,13,6,7,8,14,9,10,11,15,16,17,18,19,20,21]`，启动按名字生成并校验。监测 actuator force 要按物理槽读取，广义量按 dofadr 取。前馈不是末子步 actuator_force。实测子步扭矩只采少量克隆环境，避免在 2048 路主循环逐步拉回。reset 清该行 last、控制工作区、门控、噪声、临时 T/标志，第一步完整重写所有 ctrl，不碰其他行。D 不使用外力缓冲，诊断若用 C 还须清对应 applied 行。

## 9. WM、Replay 和 SuperMimic

### 9.1 让两个头都作用于预测

[决策] `wm(bank, state79, exec41) -> next79`，前置无参数层 $U(a,T)=N(\mathrm{pack}(q_d+T/K_p,\omega_d,g_d))$，输入是第 8 节已投影分解。`SingleBallWorldModel` 内层接收 U。校验不同 T 同 q 必须改变 U，等效抵消对必须得到同一 U。保留双头原始数据能审计、蒸馏及升级，固定合成避免模型从两套共线输入学到虚假因果。若将来改变增益、执行器状态、独立限位或子步执行，则此等价失效，切换 schema，另加动态参数与执行状态。

* 仅给未合成的 a23 会丢 T。仅给子步 0 或末子步扭矩也无法恢复接下来 4 次 PD 演化。给定状态已有 q/v，增益固定，再喂一次瞬时 PD 是冗余特征，动态增益时另议。物理端 24 路爪命令对称，因此这里的 23D 执行表示足够描述输入，79D 状态仍有第 3 节的部分可观测限制。
* Replay `action[23]` 与 `last[23]` 保留原执行含义，新增 `exec41[41]` FP32，约 61.5 MiB/192×2048。`windows` 返回分解和缓存执行值，`starts` 仍取 state,last,clip,frame,gate。`model_update / predict_model / rollout_model / validate_model` 统一改调用。物理录制保留 raw logits、tanh、b、r、T、投影和裁剪标记，非全部常驻 GPU。记录的 exec41 不得用原始 logits 替代。
* previous action 只用有效 motor23，等效控制对不能凭历史分解让策略走向两种动作。Critic 新增 46D，真实 GAE、想象 GAE、目标切换 bootstrap 和 CPU 快照都使用相同 398D。旧 `features_at`、`torch.cat(condition)` 和 trace 的四元组解包逐处修改。
* `imagine_rollout` 从当前预测状态重算固定反馈，不回放真实未来动作。`actor → project → exec41 → U → dynamics → reward / V` 不 detach，冻结 WM、Critic 参数，保留其输入梯度。只把更新 Critic 的副本 detach。奖励、`assist_control / interaction` 永远拿 motor23 的末位爪，禁止直接传 exec41。换球仍截断旧目标的模型段，框底支撑和全场留篮由物理端判定。

未饱和时，同一关节归一化执行 $U_j$ 对物理两头导数为 $1/s_j^{motor}$ 与 $1/(K_{p,j}s_j^{motor})$。若比较 logits，还要乘各自输出尺度和 $1-\tanh^2 z$。在投影区硬裁导致梯度消失，记录各组 pre-tanh 饱和、总命令裁剪、力饱和三种不同指标。初始仍按完整批次全局 norm 1，再逐元素 0.1，分头记录裁剪前后梯度。禁用直通估计绕过物理界。

### 9.2 接触覆盖和训练起点

**[历史]** #357 自身评测无正例。跨策略近抓标定探针 1,245 个真实双指终点，一步 1,026 命中，8/32 步均为零。#513 自身随机组 32 步 76/380。相邻终点相关，原结果不能说明新策略自己的召回率。

**[决策]** WM 形状可以复用，但正式对照从零初始化，保留表示、积分、损失和优化器结构。#357 仅作冻结负对照，#513 的动作尺度需转换后才能作历史对照。禁止直接加载旧优化器、Critic 或 Replay。WM 先用组合回放与小扰动预热 64 个学习周期，每 16 周期验证，最多 128 周期。Actor 全程锁定。Critic 在真实无辅助轨迹上先拟合 5 轮真实 GAE，并在 WM 通过后做冻结 Actor 的 imagined GAE 适配 5 轮。检查预测值与独立真实折扣回报的排序和尺度，禁止未初始化 V 直接给 Actor 梯度。

* 保留 192 帧主环，另设 **4,096 个最长 32 步的真实窗口**，以首次双指、持续接触/上提、滑脱、近接触未成各 1/4 做分桶 FIFO。窗口拷贝 state0、exec41 序列、next79、有效 mask、不可变 ID 和事件类型，只用于 WM，不持 Bank 槽，不参与 Actor starts。按 120×4×32×4096 约 60 MiB 加元数据。验证行和独立布局禁止写入。每个 WM batch 50% 主环、50% 专项，正例桶空则补采，不能全用负例代替。
* 跨块维护待补齐片段，不跨 reset / switch，终止转移可计，换球转移无效。Actor 起点 50% 均匀，50% 从主环有接触或 TCP 距球 <8 cm 的有效训练行中抽。环绕后重建候选索引。没有近样本先暂停 Actor。恢复 checkpoint 后清空时序缓冲，重新填充、重新通过 WM 验收。
* 真实与想象保持原 `regularize`，$0.03\,\mathrm{mean}(U^2)+0.25\,\mathrm{mean}((U-U_{prev})^2)$，不将 41 维放入分母，不重复惩罚静载。辅助监督属于 Actor 目标，不更改环境奖励。额外记录 $C=1-\|x+y\|_1/(\|x\|_1+\|y\|_1+\epsilon)$，$x=K_p r_P,\ y=T-T_A^{pre}$。仅在分母超过 1 N·m、未投影帧统计，避免把基础静载当抵消。

### 9.3 干预验证

从留出物理轨迹每种相位至少 20 个布局、每布局 5 个状态，覆盖四轮、对角支撑/摆轮、下蹲、首次触球、持续持球和抬升。保存完整物理快照（含 warmstart、球自旋、约束与计数）而非只用 79D 重置。若批量后端无法恢复求解器状态，从同一出生重放到分支点，先验证无扰动回放一致。

1. 对 P 每个关节做中心差分，腿 ±0.004 rad 对应 ±1 N·m，臂 ±0.005 rad 对应 ±0.16 N·m。分别只改 q、只改 T、同方向等效、反向精确抵消。轮 ±0.2 rad/s、爪 ±0.5 mm 为独立检查。只扰动首周期，后续给同一已记录的绝对控制序列；另做持续扰动作为压力测试。
2. 从同一状态在 MuJoCo 与冻结 WM 上开环跑 1/4/8/16/32 步。报告根 XYZ/角、关节 q/v、轮速、TCP、夹爪、球高及相对速度 RMSE，双指 TP/FP/FN/TN、precision/recall、首次出现和脱离时间误差。按相位、扰动和饱和单列。无分母记 NA，不能填零或当通过。
3. 未饱和时比较 $[y(+h)-y(-h)]/(2h)$ 与 WM 自动微分 JVP。用模型损失分组尺度标准化连续响应，报余弦、主要通道符号一致率、增益比。物理响应小于重复回放噪声 5 倍或归一化范数 <1e−4 的行计入无信号率，不能默删。硬接触切换不要求点导数，核对接触概率和事件变化方向。另关掉先验 loss、动作正则和 bootstrap，单测通过 WM 状态奖励回传两头梯度。

## 10. 文献与开源实现核查

**[文献] 最接近的是 HFPLP。** 已有直接联合输出关节目标和前馈的实机研究。这里的研究问题是近似动力学监督、运动残差和同一执行语义下的短时模型梯度能否改善 M1。不能仅凭双输出主张创新。下表依据方法、公式、实验或附录。未查证的频率与源码明确留空，不由其他平台推算。

| 研究与核查位置 | 实际输出、力矩来源、训练 | 实验和可以借鉴的边界 |
|---|---|---|
| [Disturbance-Aware Adaptive Compensation in Hybrid Force-Position Locomotion Policy](https://arxiv.org/pdf/2506.00472)，式 5、6、9，训练和 Fig. 2、6–10 | HFPLP 24D 联合预测 12 个位置目标与 12 个 FF，$\tau=T+20(q_d-q)-0.5v$。第一阶段 PPO，加 −0.2 位置误差平方。冻结后另训 DAAC 追加扰动补偿。未见名义逆动力学力矩标签预训练 | Go2 实机负载、扰动、不同 Kp，比较 DreamWaQ、微调、去扰动观测器等，完整系统效果还包含 DAAC。原文未核实策略频率及驱动报文。直接支持联合动作空间，未证明 M1 能改善运输 |
| [RAMBO](https://arxiv.org/pdf/2504.06662)，式 10、14、15、§V | 两头是 6D 基座加速度修正和 12D 关节位置修正。QP 反力映射与重力项加位置、速度 PD。PPO，未监督直接 T | Go2 实机 100 Hz，训练 qpth，实机 OSQP。对比无 WBC 残差、仅基座、仅关节、纯 WBC。可借鉴逐头消融 |
| [Residual MPC](https://arxiv.org/pdf/2510.12717)，式 20–25、Fig. 6、14 | MPC 首步 RNEA + 位置速度 PD。10D 腿部策略。最终选关节动作转 PD 力矩再乘 λ 与 MPC 相加。试过直接残差力矩，未用力矩标签联合监督 | MIT Humanoid 训练与部署均 100 Hz。两种位置动作接近，直接力矩探索较差，动作尺度和正则可能混杂。支持分组控制尺度 |
| [HybridMimic](https://arxiv.org/pdf/2603.06775)，式 7–14、表 IV–V | PPO 输出关节命令、参考力矩、接触权和质心速度命令，质心控制器算最终 FF，叠加 PD。GRF 等一致性奖励，参考力矩并非直接发给电机的 FF | Booster T1，策略 50 Hz，控制器仿真 500 Hz、实机 350 Hz。比较 BeyondMimic、固定接触、再去掉参考力矩代价。提醒接触时序本身有不确定性 |
| [Learning Torque Control for Quadrupedal Locomotion](https://arxiv.org/pdf/2203.05194)，§II–III、Fig. 4 | A1 直接输出 12D 关节力矩，尺度 10，裁至 ±33 N·m，无名义力矩，无位置头，无力矩示教 | 实机 200 Hz，对照位置策略 50 Hz、低层 PD 200 Hz，对比跟踪与扰动。不能由此把 M1 的 50 Hz 指令改成恒力矩 |
| [Dynamics Aware Quadrupedal Locomotion via Intrinsic Dynamics Head](https://arxiv.org/pdf/2605.01227)，Fig. 2、ID Head 和实机实验 | 策略控制位置，附加网络用实际施加力矩监督，用预测误差设计动力学奖励。该预测不直接充当前馈 | 实机策略 50 Hz，比较启用辅助头的效率和跟踪。监督的是已执行扭矩，和本设计去除 PD 的标签不同 |
| [DKWBC](https://arxiv.org/html/2611.09605v1)，式 4–6、Direct torque actions | 在线计算惯性、科氏、重力与 PD 跟踪，策略以 50 Hz 输出平衡残余力矩，尺度为关节力矩上限的 25% | 可参考上一动作的合成语义。这里选择保留轮速伺服且不在策略环运行逆动力学 |
| [Residual Reinforcement Learning for Robot Control](https://arxiv.org/pdf/1812.03201)，式 5、算法 1、§IV–V | 手工反馈与 TD3 动作相加。仿真笛卡尔位置控制，Sawyer 实机关节空间阻抗。没有独立 T 标签 | 装配任务对比纯 RL、手工控制和场景变化。未核实频率，不外推到轮腿。支持保留简单可用反馈 |
| [Learning Task-Specific Dynamics to Improve Whole-Body Control](https://arxiv.org/pdf/1803.01978)，式 8–9 | 利用上一轮任务空间反馈更新前馈加速度，再交给 WBC。通过基函数与 GPR 泛化 | 蹲起实验区分补偿前后误差，0.25/0.5 Hz 是运动频率。借鉴先验近似与闭环检验 |
| [DAPG](https://arxiv.org/pdf/1709.10087)，式 5 及后续增强梯度 | 仿真灵巧手位置执行器，BC 预训练，后续策略梯度保留衰减的示范项 | 比较 BC、RL 和加入示范。支持预训练后保留约束，不证明本报告的弱先验系数最优 |
| [SuperMimic](https://arxiv.org/pdf/2610.28480)，§3、§4.3、附录 Action | G1 $q_{sp}=q_0+\alpha a$，低增益伺服作为力矩代理。冻结可微 WM 作 BPTT，比较时域和 Critic。无独立 FF 监督 | 50 Hz、物理 4×5 ms。人形运动跟踪的结果支持学习器结构，不能直接确定抓球需要 32 步 |

**源码对账**

* [RAMBO 四足环境，6f6c87c](https://github.com/catachiii/rambo/blob/6f6c87c614255a5ada063da40206a2fa67054cb6/source/isaaclab_tasks/isaaclab_tasks/direct/rambo_quadruped/qp_env.py#L731) 将前六维送至期望加速度，后续修正关节位置，`get_grf` 后做负 Jacobian 转置映射，另有重力、限幅、滤波，分别设置 position、velocity、effort。dt=.002、decimation=5。与论文的模型前馈分工一致。
* [第三方 HFPLP 移植配置，4fa0b21](https://github.com/qianbufan/HFPLP/blob/4fa0b211ea716b161b3bb0180ad6e7f4d98f0f90/source/himloco_lab/himloco_lab/tasks/locomotion/robots/sh/velocity_env_cfg.py#L304) 和 [MuJoCo 执行](https://github.com/qianbufan/HFPLP/blob/4fa0b211ea716b161b3bb0180ad6e7f4d98f0f90/deploy/deploy_sim2sim/sim2sim.py#L871) 显示 SH 上位置和 effort 分开，50/200 Hz，最后合力限幅。该版本没有 DAAC。配置实际 effort scale=3、分组界 ±30/60，与该项目说明里 12.5 的口径有差异。不能把这份代码的频率、尺度当原作者 Go2 参数。
* [SuperMimic 官方学习器，5fb9229](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py#L105) 确认 actor rollout、term_prob、价值 bootstrap、GAE 和梯度裁剪。其物体接触没有本项目的 gate 语义。其余论文未完成原作者实现逐行核验，表内仅按原文陈述。没有确认与本项目从近似标注、两头监督到 WM 后训练完全同构的公开工作。

## 11. 最小研究对照与备选

**[决策] 第一版的最低交付目标是用近似前馈查表恢复抓球。** 如果近似先验帮助显著且查表优于预测，后续保留查表作为特权 Teacher。Student 将来仍可学习导出的完整命令。首轮只为 A、统一执行层和一套双头网络开发。另设开关控制来源与梯度，不另建三套系统。

| 对照 | 前馈来源 | 可训练部分 | 回答的问题 |
|---|---|---|---|
| C0 / C1 | 无 / A | 全冻结，运动残差零 | 相同反馈、预压、时钟下，标定是否有用 |
| C2，后置可选 | 有效处 B，其他 A | 同 C1 | 有效动力学区域是否值得进一步建模。无须为 C2 延误 D |
| D | 学习完整 T | 只监督，物理验收时冻结 | 独立预测能否重现 C1 |
| E0 | 固定 A | 仅运动头 | 学习前馈有没有超过廉价的固定模型 |
| E1 | 预训练 T | 仅运动头，T 保持预训练输出 | 分离查表替换误差和 RL 更新力矩的影响 |
| E2 | 预训练 T | 两头联合 | 与 E1 同起点，直接测开放 T 梯度的增益 |
| E3，按需 | 预训练 T | 只更新 T，运动头冻结 | 若 E2 有差异，辨别是否需要两头协同 |
| E4，按需 | 零 | 仅运动头，纯位置 | 以相同配置预算检验纯位置能补回多少，C0 已是零学习对照 |

短跑优先 E0/E1/E2。三组都冻结共享主干与 Encoder，仅更新指定输出层，保证冻结的头不会随共享特征漂移。对同一批输入做冻结输出逐位相同测试。E3 与 E4 仅在前三组稳定、需要解释结果时运行。E4 另报位置范围是否覆盖 A，若用 ±0.10 rad 无法表达 ±0.22 rad，就不能宣称结构优越；补充匹配权限对照时将位置可用幅度设为 $S_a+B/K_p$，按物理增量匹配噪声。其余组不变。开放共享主干属于后续单独对照。

## 12. 逐模块工单

下表中 `s/` 指 `src/supermimic/sugarv2/`，新增文件均为计划。数学定义、伪代码、配置和测试以右列对应章节为准。每项只在相应的 Gate 通过后扩大预算。

| 模块与依赖 | 相关源码和明确交付 | 输入 → 输出，必测风险及验收 |
|---|---|---|
| A 标注，先做 | 新 `s/dynamic_priors.py`、`scripts/annotate_m1_dynamics.py`。复用 `ball_teacher.reference_motor_targets`。扩 `dynamic_reference.Reference / MotionBank.add, compact`、`dynamic_curriculum.reclaim` 和 `dynamic_train` 的 WorkerPool 消费端 | §4、6。原帧+模型+动作定义 → Sidecar。新 `tests/test_m1_dynamics_labels.py` 测每关节、旧包络、缓存失效、异常、不同长度和乱序。回收前后按 ID 抽 100 帧逐位一致。B 以后才接 `tools/ball_collection/dynamics.py` |
| B Actor，依赖 A 的字段定义 | 新 `s/dynamic_dual_head.py`，保留原 `CommandTeacher`。扩 `dynamic_control` 配置、`dynamic_reference.condition` 版本入口和 `dynamic_train` actor/critic 工厂 | §5。条件 → 两组 logits。新 `tests/test_m1_dual_actor.py` 测 shape、同帧特征、无力矩泄漏、独立冻结、CPU/CUDA 前向和梯度。替换旧的 `actor.actor.net[-1]` 梯度探针，老的 jaw 单行迁移仅限旧网络 |
| C 执行，依赖 A，先无网络 | 新 `s/dynamic_execution.py`，扩 `dynamic_actions` 的场景断言、`dynamic_reference.interaction/get_future`、`dynamic_unilab`，复用 `interaction_unilab.Lane.apply_action` | §5、8。state/ref/gate 和输出 → Exec → motor23 → ctrl24。新 `tests/test_m1_ff_execution.py` 测 Gate 1、2、物理四子步、非零上一动作、冻结、尾帧、局部 reset、换球。不要改共享 Lane 的旧语义 |
| D WM 与 Replay，依赖 C | `s/dynamic_reference.SingleBallWorldModel` 外包适配层，`dynamic_learning.Replay/rollout_model/imagine_rollout/actor_update/validate_model`，`dynamic_train.collect/real_critic_data`，新 `scripts/probe_m1_dual_wm.py` | §9。exec41 → U → 预测。新 `tests/test_m1_dual_learning.py` 测零空间、反传、边界、过期引用、Replay 跨块不跨目标。实测干预通过 Gate 4 |
| E 预训练，依赖 A/B/C | 新 `s/dynamic_supervision.py`、`scripts/pretrain_m1_dual_teacher.py`，共用正式 Lane 和控制器 | §7。采集分片 → best_supervised.pt、norm.json、验证按相位指标。新 `tests/test_m1_dual_supervision.py` 测切分、权重掩码、全空分组、8 条过拟合和查表断路。Gate 3 |
| F 后训练，依赖 D/E | `s/dynamic_train.train/checkpoint/resolve_training_config/verify_mastery`、`dynamic_exploration`、`dynamic_learning.actor_update`，新 `configs/m1_supermimic_dual_head.yaml` | §11、13–15。监督权重+WM → E0–E2 checkpoint。测冻结参数、噪声 reset、探针、早停、resume 重预热。Gate 5/6 |
| G 验证，贯穿全程 | 新 `scripts/evaluate_m1_dual_teacher.py`，复用 `scripts/audit_m1_teacher_history.py`、`audit_m1_teacher_transfer.py`、`compare_m1_full_residual.py`。扩 `dynamic_policy_trace`、`dynamic_train.run_policy/diagnose_world_model` 和播放脚本 | §14–15。结果输出 JSON、逐场 NPZ、门槛判定及失败首帧。新 `tests/test_m1_dual_regression.py` 测版本拒载、头尾动作、CPU/GPU、资源、旧播放和具名指标。防止把累计触球计作连续持球 |

## 13. 配置、接口、存档

**[设计示例，尚未实现]** 从 `configs/m1_supermimic_full_residual.yaml` 复制完整原配置到新文件，按下列键深合并，保留原 reward、task 的其他字段和 50 Hz。新增 dataclass、反序列化与校验，禁止未识别字段静默丢失。代码中用不同常量 `ACTION_DIM=23, TORQUE_DIM=18, EXEC_DIM=41, MOTOR_DIM=23, CTRL_DIM=24`，不全局替换 `ACTIONS`。

```yaml
action:
  mode: dual_head_total_ff_v1
  leg_residual_scale_rad: 0.10
  arm_residual_scale_rad: 0.10
  wheel_residual_scale_rad_s: 1.5
  jaw_mode: reference_residual
  jaw_residual_scale_m: 0.005
task:
  lift_cap_offset_frames: 12
  preserve_grasp_wait_wheel: true
  basket_wait_zero_translation: true
dynamics_prior:
  version: m1_bias_support_total_v1
  source: learned
  execution: equivalent_position_v1
  next_frame: true
  support_m: 0.009
  offset_limit_rad: 0.22
  jaw_preload_m: 0.005
  anchor_limit: 0.97
  torque_bound_factor: 1.2
  feedback: combined_v1
supervision:
  lr: 0.0003
  batch: 4096
  max_epochs: 20
  patience_evals: 4
  rl_prior_weight: 0.05
  split_seed: 20261212
world_model:
  horizon: 8
actor:
  horizon: 4
  learning_rate: 0.00002
  freeze_backbone: true
  update_action: true
  update_torque: true
exploration:
  mode: ar1
  rho: 0.95
  std: 0.0
  action_std: [0.015, 0.03, 0.015, 0.04]
  torque_std: 0.0
learning:
  warmup_cycles: 64
  replay_frames: 192
  contact_windows: 4096
  contact_fraction: 0.5
  validation_every: 5
motion_bank:
  dynamic_replacement: false
```

`source ∈ {none,table_a,learned}`，可选 B 另行版本化。`std` 只供旧模式，新模式构造显式 23/18 噪声向量，不得被旧 `std==0` 提前返回屏蔽。关闭辅助、online_workers=0、首轮固定清单。历史 v3 的 CLI 和默认配置不得变。新接口按批次 B，返回同设备张量。

```text
bank.command_frame(clip[B], f[B], gate[B,11]) -> k[B], masks
bank.dual_condition(state[B,79], last[B,23], clip, f, gate)
    -> obs[B,93], goal[B,4], command[B,3], future[B,252], prior_features[B,46]
actor(*condition) -> logits_a[B,23], logits_T[B,18]
nominal(bank, state, clip, f, gate) -> base_si[B,23], k[B]
map_control(base_si, logits_a, logits_T, noise, spec, table_override=None)
    -> Exec(exec41_si, motor23_norm, clip_flags)
wm(bank, state, exec41_si) -> state_next[B,79]
lane.step(motor23_norm) -> original transition tuple
```

`m1_dynamic_command_latent_aligned_v3` 和 legacy 由原工厂处理。新增 `m1_dynamic_dual_total_ff_v1`，校验 schema、动作及时间版本、模型签名、归一化、字段顺序、主干输入、WM adapter、头来源与冻结状态。新训练只能读取旧版的来源场景、动作定义和参考清单。仅同契约允许 resume。另设显式 `init_supervised`，只导入新 Actor 和尺度，重建优化器。存入 split/hash、git SHA、种子与 RNG、活动 ID 与 next_seed、课程状态、学习周期和 credit、Actor/WM/Critic 及优化器、历史最优分数、门槛和停止原因。重启不假装无缝恢复现场或旧 Replay。

## 14. 实验协议与实施顺序

### 14.1 场景、指标、资源

* 训练随机种子先 42，短跑通过后用 42、43、44 配对重训。在线生成从 3,100,001 起，记录实际接受序列。固定 20 和原随机 40 已反复查看，只作诊断集。新开发验证集从 4,100,001 起每球数取 10 条。最终盲测从 5,100,001 起每球数 25 条，另留 6,100,001 起的复验池。按种子升序取通过同一几何审核者，用 id、layout_hash、几何指纹排重。封存清单与哈希。锁定配置与权重后才开盲测，若据此调参则改用复验池。
* 相同 XML、频率、起点、场景顺序、步数上限和掉球规则。完整出生确定性评估为主，RSI、辅助、imagination 和历史八段分表。每场至物理终止或 `length + ball_count*(250+50+250+50) + 100` 步截尾，截尾保留在分母。只到持球两秒的短探针单列。
* 每个球数分别报每场首球、每个实际尝试目标、全场要求球数、整场全部留篮四种分母。跟踪报告共用帧和各自全程 RMSE、首抓起始事件中位 XY/yaw/TCP、轮心/轮速/接地滑移、姿态和臂角。任务报告任意/双指、连续 12 帧资格、抬升、连续 50/100/250 个 stable 帧、首次脱离、到框、合法释放、落底、连续稳定、撤离、换球、终止时留篮、失稳和超时。同时报条件持球率与无条件持球率。
* 抓后保存至少 1 s 失效前时序，两指实际位移/目标/法向力、接触点、球在工具系的位置速度、TCP 和腕姿、收臂与底盘加速度、命令和力饱和。前馈可能减小姿态误差和收臂冲击，无法保证夹持面几何和摩擦。落框仍为零时保留失败分支供单独运输审查。
* 配对结果同时报告得失场景 ID、按球数分层的场景 bootstrap 95% 区间（固定种子 7001，10,000 次，整场重采，训练种子单列）、失稳和时长分布。20 场差一例即 5 个百分点，工程放行线不代表统计显著。
* 性能对拍在同机、同线程、固定库、无后台生成、相同 H 和 batch 比较 v3 与新版本。先 32 CPU、128 CUDA，后 2048×24，预热 2 块，测 5 块中位和 P95。记标注帧/s、Bank 增长峰值、CPU RSS、GPU allocated/reserved、Actor 推理、物理采集、H2D、WM、BPTT、完整墙钟。历史 #357 的 GPU 峰值记录 5,042 MiB。新路径建议 reserved <10 GiB，主机可用 ≥2 GiB，纯采集吞吐不低于同预算对照的 80%。超限先减 microbatch 保持有效 batch。

### 14.2 A–E 阶段执行

| 阶段 | 试验 | 输出与下一步 |
|---|---|---|
| A 历史回归 | 旧原网、prior_only、raw_only，复用 `reference_split`、中心/尺度、seed 42 及评估 +1000，开关辅助 | 和原 JSON 按 ID 对比。抓起、最终落框、严格稳定分开。失败先核实 XML、数据版本、权重和任务条件 |
| B 工程等效 | A 标签、合成位置、独立常数力项，逐关节正负和饱和、4 子步、10 周期 | Gate 1。查表模式不依赖新网络 |
| C 当前任务 | C0、C1 从固定和旧随机完整出生配对。只换 T，预压、J1、轮速、时钟相同。另跑 C1 原上限和冻结轮速消融 | Gate 2 后可并行准备监督和 WM 数据。C2 按需后置 |
| D 监督 | 同一 C1 采集，零 RL，禁用推理查表和探索。验证闭环及完整运输 | Gate 3。不达标先核对预测偏差和相位，保留 C1 |
| E 模型与短训 | 组合及 D 的真实数据，先 Gate 4，再 E0/E1/E2。三个分支从相同 WM、Critic 和主干快照开始 | Gate 5 后按 Gate 6 决定是否扩大预算。没有增益也记录结论 |

[现有命令] 使用 §6 环境，在仓库根目录生成独立诊断结果。供后续实现回归使用，不启动训练。

```bash
out=$(mktemp -d)
run=logs/m1_multiball/teacher_full_residual_dynamic_bank_240min
"$py" -B scripts/audit_m1_teacher_history.py --output "$out/history.json"
"$py" -B scripts/audit_m1_teacher_transfer.py --feedback-only --output "$out/fixed.json"
r="$run/eval_final.4Mudn8Jl"
"$py" -B scripts/audit_m1_teacher_transfer.py --feedback-only \
  --bank "$r/random_1" --bank "$r/random_2" --bank "$r/random_3" --bank "$r/random_4" \
  --output "$out/random.json"
export M1_BALL_TEST_DATASET="$PWD/data/m1_single_ball"
export M1_BALL_TEST_SCENE="$PWD/logs/m1_unilab_physics_benchmark/scene/scene.xml"
"$py" -B -m pytest -q tests/test_m1_dynamic_multiball.py \
  tests/test_m1_supermimic_alignment.py tests/test_m1_hierarchical_ball.py
```

## 15. Gate 放行、短训和停止条件

下列数值是**建议起始工程线**。旧控制器要求重现已知结果，学习策略允许少量场景波动。每次输出 `gate.json`，列样本量、阈值、实测、失败场景和首个分歧，不能因缺分母自动通过。

| Gate | 进入下一阶段的条件 | 不通过时 |
|---|---|---|
| 1 标签与执行 | 旧原网开关均 8/8 抓起，开辅助最终 8/8，关 0/8。A 拆合 FP32 命令最大绝对差 ≤2e−6。独立模型 FP64 同状态 force/qfrc 差 ≤1e−8，10 步状态分量差 ≤1e−7。FP32 首周期对拍腿臂力差 ≤1e−3 N·m、位置/速度分量差 ≤1e−4。人工正负饱和同界，reset 无残留 | 逐帧输出 q_ref、anchor、q_d、v、PD、T、合力、gear、两级饱和、ctrl、子步状态，先找第一处差异。不设完整逆动力学通过率 |
| 2 名义能力 | C1 固定双指/抬升/2 s 为 16/16/14，旧随机 33/31/24，按 ID 对拍，零失稳。开发集记录 C1 新基线 | 核对 k、等待、支撑、归一化和爪预压。若平台差异导致分叉，用同机原探针逐场并排 |
| 3 监督策略 | 关闭查表，动作与力矩方向检查见下。固定 ≥15 抬升且 ≥12 持 2 s，旧随机 ≥28 且 ≥21。开发集两项各至少 C1−4 场。首抓 XY/TCP 中位误差相对 C1 各增加 ≤2 cm，零新增跌倒 | 固定最多损失 1 次抬升和 2 次持球，旧随机各最多 3 次。即便离线误差小，闭环不合格也禁止联合 RL |
| 4 WM 可信 | 在独立场景 ≥20 条接触轨迹，≥200 正、≥200 负终点，另有 ≥20 次首触和脱离事件。1/4/8 步双指 recall ≥0.80/0.65/0.50，precision ≥0.75/0.65/0.60，4 步正例 TCP RMSE ≤2 cm、球高 ≤10 mm。1/4 步各相位未饱和连续响应余弦中位 ≥0.7、主要通道方向 ≥80%、增益中位比 0.5–2。等效动作和抵消测试通过，两头都有 WM 梯度 | 阈值参考旧单步约 82%、#513 八步约 63% 和 35 mm 判据。首触/脱离任一完全漏报、无信号或样本不足均先补采或修模型。16/32 步只记录，未经对应时域检验不扩 H |
| 5 短训保持能力 | best 与末次分别通过 Gate 3 的**任务部分**，开发集无辅助抬升和 2 s 相对其零更新起点下降均 ≤5 个百分点，无新增跌倒或持续饱和，Gate 4 复验通过 | 回滚至最近通过点，停 Actor。区分接触覆盖、模型梯度和头抵消，不能只看 best |
| 6 正式训练决策 | 3 个训练种子各自无明显退化，E2 对 E0、E1 在开发集至少 2 个种子同向改善。预先指定主指标为完整出生 5 s 持球率，平均至少 +5 个百分点，抬升与 2 s 均不得损失超过 5 个百分点 | 若 5 s 全零，报告截尾 5 s 持球时长和实际掉球位置，优先复盘运输，保留固定 A。配对区间含零时标记证据不足，扩大独立验证，不发布优越性结论 |

**Gate 3 关注补偿方向和实际效果。** 按关节记录有符号均值、绝对误差 P95、归一 RMSE、支撑切换前后时延。在有效且 $|T_A^{pre}|>0.2s_j$ 的样本上分别报腿、臂的同号比例与向量余弦，微小扭矩不做符号考核。先查系统性反号、轴序和重复速度项。四组运动归一 RMSE 0.05、腿和臂力矩归一 RMSE 0.10 为诊断参考线，偏高就做分组替换定位。只要没有系统性映射错误、安全问题或标签泄漏，且闭环任务门槛通过，就允许进入下一阶段，不要求逐帧精确拟合。若力矩头接近零、动作头承担了全部补偿，则判定分工失败。验证时用同一监督网络分别执行原输出、T 清零和 T 换回 A，检查 T 清零是否显著改变未饱和的有效命令和名义姿态。报告效果差异，不能仅凭力矩幅值非零宣称有用。

**短训预算。** WM 过线后，每组先 5 块（245,760 步），再到累计 20 块（983,040 步），最多 50 块（2,457,600 步）。每块 2048×24，记录学习 credit 和有效预测量。Actor lr=2e−5，β2=.95，WM/Critic lr=2e−4。首次更新前、更新后第 1、5、10 次及每 5 块做固定集检查。20、50 块同时做旧随机和开发集评估。比较相同模拟步数、实际更新次数和墙钟。消融共用初始真实数据，在线后分别按各自真实分布更新，另保留冻结 WM 的一步干预结果。

**探索。** 监督评估全关。短跑 AR(1) 沿原实现，腿/轮/臂/爪 tanh 前标准差 0.015/0.03/0.015/0.04，近零时约 0.0015 rad、0.045 rad/s、0.0015 rad、0.2 mm。E0–E2 主对照全程 T 噪声为零，确定性 BPTT 仍能更新 T。专项数据不足时在单独的 WM 采集分支使用配对 T 扰动。只有 E2 稳定后单独试 T 的 AR(1) σ=.003，并按合成 U 的 RMS 匹配对照。

**即时停止。** 非有限值、版本或缓存失配、物理越界、冻结头输出漂移、可重复的反号响应立即停止该实验。以下情形先暂停 Actor 并保留失败快照。

* 最近 8 个采集块没有新双指事件，或主环无接触正例。独立旧窗口不能掩盖当前策略已经丧失接触。
* 固定集一次跌到 <8/20 抬升，或连续两次评估较零更新基线少 ≥3 次抬升或 ≥3 次持两秒。开发集跌倒增加 ≥2/40 也停。
* 连续 3 块任一组超过 20% 的有效输出满足 $|\tanh z|>0.98$，或总命令裁剪率较 C1 增 ≥10 个百分点，或有效样本的抵消率中位 >0.8。区分旧标定 ±0.22 截断与网络饱和。WM 干预验收回落也暂停。
* 保留 `initial / best_supervised / wm_ready / best_task / latest / first_failure` 及每 5 块快照。按无辅助全场留篮、实际放入、到框、5 s、2 s、抬升、较少跌倒、较低 TCP 误差词典序选模。训练奖励只作解释。

**后续预算。** 仅通过 Gate 6 后提出 30 分钟试运行，检查通过再扩至 60 分钟，仍按每 5 块早停。动态替换先做小库回收对拍再开，在线生成不得改变封存布局。本轮未启动上述训练。

## 16. 风险和 Student 兼容

1. **近似力矩和真实受力有差距。** 表忽略手指构型变化、完整加速度和球负载。若误差集中在转向，先按接触与侧滑分组。若在持球后突然变大，先做同状态静持、只收臂、仅底盘加减速诊断。不要把这些现象直接归因于网络容量。
2. **特权信息可能难以蒸馏。** Teacher 用全局位姿、未来 TCP、参考支撑和任务时钟。相同局部观测可能对应不同转向、伸臂、等待或松爪动作。未来用可观测历史、感知和任务目标做标签条件方差检查，另测估计漂移与延迟。Student 不要求在线查表、规划、QP 或完整参考。
3. **可蒸馏契约。** 按时间保存 $o_S$、时间戳、`a_exec23_si`、`T_exec18_Nm`、`motor23_norm`、限幅标记、增益、关节顺序、控制周期、校准版本及有效 mask。运动标签包含反馈和残差，是绝对目标。Student 可复用 c/s、T 上界和归一化尺度，分头拟合并核对合成误差，不能把 Teacher 的零残差直接当目标。无真实传感对应的字段明确标 privileged，不能进入学生输入。
4. **实机接口未验收。** 当前结论限模拟器。真实驱动需确认关节侧/电机侧扭矩、减速比与效率、正负号、零点、Kp/Kd 定义、位置/速度/前馈能否同周期发送、最终力矩和速度相关能力曲线、内环频率、通信延迟、超时处理。可显式给速度时按 §4 扣一次速度项。未核实前不宣称可直接 MIT 下发。
5. **评价偏差。** 两秒持球接近当前掉球中位时间。若运输依然为零，不以单球首抓代替 1–4 球任务完成。新增阈值和尚未测的计算成本都是工程起点。

## 17. 给下一位 Coding Agent 的执行清单

- [ ] 固化基线、依赖、XML、参考清单、权重哈希和场景拆分，运行 §14 的历史回归。验证旧 v3 评估与播放不变。
- [ ] 先实现 A 的小批标注、支撑轮校验、旁表和事件。跑 20 条前缀统计、旧八段对账、缓存与回收测试，再标 1,000 条。无需实现 B、Pinocchio 或在线 QP。
- [ ] 建双头工厂和新版本配置，接入 C 的几何反馈、时钟、预压与唯一投影。用独立显式力项验证后跑 C0/C1。Gate 1/2 失败禁止进入策略训练。
- [ ] 接通 D 的 WM 适配器、Replay 专项窗口、Critic、BPTT、采集、评估、播放和保存恢复。对等效扰动、反向抵消、梯度、终止、换球、局部 reset 做自动回归。
- [ ] 采集真实闭环分片，E 先过拟合再全量监督，关闭 T 表推理并做完整出生回放。Gate 3 失败只修标签、观测或监督。
- [ ] 独立预热 WM、Critic，完成相位干预、接触事件与响应报告。Gate 4 失败禁止更新 Actor。
- [ ] 按 E0/E1/E2 相同预算做短跑，先 5 块，记录每项停止条件、权重、资源和逐场胜负。Gate 5 通过再做多种子，不通过则回到最近通过点。
- [ ] 按 Gate 6 决定是否扩大预算。若查表结果更稳，明确保留查表。锁定最终候选后才开新盲测，分别报告无辅助持球、运输与全场留篮。

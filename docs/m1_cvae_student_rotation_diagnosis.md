# M1 CVAE Student 持球旋转失效诊断

2026-12-28。本轮用现有 Teacher、90 分钟 Student、120 分钟 Student 做了 18 次出生回放和 60 次同状态接管。结果显示，失效最直接表现为 **Student 在实际偏离状态上给错或给低了预定摆腿的关节目标**，随后失去连续换腿。正向和反向、空爪和持球都观察到失败。730200 的 120 分钟 Student 从 Teacher 的持球转向状态出发能连续转六秒，换为同一参考帧下它自己到达的状态便失效。仅用现有实验还无法判定是训练状态覆盖不足，还是现有输入下 Prior 的条件映射没有学好。 [上一阶段多球结果](m1_cvae_student_multiball_report.md) · [三策略原始评估](results/m1_cvae_student_rotation_diagnosis/rotation_metrics.json)

## 代码和执行合同

- Prior 通过 `shared_condition_features` 接收十帧观测、4D Task 和完整 6D Command，后者含 `vx, vy, wz` 与参考 TCP 机身坐标。Action Decoder 也独立拼接归一化后的整套 Command。速度指令来自参考轨迹经 Gate 裁剪的当前参考特征。 [Prior 输入](../src/supermimic/sugarv2/command_latent_cvae.py) · [Decoder 与指令计算](../src/supermimic/sugarv2/command_latent.py)
- 在实际旋转统计窗口内，逐步比对送入模型的命令、Gate 中的当前参考命令和同帧原参考命令。三轴速度最大绝对差为 **0**。未观察到旋转指令被 Gate 提前置零、反向或突然切换为其它命令。这一结论适用于本轮覆盖的旋转区间。 [评估合同及速度核对](results/m1_cvae_student_rotation_diagnosis/contract.json) · [逐帧原始 Command](results/m1_cvae_student_rotation_diagnosis/same_state_730481.csv)
- 两版 Student 的 Action Decoder 参数与归一化缓冲区逐张量等于 Teacher。三组共用同一个由 Controller 构建的 MuJoCo 物理模型、PD、Motor23 转换、参考夹爪和辅助抓持。所有接管先检查 qpos、qvel、History、Gate、上一动作、控制量及辅助约束。60 个恢复分支中，6 个分支的首帧轮接触读数与原快照有差异，集中于 730578 和 730204 的 Teacher C 快照。当前恢复接口未序列化 MuJoCo 原生 solver warmstart。 [合同与 checkpoint 校验](results/m1_cvae_student_rotation_diagnosis/contract.json) · [物理快照](results/m1_cvae_student_rotation_diagnosis/physical_snapshots.pt)
- 参考的因果规划器在安静区间结束后以转向方向初始化首组对角，之后跟踪上一次选择并交替。步幅和落点还取决于当前轮位、轮腿余量及接触锁定。规划过程使用的内部接触状态没有直接输入 Student；这只是待检验的可辨识性假设。 [因果对角步态规划器](../tools/ball_collection/contact_planner.py)

## 实验一：真实姿态与方向对照

A 从无扰动出生站姿运行。B 从 Teacher 真实抬升完成的姿态恢复，保留原参考和任务，经过原运输衔接再进入持球转向。四场主要验证布局的 B 前置衔接约 5.48–5.76 秒，因此 B 衡量的是抬升后闭环衔接，无法单独归因于刚抬升时的姿态。C 在首段持球转向达到 0.20 rad/s 时，分别取 Teacher 与 120 分钟 Student 的实际状态。D 从 Student 在该转向中首次达到约 12° 航向偏差的实际状态恢复。三个策略从同一快照重新计算动作，直到参考转向窗口结束或原物理终止。

沿用实际的正负向纯转向参考。参考平台段主要在 0.30–0.40 rad/s，含加减速的平均绝对指令约 0.33–0.35 rad/s。持球窗口最多观测六秒。四场验证布局的出生转向只有 2.56–3.24 秒，补充两个 4.70 秒的训练布局作空爪长段对照。730204、730755 属于训练集，结果单独标记。没有修改 Command 或参考时钟，也没有合成 History。两条训练布局的 Student120 未到达持球转向，因此无法抽取对应的 C 学生快照和 D。 [试验与缺失快照清单](results/m1_cvae_student_rotation_diagnosis/trials.json)

下表每格依次为 **角速度 RMSE（rad/s）／对角支撑率／交替次数／四轮中最大实际抬升（mm）**。各轮高度、四轮同时接地比例、航向 RMSE、相对 Teacher 腿部动作 RMSE、接地轮侧滑，以及前两秒与后续时段统计均见 JSON。一次有效交替要求对角组至少保持三步，两次对角支撑之间的空档不超过 0.9 秒。终止越早，实际统计窗口越短。

| 初始状态、布局和转向方向 | Teacher | Student90 | Student120 |
| --- | --- | --- | --- |
| A 730481 正向 | 0.021／62%／4／57.8 | 0.038／56%／4／48.5 | 0.041／55%／4／47.3 |
| A 730200 反向 | 0.019／53%／3／57.6 | 0.063／39%／3／17.1 | 0.038／59%／4／44.3 |
| A 730204 长反向，训练布局 | 0.020／59%／8／57.3 | 0.253／5%／0／4.3 | 0.278／9%／0／5.7 |
| A 730755 长正向，训练布局 | 0.021／59%／8／56.0 | 0.246／0%／0／0.4 | 0.233／1%／0／1.5 |
| B 730481，抬升后，反向 | 0.020／64%／11／57.4 | 0.219／15%／0／4.1 | 0.241／17%／0／13.1 |
| B 730200，抬升后，正向 | 0.017／64%／11／56.7 | 0.240／0%／0／0.2 | 0.205／14%／2／13.4 |
| C 730481，Teacher 快照，反向 | 0.020／64%／11／57.4 | 0.083／36%／7／55.2 | 0.221／25%／3／55.2 |
| C 730481，Student 快照，反向 | 0.025／61%／10／57.4 | 0.208／16%／2／32.4 | 0.238／16%／0／14.7 |
| C 730200，Teacher 快照，正向 | 0.017／64%／11／56.7 | 0.036／63%／10／56.0 | 0.029／64%／11／58.6 |
| C 730200，Student 快照，正向 | 0.022／65%／11／56.5 | 0.210／10%／2／11.0 | 0.224／7%／0／20.0 |
| D 730481，Student 偏离，反向 | 0.350／0%／0／0.0 | 0.378／0%／0／0.0 | 0.379／0%／0／0.0 |
| D 730200，Student 偏离，正向 | 0.318／50%／6／56.4 | 0.338／0%／0／0.0 | 0.344／0%／0／0.0 |

D 行的最大抬升将轻微负的离地高度显示为 0，原始 JSON 保留带符号几何值。

**方向不足以解释失效。** 空爪短转向中，Student120 在正向 730481、730578、730917 和反向 730200 均建立连续换腿；额外的长反向 730204 和长正向 730755 都退化为四轮接地。730200 的同一正向持球参考，在 Teacher C 快照上 Student120 后四秒依然有 **62% 对角支撑、7 次交替、0.030 rad/s 角速度 RMSE**；从 Student C 快照出发，前两秒已有换腿不足，之后对角支撑降到 **0%**，角速度 RMSE 增至 **0.295 rad/s**。同一 Student C 快照交给 Teacher，后四秒对角支撑为 **64%**。这组对照直接表明起始物理状态及已执行的历史会影响持续旋转；快照之间的多个状态量同时变化，单个姿态量的作用尚未分离。 [730200 成对速度和航向图](results/m1_cvae_student_rotation_diagnosis/paired_context_730200.png)

**Teacher 有明确的恢复窗口。** 在 730481、730578、730917 的 C 学生快照上，Teacher 都能建立步态并跑满六秒。D 三场从约 12° 偏差进入，Teacher 整段无有效交替，结束时航向偏差达到 84°、105°、109°。在 730200 的 D，Teacher 约 1.2 秒后回到 5° 内并保持至少 0.3 秒。走到原转向窗口末帧与完成稳定转向分别记录。 [同行为分段统计](results/m1_cvae_student_rotation_diagnosis/rotation_metrics.json)

## 实验二：730481 的同状态逐帧动作

在 Student120 自己访问的状态上，并行计算 Teacher Posterior、两个 Student Prior 及共享 Decoder 的腿目标。用同一个实测机身位姿，计算腿部目标对应的四个轮胎最低点 FK 高度，与同一物理步实测关节的 FK 高度及 MuJoCo 接触标记对照。目标 FK 是抬腿意图的几何代理。带符号的负值表示机身固定时目标轮更压向地面；目标值本身不描述 PD 执行后的真实接触力。

| 参考窗口与预定摆腿 | Teacher 的预定摆腿目标峰值 | Student120 的预定摆腿目标峰值 | Student120 实际峰值 |
| --- | ---: | ---: | ---: |
| 空爪第一摆，第 74–95 帧 | 49.7／50.1 mm | 28.0／31.5 mm | 21.2／26.0 mm |
| 持球第一摆，第 914–935 帧 | 48.9／51.6 mm | 20.0／24.4 mm | 10.9／18.5 mm |
| 持球第二摆，第 941–962 帧 | 41.5／40.0 mm | 21.4／21.9 mm | 13.9／14.7 mm |
| 持球第三摆，第 968–989 帧 | 25.7／38.2 mm | −15.9／−9.1 mm | −0.7／−0.7 mm |
| 持球后续摆，第 1022–1043 帧 | 2.1／25.3 mm | −53.3／−51.6 mm | −1.3／−1.3 mm |

持球第一、第二摆均有正的抬轮目标和实测离地，幅度已弱于同状态 Teacher。第 968 帧开始的第三摆是首次完全失去正确支撑组的参考摆动，起点航向差仍约 0.3°。预定摆动的两腿都未离地，另一个对角组支撑持续 9 帧；给定当前机身姿态，Student 对预定摆腿的目标高度已为负。说明这里主要是动作幅度和组别时序出现偏差，随后才出现大的实际航向误差。到第 1076 帧附近，Teacher 在该偏离状态上的目标 FK 也不再支持当时的原预定摆腿，符合 C 尚可接管与部分 D 不可恢复的观察。

两个转向起点的实际底盘高度约 0.429／0.426 m，TCP 在机身坐标下分别约为 `[0.453, 0.001, 0.248]` 与 `[0.455, 0.001, 0.246] m`，六个臂关节角也接近。空爪和持球指令方向相反；球载荷、初始腿角、上一动作和 History 同时有变化。第一段并非靠明显不同的臂末端工作位置获得优势。逐帧数据保存了两版 Student 和 Teacher 的 64D latent 和 12D 腿目标。 [原始 CSV](results/m1_cvae_student_rotation_diagnosis/same_state_730481.csv) · [带 790 维输入的 NPZ](results/m1_cvae_student_rotation_diagnosis/same_state_730481.npz) · [起点与摆腿统计](results/m1_cvae_student_rotation_diagnosis/swing_probes.json)

![Yaw 指令与执行](results/m1_cvae_student_rotation_diagnosis/yaw_730481.png)

![四轮接触时序](results/m1_cvae_student_rotation_diagnosis/contact_730481.png)

![目标腿部 FK 与实测轮高](results/m1_cvae_student_rotation_diagnosis/leg_height_730481.png)

## 实验三：条件近邻与标签冲突

使用已存的真实正常／扰动 Teacher、最新在线 Replay，以及本轮 Student120 的实际拖地状态，共 **47,505 条**有参考对角支撑的旋转样本。用部署端归一化、裁剪后的 790 维输入算逐维 RMS，排除同布局邻居，匹配 yaw 指令方向及幅值差不超过 0.08 rad/s。同一来源和布局的参考重复帧先去重。持球起步按首次参考摆腿附近区间划分，拖地用实际四轮接地且实测转速不足指令 70% 定义，再查询持球训练样本。换腿标签取当前参考接触掩码，腿动作差异用同一 Teacher 的实际逐状态 Decoder 标签衡量。 **0.02 和 0.05 是分析分箱，非物理阈值。**

| 状态类别 | Condition ≤0.02 的反组近邻 | Condition ≤0.05 的反组近邻 | ≤0.05 同组／反组腿部差中位数 | ≤0.05 反组且腿差 ≥0.05 rad |
| --- | ---: | ---: | ---: | ---: |
| 空爪旋转 | 7/265 | 49/646 | 0.00167／0.01167 rad | 4 |
| 持球起步 | 0/62 | 9/339 | 0.00193／0.24476 rad | 8 |
| 持球连续换腿 | 2/332 | 53/681 | 0.00120／0.02073 rad | 18 |
| Student 实际拖地 | 12/52 | 116/283 | 0.00857／0.01625 rad | 25 |

在最紧的 0.02 分箱里，没有一对反组近邻的腿部差达到 0.05 rad。0.05 分箱存在局部明确冲突。比如持球起步阶段，训练布局 **730404 第 3316 帧**与 **730885 第 985 帧**的 wz 分别为 −0.203 和 −0.202 rad/s，Condition RMS 为 **0.0482**，Teacher 腿部动作差为 **0.263 rad**，latent RMS 差为 **0.846**。当前计划支撑分别为 `1001` 和 `0110`，接下来约 10 帧各自切入对角交替的另一组。持续换腿阶段也存在类似样本，例如 730987 第 5658 帧与 731053 第 3249 帧，输入距离 0.0419，腿部差 0.270 rad。

新参考存在局部标签分歧，尤其是部分持球起步和已经拖地的物理状态。拖地时参考反组很常见，其中许多配对的 Teacher 腿目标仍接近。参考接触冲突和实际目标冲突须分别看。现有近邻结果支持进一步检查时序和输入可辨识性，尚不能断定必须添加显式步态相位。 [近邻原始统计与具体样本](results/m1_cvae_student_rotation_diagnosis/neighbors.json)

## 结论边界

| 解释 | 依据 |
| --- | --- |
| Command 丢失、提前置零或 PD 合同异常 | 本轮观察的转向窗均无该现象 |
| 只会从空爪站姿转，或只会正向转 | 不符合实测。空爪正反向均有成功和失败；干净持球 C 快照存在持续正向旋转成功 |
| 持球状态和历史分布影响连续换腿 | 有较强对照证据。多个布局同参考下，Student 自身访问状态与 Teacher 参照状态的结果相差大；730200 的 C 两组最明显 |
| 足端动作幅度、组别和时序错位 | 已在 730481 同状态上定位。前两摆能离地，但第三摆开始 Student 对正确摆动腿缺少足够目标，并出现反组接地 |
| Teacher 在较大偏离下的恢复不足 | 在四场 D 的三场确认；730200 恢复。不能用 D 的失败解释 C 时的全部差异 |
| 缺少旋转经验或需要相位输入 | 当前样本不能判定两者。双向数据都存在，近邻冲突是局部证据，尚无改变训练覆盖或输入的受控对照 |

## 复现与交付

- [730481 无扰动失败视频](results/m1_cvae_student_rotation_diagnosis/student120_failure_730481.mp4)对照实际 Student 物理回放与同帧参考姿态。
- [逐场分段结果](results/m1_cvae_student_rotation_diagnosis/rotation_metrics.json)、[执行合同](results/m1_cvae_student_rotation_diagnosis/contract.json)、[初始状态清单](results/m1_cvae_student_rotation_diagnosis/trials.json)、[物理快照](results/m1_cvae_student_rotation_diagnosis/physical_snapshots.pt)和主场景逐帧数据均已归档。完整 78 条逐帧 rollout 保存在实验主机的 `logs/m1_multiball/m1_rotation_diagnosis_20261228_210410/physical`，可由下列命令重新生成。
- 32 项已有 CVAE、DAgger 和物理有效性回归测试通过。本次未修改训练模块或模型权重。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
base=logs/m1_multiball
ref="$base/cvae_teacher_transfer_20261228_104101"
old="$base/cvae_student_adaptive_20261228_162612"
new="$base/cvae_student_turn_entry_20261228_192440"
run="$base/m1_rotation_diagnosis_repro"
mkdir -p "$run"
"$py" -u scripts/audit_m1_student_rotation.py \
  --controller "$base/ppo_b120.QMkruPLP/train/teacher_1300.pt" --clean "$ref/catalog" \
  --teacher "$ref/rl/best/teacher.pt" --student90 "$old/online/final.pt" --student120 "$new/train/final.pt" \
  --episodes 730481 730578 730917 730200 730204 730755 --output "$run/physical"
"$py" -u scripts/summarize_m1_student_rotation.py \
  --physical "$run/physical" --output "$run/results" --video
"$py" -u scripts/audit_m1_rotation_neighbors.py \
  --normal "$old/normal/alignment" --disturbed "$old/disturbed" --online "$new/train/checkpoint_00014167/state.pt" \
  --physical "$run/physical" --clean "$ref/catalog" --student "$new/train/final.pt" --output "$run/results/neighbors.json"
```

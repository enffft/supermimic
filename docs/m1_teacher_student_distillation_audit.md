# CoMotive M1 Teacher–Student 蒸馏系统审计

本轮使用同一个冻结 Teacher、历史 30499 Student、三份后续正式权重和前轮两个局部策略。测量分为固定数据拟合、训练布局同状态真实回放、验证布局交接回放与完整任务。诊断训练全部采用预生成的离线批次。

**主要结果。** 同一冻结 Decoder 下，正式 Final 只通过 1/8 个困难旋转，固定离线联合学习通过 6/8，交替学习通过 8/8。加权联合策略 C 恢复了三个历史验证入口的转向，从出生复测仅投放 10/50，30499 为 23/50。证据最集中于监督权重、实际访问分布以及抓取与运动之间的连续衔接。

## 1. 实际代码架构

```mermaid
flowchart TD
    S["50 Hz MuJoCo pre-control state + previous Motor23"] --> H["10 × 78 observation history"]
    G["Physical task gate + current reference clock"] --> C["4D task + 6D command"]
    G --> R["Authorized reference frames +0,…,+35, 10 × 56"]
    H --> X["Normalized and clipped 790D condition"]
    C --> X
    X --> P["Frozen Teacher posterior"]
    R --> P
    P --> Z["Deterministic tanh(mean), 64D Teacher label"]
    X --> T["Teacher conditional prior (prior baseline / initialization)"]
    X --> U["Student conditional prior"]
    Z --> A["Shared Action Decoder, conditioned on the 790D input"]
    U --> A
    Z --> Q["Reference motion reconstruction decoder during Teacher training"]
    A --> M["Action projection, reference jaw, PD + Motor23"]
    M --> S
    S --> L["Eligible Student DAgger rows and gait-window tags"]
    Z --> L
    S --> I["Dynamic Visited / Failure physical snapshots"]
    I -->|"Failure candidates"| V["Isolated Teacher physical recovery check"]
    V --> W["Persistent recovery trajectories linked by Failure RSI ID"]
    I --> S
    L --> B["2048 rows, 614 / 410 / 384 / 256 / 256 / 128"]
    W --> B
    F["Normal and perturbed expert shards + original Anchor"] --> B
    B --> O["Group-normalized action loss + 0.1 latent MSE"]
    O --> U
```

- **Condition。** 78D 每帧含投影重力、机身坐标线／角速度、腿关节角与速度、轮速、臂关节角与速度、夹爪位置与速度、上一条执行的归一化 Motor23、机身离地高度和机身坐标 TCP。十帧由旧到新，最后一帧在本控制步动作前入栈。出生 History 用首帧填充。4D Task 由 Gate 选择当前球的实测位置或目标投放点，以机器人坐标表示，再拼接抓取／投放模式。6D Command 带 Gate 授权后的当前参考 `vx, vy, wz` 以及参考 TCP 的机身坐标。当前球序、接触掩码、参考时钟和未来计划以外部任务与仿真状态存在，未直接加入部署向量。 [输入与历史](../src/supermimic/sugarv2/command_latent.py) · [任务目标](../src/supermimic/sugarv2/dynamic_reference.py)
- **Teacher。** Posterior 联合读取 790D Condition 与 560D 参考特征，使用 0、1、2、3、5、8、12、18、25、35 步的未来索引。参考包括腿、轮、臂、夹爪和底盘运动及相对参考误差，可间接暴露下一摆腿、目标变化与阶段末端。参考接触掩码不直接拼到 Posterior。Teacher Prior 只读 Condition。监督和正式 Teacher 回放使用确定性 Posterior 均值经 tanh，动作经共享 Action Decoder 输出。Motion Decoder 重建参考，供 Teacher 训练使用。 [CVAE 四模块](../src/supermimic/sugarv2/command_latent_cvae.py)
- **Student 和执行。** Student encoder 初始化自 Teacher Prior，确定性部署只取均值。共享 Decoder 复用同样的观测、任务和命令归一化，标准化输入裁剪为 ±15。冻结 Decoder 输出的腿、轮、臂动作进入有界 Motor23 和 PD。实际 adaptive 路径使用参考夹爪和辅助抓持；Student 自有 Gripper 网络处于冻结状态，运动蒸馏不优化 jaw 项。只训练 Prior 的 585,728 个参数，其中输出分布的 log-std 支路不进入确定性动作损失。 [Student 和损失](../src/supermimic/sugarv2/student_dagger.py) · [评测执行](../src/supermimic/sugarv2/command_latent_rollout.py)
- **采集与更新。** DAgger 在步进前同一状态查询 Teacher 并推理 Student，独立保存 Teacher latent／动作与实际执行 Motor23。步进后通过运动投影、有效物理、原生警告和可恢复性筛选来标注。普通在线和步态窗口都从同一有界 ring 读取，窗口选择多一个标记筛选。动态 RSI 的 Teacher Reference、Student Visited、Student Failure 与出生按 35/10/25/30% 分配。参考时间窗按最近访问与失败加权；Student 状态采用有效结算次数作为失败率分母，Teacher 接管中断单独计数。Failure 快照经独立物理恢复验证。Persistent Replay 保存原始状态关联的 Teacher 真实恢复与 Student 实访纠偏标签。六源一批做统一组均值，腿／轮／臂误差均以各关节动作范围归一化。优化器为 AdamW，裁剪阈值 1。 [采集与训练](../src/supermimic/sugarv2/student_dagger_train.py) · [动态 RSI](../src/supermimic/sugarv2/student_rsi.py) · [参考 RSI](../src/supermimic/sugarv2/tracking_rsi.py) · [案例 Replay](../src/supermimic/sugarv2/student_recovery_replay.py)

原有固定验证中，Posterior Teacher 在 20 场完成 20 场、投放 50 球。Teacher 的原始只读 Prior 完成 0 场、投放 0 球。30499 学成后的 Student 可完成 7 场、投放 23 球。两个正式续训 Final 分别为 4 场／10 球和 5 场／7 球。历史局部 A 在六个困难窗口通过 6/6，去掉 latent 监督的历史 B 通过 5/6。这些结果分别约束 Teacher 能力、当前架构的局部学习能力以及完整任务表现。 [历史多球](m1_cvae_student_multiball_continued_training.md) · [动态 RSI 与 Anchor](m1_cvae_student_dynamic_rsi_anchor.md) · [三小时续训](m1_cvae_student_dynamic_rsi_training.md) · [局部实验](m1_cvae_student_local_learning_diagnosis.md) · [持久化联合训练](m1_cvae_student_persistent_recovery_training.md)

## 2. 资产、隔离与执行合同

四个正式状态的 Teacher 身份、Student 网络合同、128 个有序参考及 RSI 基础池一致。逐个读取策略导出核对冻结 Decoder 和归一化缓冲区。历史局部 A/B 与 1,633 行原缓存的哈希匹配。困难板将 6+8 个案例中的 4 个重复物理初态合并，保留 8 个本轮精确拟合难例、2 个只在前轮拟合的难例及 2 个正常旋转。额外回放正常前进、抓取、抬升、搬运、投放、撤离的实际 Visited 快照。四个上轮新增难例均为反向旋转。全局固定数据另保留一组训练布局作来源探针，三个独立验证布局和全部其他正式验证布局均排除出本轮抽样。 [前序旋转诊断](m1_cvae_student_rotation_diagnosis.md)

12 个旋转快照逐张量恢复所有球和机器人的 qpos/qvel、History、参考时钟、Gate、已投放标记、上一动作、控制和抓持约束。真 History 延后一格并在末尾推入当前观测，核对为逐元素相等。重算 Teacher 动作与归档首帧最大差为 **3.22×10⁻⁶**。将同帧真实 Teacher latent 注入 Student 的冻结 Decoder，再执行同样的参考夹爪覆盖，动作与 Teacher 标签的最大差为 **0**。按 Motor23 坐标重建实际 PD 控制，测试最大差为 **0**。在阶段切换回放中，参考时钟与 Gate 继续调用现行限幅逻辑。结果覆盖这批快照和实际回放时钟。

终止状态有两个层次。正式训练恢复同步保存 collector 的 `SevereTracking`/Recoverability 和物理现场。动态 RSI 的训练新分支会清零新局部练习的终止计数；本轮三历史验证快照的配对回放另外恢复原有终止记录。Reward 的篮沿和篮筐累计标记与快照一起恢复。MuJoCo 常规快照未保存原生 `qacc_warmstart`，连续对照分支专门比较带原生 warmstart 和普通恢复。
## 3. Teacher 可恢复范围与标签库存

所有 12 个旋转初态均由 Teacher 跑完，包括当前 8 个难例。以下探针从真实连续执行的第 15、35、55、75、95、115、145、175 步捕获物理状态，保留剩余参考窗至少 100 帧，减少窗口太短无法完成两次换腿的影响。恢复标准为跑完剩余参考窗、至少两次有效对角交替、角速度 RMSE ≤0.16。统计含同一轨迹的多个时间点。

| 状态来源 | Teacher 自身闭环 | Student 配合较好 | 动作偏差 | 明显拖地 | 严重失跟 | 到原窗末帧 |
| --- | --- | --- | --- | --- | --- | --- |
| 30499 | — | 6/6 | 21/23 | 11/15 | 0/19 | 63/63 |
| teacher | 67/67 | — | — | — | — | 67/67 |
| local_A | — | 43/43 | 19/19 | 2/3 | 0/2 | 67/67 |
| 33662 | — | 11/12 | 13/14 | 7/14 | 0/22 | 62/62 |

严重偏离的分支经常继续推进参考时钟，却无法建立有效旋转。在线行的 recoverable 标志采用几何和终止门槛。持久化 Student 纠偏行接受独立 Teacher 接管验证，适用的是采集时刻与相邻原窗口。这两类标签的闭环可恢复性有不同证据。

连续轨迹从同一个检查点恢复，24 个片段的首帧动作差最大 2.03e-06。比较接下来的最多 50 步，24/24 对的最大 qpos/qvel 偏差在复制与省略原生 warmstart 时相同。Teacher 连续对照的最大 qpos 差为 7.63e-06，30499 最敏感片段达 0.033（qpos 各坐标的最大绝对差）。这批对照没有测到省略 warmstart 能解释稳定的技能缺口。

| 六源 | 有效有限行 | 唯一原始 Condition | 布局 | Teacher／Student 执行 | 转向对角计划行 | 首摆窗口行 |
| --- | --- | --- | --- | --- | --- | --- |
| normal | 82,653 | 82,653 | 123 | 82,653／0 | 17693 | 1705 |
| disturbed | 71,054 | 70,952 | 123 | 71,054／0 | 8906 | 740 |
| online | 126,420 | 126,415 | 128 | 0／126,420 | 23797 | 2732 |
| gait | 30,226 | 30,226 | 111 | 0／30,226 | 18546 | 1817 |
| recovery | 2,339 | 2,339 | 8 | 1,805／534 | 1759 | 316 |
| anchor | 126,762 | 126,758 | 128 | 0／126,762 | 27119 | 2882 |

普通在线包含可满足 gait 条件的行，所以两行库存有重叠。唯一 Condition 按十帧 History、Task 与 Command 的原始字节算。来源档案没有完整可重建的逐步 qpos/qvel，这个计数是可观测状态代理。持球库存按参考附着标记分层；状态面板另核对真实 Gate。球序、八阶段、正反方向联合分布和库存筛选详见原始 JSON。

## 4. 条件近邻、未来特征与闭环覆盖

在同一标准化、裁剪后的 790D 空间，从 10,362 条有计划对角支撑的转向行中查询，排除同布局，匹配任务模式、转向方向和角速度差 ≤0.08 rad/s。每个格子的格式为同距离规则下的近邻对数／反组对数／反组且腿目标 RMS 差 ≥0.05 rad 的对数。

| 状态类别 | 查询数 | Condition RMS ≤0.02 | ≤0.05 | ≤0.10 |
| --- | --- | --- | --- | --- |
| empty | 768 | 22／0／0 | 138／8／5 | 336／41／28 |
| carry_entry | 349 | 0／0／0 | 12／0／0 | 59／22／22 |
| carry_other | 768 | 28／0／0 | 154／5／4 | 292／24／17 |
| student_recovery | 420 | 0／0／0 | 0／0／0 | 65／14／11 |

在 ≤0.05 分箱复现了真实反组和大动作差。例如空爪近邻距离为 0.0331，Teacher 腿目标差 0.265 rad。持球非首摆近邻仍出现距离 0.0339、腿差 0.263 rad 的配对。≤0.02 分箱没有出现这类反组大误差。534 条 Student 纠偏行中满足转向和计划对角条件的 420 条，没有跨布局近邻进入 ≤0.05 分箱。前轮报告也发现同向转速下的局部标签分歧。本轮不能把一个有限距离上的反组标签直接判为 790D 条件必然不可辨识。

Teacher Posterior 灵敏度探针在 17,920 条真实专家参考中查询 1,200 个 Condition，同样排除同布局并匹配方向、角速度和持球模式。≤0.08 且腿目标差 ≥0.05 rad 的反组对为 0。取较宽匹配下最近的 32 个实际参考对，Condition 距离中位数 0.443，原始两标签腿差 0.157 rad。固定原查询的 History、Task 和 Command，换入另一条真实参考的未来特征后，腿目标变动中位数 0.073 rad。只换第 1–35 步未来腿关节角和速度时为 0.061 rad。换参考仅用于离线前向，数据距离限制了对真实不可辨识性的归因。

| 同八例的闭环策略 | 出发 | 首摆后 | 第 50 步 | 离开或最后一帧 |
| --- | --- | --- | --- | --- |
| 30499 | 0.000（8） | 0.001（8） | 0.198（8） | 0.538（8） |
| 51162 | 0.000（8） | 0.293（8） | 0.348（8） | 0.606（8） |
| 32728 | 0.000（8） | 0.233（8） | 0.299（8） | 0.552（8） |
| 33662 | 0.000（8） | 0.241（8） | 0.290（8） | 0.584（8） |
| local_A | 0.000（8） | 0.346（8） | 0.122（8） | 0.188（8） |
| local_B | 0.000（8） | 0.307（8） | 0.149（8） | 0.316（8） |

距离为每个真实访问状态到固定 Recovery Replay 的最近标准化 Condition RMS，表中汇总中位数和可观测案例数。第 50 步只保留实际执行到该步的案例。精确起点进入缓存，随后状态距离扩张。成功的局部 A 与失败的正式策略均会离开最近的原始监督行，距离是覆盖代理，不可单用作失败预测。

## 5. 固定拟合误差、梯度贡献与优化器

| 权重 | 困难 Action Loss | 腿 RMSE | 轮 RMSE | 臂 RMSE | latent MSE | 首摆腿 RMSE | 历史六例腿 RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 30499 | 0.00130 | 0.05851 | 0.70611 | 0.01288 | 0.08187 | 0.06624 | 0.05402 |
| 51162 | 0.00125 | 0.05585 | 0.72661 | 0.01318 | 0.07508 | 0.05829 | 0.04712 |
| 32728 | 0.00007 | 0.01179 | 0.18778 | 0.00448 | 0.00526 | 0.00691 | 0.04079 |
| 33662 | 0.00006 | 0.01006 | 0.17426 | 0.00411 | 0.00446 | 0.00790 | 0.03596 |
| local_A | 0.00107 | 0.04555 | 0.74803 | 0.01077 | 0.06175 | 0.06027 | 0.00174 |
| local_B | 0.00109 | 0.04678 | 0.74482 | 0.01057 | 0.06901 | 0.06378 | 0.00233 |

RMSE 使用物理单位，腿和臂为 rad，轮为 rad/s。正式 33662 的八例固定腿误差比 30499 降约 83%，局部闭环仅通过 1/8。前轮 A/B 的低误差集中在其实际拟合的旧六例，包含新四例的统一板暴露了范围变化。下表为相同来源探针的腿 RMSE。五种全局来源 probe 由 19 个未参与本轮全局拟合的训练布局组成，困难列是精确拟合集。

| 权重 | normal | disturbed | online | gait | recovery | anchor |
| --- | --- | --- | --- | --- | --- | --- |
| 30499 | 0.00607 | 0.00595 | 0.07611 | 0.09072 | 0.05851 | 0.06383 |
| 51162 | 0.00593 | 0.00545 | 0.07761 | 0.09123 | 0.05585 | 0.05428 |
| 32728 | 0.00607 | 0.00677 | 0.07211 | 0.08448 | 0.01179 | 0.06369 |
| 33662 | 0.00576 | 0.00693 | 0.07462 | 0.09064 | 0.01006 | 0.06064 |
| local_A | 0.03003 | 0.03193 | 0.08789 | 0.11413 | 0.04555 | 0.07999 |
| local_B | 0.02502 | 0.02521 | 0.08825 | 0.11204 | 0.04678 | 0.07839 |
| D3000 | 0.00837 | 0.01023 | 0.08461 | 0.10215 | 0.00479 | 0.07493 |
| direct3000 | 0.01637 | 0.02038 | 0.07976 | 0.09278 | 0.02517 | 0.07058 |
| decoder3000 | 0.00869 | 0.01008 | 0.08315 | 0.10068 | 0.00602 | 0.07429 |
| C3000 | 0.00805 | 0.00945 | 0.08278 | 0.10026 | 0.00560 | 0.07374 |
| A3000 | 0.02827 | 0.02903 | 0.09282 | 0.12087 | 0.00258 | 0.08324 |
| B3000 | 0.00850 | 0.00999 | 0.08344 | 0.10138 | 0.01096 | 0.07396 |

腿部动作宽度 1.00–2.101 rad，轮速 18 rad/s，臂 0.54–2.89 rad。每组先对组内维度和样本均值，再对腿、轮、臂等权平均。优化没有按首摆物理敏感度修正单行权重。现有首摆保证来自主动抽样概率。

| 起点固定批的来源 | 单独平均 Loss | 原始梯度范数 | 按真实占比加权范数 | 对总梯度方向的投影 | 0.1 latent／Action 梯度范数 |
| --- | --- | --- | --- | --- | --- |
| normal | 0.00010 | 0.00301 | 0.00090 | 1.1% | 1.90 |
| disturbed | 0.00015 | 0.00345 | 0.00069 | 0.8% | 1.96 |
| online | 0.01281 | 0.02434 | 0.00456 | 24.3% | 4.50 |
| gait | 0.02513 | 0.05691 | 0.00711 | 40.5% | 6.25 |
| recovery | 0.01452 | 0.05808 | 0.00726 | 30.4% | 4.85 |
| anchor | 0.01155 | 0.02798 | 0.00175 | 2.9% | 4.19 |

投影以加权来源梯度对总梯度的内积除以总梯度的平方范数，来源投影可有负值、总和为一。上述探针的联合范数全部小于 1，裁剪前后相同。原正式段 11,224 次更新也无裁剪触发，最大原始梯度范数 0.0147。起点 Recovery 的加权 latent／Action 梯度范数约 4.85，二者余弦 +0.832。33662 的在线和 Gait 对总梯度投影分别约 42% 和 50%，Recovery 约 3.8%。Recovery 的源梯度随拟合进展减小。

| 权重 | Recovery↔Normal | Recovery↔Online | Recovery↔Anchor | Gait↔Recovery | 案例最低余弦 |
| --- | --- | --- | --- | --- | --- |
| 30499 | -0.024 | +0.006 | +0.072 | +0.011 | -0.385 |
| 51162 | -0.010 | -0.119 | -0.044 | -0.077 | -0.133 |
| 32728 | +0.041 | +0.016 | -0.033 | -0.034 | -0.120 |
| 33662 | +0.099 | +0.016 | -0.021 | +0.068 | -0.077 |

源梯度余弦来自三组固定代表批，数值总体弱相关且会变号。30499 的个别案例梯度最低约 −0.385。结果支持局部干扰存在，单独无法说明全局闭环失败。损失参与反向之前没有意外 detach，标签与只读 Teacher 本身使用 no-grad。

![六源与案例梯度余弦](results/m1_teacher_student_distillation_audit/gradients.png)

30499 的 AdamW 已累计 121,996 步，学习率 1e-4、betas=(0.9, 0.999)、weight decay=0.01。在完全相同的第一批上，继承与新建动量的更新范数为 0.0273 与 0.0741，更新方向余弦 0.445。16 步后两组的困难腿 RMSE 为 0.05387 和 0.05310，固定混合 Loss 为 0.006906 和 0.006831。短时影响存在，尚无持久性能差异证据。

## 6. 离线受控学习与条件触发

A/B/C 同从 30499 加载 Prior，冻结 Decoder 和参考夹爪合同，用新 AdamW、1e-4、单种子 731、3,000 周期、同一预生成困难行顺序。A 每步 256 行，B 每步 2,048 行并用统一均值，C 在与 B 相同的 2,048 行上做 0.5 全局均值加 0.5 困难均值。每例在每一步获得 32 行，Teacher／Student 各 16，累计 96,000 行。A/B/C 每案例的困难损失系数分别为 12.5%、1.5625%、6.25%。原持久化正式段虽然每例反复抽取 34.4–35.9 万行，按 11,224 个优化步和 2,048 行折算，该例平均只有约 1.50–1.56% 的统一损失权重。前轮六例局部拟合每例为约 1/6。考虑到梯度本身及优化方向会变，抽样量不能直接替代实际更新强度。

| 组／周期 | 困难腿 RMSE | 首摆腿 RMSE | 难例完成并首摆／8 | 原有正常对照／2 | 未纳入八例的旧难例／2 | 优化步 |
| --- | --- | --- | --- | --- | --- | --- |
| D 3000 | 0.00479 | 0.00292 | 8 | 1 | 1 | 6000 |
| direct 3000 | 0.02517 | 0.01533 | 0 | 0 | 0 | 3000 |
| decoder 3000 | 0.00602 | 0.00445 | 8 | 1 | 0 | 3000 |
| C 500 | 0.01333 | 0.00650 | 5 | 1 | 0 | 500 |
| C 1500 | 0.00732 | 0.00411 | 6 | 2 | 0 | 1500 |
| C 3000 | 0.00560 | 0.00362 | 6 | 1 | 1 | 3000 |
| A 500 | 0.01015 | 0.00487 | 5 | 1 | 1 | 500 |
| A 1500 | 0.00481 | 0.00212 | 6 | 2 | 1 | 1500 |
| A 3000 | 0.00258 | 0.00111 | 6 | 1 | 1 | 3000 |
| B 500 | 0.02346 | 0.01351 | 1 | 1 | 0 | 500 |
| B 1500 | 0.01450 | 0.00861 | 4 | 1 | 0 | 1500 |
| B 3000 | 0.01096 | 0.00666 | 6 | 1 | 1 | 3000 |

C 在 500 周期通过 5/8，B 为 1/8。C 在 1,500 周期达到 6/8，B 在 3,000 周期达到同一数目。C 最终八个窗均完成且首摆成功，其中两例超出角速度判据。固定样本改变了学习速度和可达结果。正式 33662 与离线 B 都用六源统一平均损失，闭环分别为 1/8 和 6/8。两者还改变了固定覆盖、流式数据、优化器初始状态和训练步数，无法将差值独立归因于任何单项。

由于 C 后段仍丢失一个正常旋转且验证流程显示技能交接失效，追加 D、解冻 Decoder 和直接动作诊断。D 每周期先用同 1,792 行全局数据独立更新，再独立用同 256 行 Recovery 更新。累计全局 5,376,000 行、Recovery 768,000 行、6,000 个优化步。B/C 整体各 6,144,000 行、3,000 个优化步，困难行暴露相同。记录的拟合用时为 A 6.45 秒、B 7.45 秒、C 7.59 秒、D 19.51 秒，评测与资产加载另计。D 达到 8/8，同时正常对照 1/2。解冻组沿用 C 权重和起点，Decoder 参加更新，也达到 8/8 和 1/2。冻结 Decoder 的 D 能达到这八个闭环，无法据此确认必须解冻。容量约 0.62M 的直接 Actor 用相同 Condition、真实动作标签、C 的来源权重，随机初始化且无需拟合 latent。这份短预算对照未恢复任一固定困难或正常旋转。该比较同时受到初始化和必要动作中间表征的差异影响。

Oracle 的触发条件是局部标签缺少可判别信息的实际证据。当前极近邻没有测到强冲突，冻结共享 Decoder 的 D 已拟合八类闭环，现有证据不足以要求添加参考接触特权。

![困难拟合、普通专家误差、真实难例和已有旋转能力](results/m1_teacher_student_distillation_audit/learning_retention.png)

## 7. 闭环失败逐帧证据

127751 持球反转是同状态对照。33662 和前轮局部 A 从完全相同的 qpos/qvel、控制、Gate 和 History 开始。33662 无有效对角交替并提前失跟，局部 A 有 5 次交替并完成原窗。下表为 33662 闭环的同帧观测。Teacher 目标是每一步在 **33662 实访状态** 上重算的动作。轮胎目标净空来自固定机身位姿的 FK，实测净空来自物理回放。

| 参考帧 | Teacher 两摆腿目标 mm | 33662 两摆腿目标 mm | 实测 mm | 航向偏差 |
| --- | --- | --- | --- | ---: |
| 1052 | 15.5 / 8.6 | 15.5 / 8.7 | −0.9 / −0.8 | 9.4° |
| 1063 | −51.1 / −45.6 | −60.9 / −59.5 | −1.2 / −1.2 | 11.1° |
| 1069 | −58.6 / −54.4 | −56.7 / −58.7 | −1.3 / −1.3 | 12.9° |
| 1098 | −1.2 / −3.4 | −7.4 / −6.1 | −0.7 / −0.6 | 24.5° |

首帧两组目标几乎一致。后续 Student 未建立抬腿，航向偏差增长，在这条偏离轨迹上实时候选 Teacher 目标也变了。报告同时保存固定监督行的目标轮高误差，和同一初态下真正执行 Teacher／Student 的闭环结果。前者是几何监督指标，后者反映接触动力学与误差累积。 [完整逐帧 NPZ](results/m1_teacher_student_distillation_audit/frame_trace.npz) · [33662／局部 A 并排视频](results/m1_teacher_student_distillation_audit/same_state.mp4)

![127751 的目标与实测轮高、接触和航向](results/m1_teacher_student_distillation_audit/failure_trace.png)

## 8. 从局部动作到完整任务

三场独立验证从出生各自运行 Teacher、30499、33662、C3000。另在各策略真实到达的第一转、持球转和再次旋转入口做同状态 Teacher 接管。以腿 RMSE ≥0.08 rad 持续五步、XY ≥0.10 m 或航向误差 ≥10° 持续五步定位首次显著偏差。步步保留实际 Task、参考与控制时钟、速度 Command、Gate、接触、Teacher 目标和 Student 行为。下面的分支统计按各自到达帧数计覆盖。提前终止的角速度误差只作为已观察段读数。

| 布局／C3000 | 从出生时首次显著根位姿偏差 | 出生结果 | 原 30499 历史快照 pre，从同状态转 | C 自己到达的再次转向入口 |
| --- | --- | --- | --- | --- |
| 730481 | 第 2384 帧，第二目标 | 已投首球，后续严重失跟 | C 12 次交替，0.088 rad/s，完整窗 | C／Teacher 12／11 次交替，均完成转向 |
| 730578 | 首球动作偏差已出现，抓前 XY 0.083 m | 首球抓取超时 | C 8 次交替，0.049 rad/s，完整窗 | 从出生未到达再次转向 |
| 730744 | 第 1748 帧，首投后撤离 | 首投成功，第二球前严重失跟 | C 7 次交替，0.078 rad/s，完整窗 | C／Teacher 6／7 次交替，均完成转向 |

730481 的 30499 在自身再次转向入口仅覆盖 61% 原参考窗、无交替，Teacher 从同一状态完成全窗并交替 11 次。C 对同一个历史入口的全窗恢复与出生后仍失跟同时成立。730744 上，C 的 XY 偏差从投放前约 0.09 m 增至再次转向入口约 0.20 m，到第二抓取前约 0.30 m。33662 从出生在首投前就发生严重失跟。730578 的 C 从历史第二球入口可以恢复，从出生未完成首抓。运行结果支持具体布局分别存在进入阶段前的状态偏移、旋转闭环失效和旋转后的接近失效。三个布局在任务中的失效机制不同。 [730481 同状态 30499／C 回放](results/m1_teacher_student_distillation_audit/validation_turn.mp4)

少量实际 Visited 快照覆盖六类非旋转阶段，各两例。两例前进片段结束的平均 XY 误差在 Teacher、30499、A3000、C3000、D3000 分别为 0.005、0.010、0.037、0.012、0.010 m。30499、C 和 D 的中途抓取、抬升及投放两例均出现对应任务事件。该测试从任务中间启动，抓取和投放事件信号不能代替出生条件下的长期得分。C 的同状态正常旋转两例都能到达窗口末端，仅一例同时满足首摆判据。D 和解冻 Decoder 同样只通过一例正常对照。历史正常对照 279435 的布局属于本轮全局拟合未见的训练布局，910182 的布局进入了全局来源子集。旧难例 67191、8598 的布局出现于全局来源，未被纳入新固定困难集。验证布局始终只读。

基于固定拟合和主三组对照，将 C3000 用于本轮唯一的新增完整 20 场复测。无 RSI、无 Teacher 接管，参考夹爪协议与历史一致。

| 策略 | 首抓／20 | 首投／20 | 次投／15 | 三投／10 | 四投／5 | 总投放／50 | 完整／20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher 历史同合同 | 20 | 20 | 15 | 10 | 5 | 50 | 20 |
| 30499 | 19 | 18 | 3 | 2 | 0 | 23 | 7 |
| 51162 | 19 | 10 | 0 | 0 | 0 | 10 | 4 |
| 32728 | 20 | 16 | 1 | 0 | 0 | 17 | 6 |
| 33662 | 20 | 7 | 0 | 0 | 0 | 7 | 5 |
| C3000 本轮 | 10 | 10 | 0 | 0 | 0 | 10 | 2 |

出生验证中 C 出现 16 次抓取末端超时，包含第一球和后续球。该结果表明困难旋转恢复速度增加后，原有抓取和多步衔接仍会退化。C 的普通专家固定腿目标 RMSE 约 0.0081 rad，低误差无法预测这一结果。D 和解冻组未另跑完整 20 场，不能外推其完整任务成功率。 [原始面板、阶段分支和逐场 JSON](results/m1_teacher_student_distillation_audit/raw.json.gz)

## 9. 证据矩阵

| 潜在问题 | 实际证据 | 判定 | 优先级 |
| --- | --- | --- | --- |
| Teacher 标签错帧、关节排序或 Motor23 错误 | 12 原始快照、History、Teacher latent 注入、控制量精确核查 | 在检查范围内排除 | P2 |
| RSI 恢复扭曲动作 | 同一真实连续轨迹重复恢复，首帧差在数值容差内，warmstart 对照未见系统修复 | 初始标签错误在检查范围内排除。部分敏感轨迹有后续物理差异 | P2 |
| Teacher 恢复能力不足 | 近态与动作偏离易恢复，拖地只有部分恢复，严重失跟的 43 个探针均未恢复 | 确认有恢复边界，参考时钟推进可与运动恢复脱钩 | P0 |
| 纠偏分布偏移和覆盖不足 | 精确初态到真实闭环近邻距离扩大，当前布局接近和切换与固定恢复数据距离上升 | 确认存在，因果份额未隔离 | P0 |
| 多源联合有效权重不足 | A/B/C 同困难抽样，C 更快达到 6/8 且拟合误差更低，B 终点追平难例数 | 确认影响拟合与学习速度，调权未保住全任务 | P0 |
| 多源／案例梯度干扰 | 少数方向为负，个案最低约 −0.385。D 8/8，需两倍更新步数 | 局部干扰存在，尚未隔离其闭环因果效应 | P1 |
| 标签对缺失信息不可辨识 | 近似反组动作差与 Teacher 对真实未来的敏感性存在，最紧分箱无强冲突 | 局部风险有证据，全局不可辨识未确认 | P1 |
| 网络表达不足 | 冻结 Decoder 的 D 通过 8/8。短预算直接动作未恢复固定窗 | 难例局部表达限制得到排除，同时保留完整技能的上限未定 | P1 |
| 冻结 Decoder 限制 | 解冻组与冻结 D 都通过 8/8，二者各保住 1/2 正常旋转 | 尚未验证长期多技能收益 | P2 |
| latent 蒸馏干扰或尺度失衡 | 加权 latent 梯度较大，当前典型探针与 Action 同向，历史去掉 latent 降为 5/6 | 尺度失衡确认，主因未证实 | P2 |
| AdamW 动量或裁剪 | 短步更新差异明确，16 步差异减小，生产 11,224 步未触发裁剪 | 小范围历史影响确认，持续性能影响未知 | P2 |
| 正常技能遗忘 | 279435 的正常旋转、首抓和旧验证出生能力在多轮权重中退化 | 确认 | P0 |
| 跨阶段状态偏移 | 验证历史转向入口恢复，出生时可能到不了入口或失败于转向后接近 | 确认是关键瓶颈之一，具体失效阶段依布局变化 | P0 |

## 10. 机制取舍与下一轮设计

| 机制 | 原始职责 | 当前证据与重叠 | 建议 |
| --- | --- | --- | --- |
| CVAE latent + 冻结 Decoder | 共享 Teacher 动作空间 | 当前配方能表达八例局部闭环。直接动作短对照较弱，解冻尚无全任务证据 | 保留为下一轮受控起点 |
| 正常专家 | 提供干净技能覆盖 | 条件误差低，抓取闭环仍可退化 | 保留基础技能样本和出生验证 |
| 扰动专家 | 扩大 Teacher 恢复分布 | 与正常专家的梯度相近，职责与真实纠偏部分重叠 | 合并固定专家库，保留扰动标签便于分层抽样 |
| 在线 DAgger | 给 Student 实际访问状态打标签 | 学习真实失跟所需，近端错误域与 Gait 大量重叠 | 保留，用来源标记覆盖故障前的阶段衔接 |
| Teacher Reference RSI | 快速到达规范任务阶段 | 与 Student 真实初态覆盖互补 | 保留出生＋Teacher Reference 的简单组合 |
| Student Visited / Failure RSI | 访问真实中间态及可纠偏难例 | 动态访问和练习已验证，重复次数与闭环掌握不同步 | 统一物理库的数据结构，用任务阶段、严重度和 Teacher 验证决定可初始化集合 |
| Gait Recovery Window | 增加首摆与时序样本 | 是在线环的标签子集，与持久化纠偏重叠 | 作为同一在线数据源中的阶段标签 |
| Teacher Recovery Branch | 验证快照并执行真实恢复 | 早期纠偏与不可恢复分界测得 | 保留为离线审计和困难数据准入工具，优先验证真实衔接偏差 |
| Persistent Replay | 反复监督同一难例，保留纠偏轨迹 | 解决监督行留存和曝光。过度集中易偏离全任务访问分布 | 合并到一个有界的纠偏库，按访问阶段和当前覆盖缺口维护 |
| Anchor Replay | 保留历史技能标签 | 误差下降同期实际旧技能退化。与在线历史保留功能重叠 | 将少量固定历史探针保留为审计资产，训练是否单设 Anchor 由独立同预算实验决定 |

推荐以 **固定专家底座 + Student 实访纠偏** 作为两类训练职责，物理快照只负责初态和 Teacher 可恢复性核验。把步态、抓取、运输、投放、撤离和次球入口作为标签，用同一个可追溯数据器，先测状态分布缺口再分配纠偏权重。对齐的离线实验先固定数据与步数，使用参考混合与独立纠偏均值对照。在线前用固定初态、真实连续任务入口和出生验证三层检查，分别验收已有技能与新技能。根据相同布局的交接失败位置收集 Teacher 可恢复的真实 Student 轨迹。若冻结架构仍无法同时通过这些检查，再依据精确的状态对照消融可部署的接触或记忆信息。

## 11. 六个问题的结论

1. **可部署 Condition。** 现有信息足以学会测试的八个固定困难窗口，并支持从部分陌生验证转向入口恢复。完整长时序的充分性尚未证明。参考未来会改变 Teacher 动作，当前实验无法判定这部分动作差异在部署端是否普遍可判别。
2. **Teacher 监督覆盖。** 干净轨迹、固定难例以及部分早期偏差覆盖良好。真实交接与闭环从原缓存扩散，拖地后的可恢复范围变窄，后期严重失跟标签不总能产生对应原窗口的有效恢复。
3. **网络能力。** 冻结 Decoder 的既有 Prior 可同时恢复八个固定难例。完整技能共同保持仍未建立。直接动作短对照和解冻对照不支持立即换掉 CVAE。
4. **优化。** 监督确实进入参数并降低固定误差。独立调权改变学习速度和首摆拟合，D 改善固定闭环。当前多源流式训练还无法稳定将监督转化为完整任务能力。
5. **旧技能与衔接。** 旧技能退化有相同初态和相同完整验证的对照证据。抓取与撤离后的状态分布，以及出转向后的接近精度，都需要在连续任务中验收。
6. **系统复杂度。** 保留可核验的基础专家、真实 DAgger、出生及参考 RSI 和 Teacher 可恢复性检查。把困难样本的多个标签、缓冲池和额外配额收拢为可审计的职责分工，再用匹配预算验证哪些配额有独立收益。

本轮实际只执行离线诊断学习和只读物理评测，48 项相关回归测试通过。所有新代码位于诊断脚本。正式训练入口、旧 checkpoints 和 Teacher 权重保留原资产。

## 12. 复现命令和资产

在实验主机的仓库根目录执行。为复跑指定新的 `run`，各阶段均写入独立审计目录。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
py=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
base=logs/m1_multiball
teacher_run="$base/cvae_teacher_transfer_20261228_104101"
expert_run="$base/cvae_student_adaptive_20261228_162612"
recovery_run="$base/cvae_student_persistent_recovery_20261230_1030"
origin="$base/cvae_student_gait_recovery_20261229_000000/train/checkpoint_00030499/state.pt"
dynamic="$base/cvae_student_dynamic_rsi_training_20261229_201603/restart_20261230_000000/train/checkpoint_00051162/state.pt"
best="$recovery_run/train/checkpoint_00032728/state.pt"
final="$recovery_run/train/checkpoint_00033662/state.pt"
local_run="$base/cvae_student_local_learning_20261230_092618"
run="$base/cvae_distillation_audit_repro"
result="$run/figures"
shared=(--controller "$base/ppo_b120.QMkruPLP/train/teacher_1300.pt"
  --clean "$teacher_run/catalog" --teacher "$teacher_run/rl/best/teacher.pt"
  --historical "$origin" --dynamic "$dynamic" --best "$best" --final "$final"
  --diagnosis "$local_run" --output "$run")
expert=(--normal "$expert_run/normal/alignment" --disturbed "$expert_run/disturbed")

"$py" scripts/audit_m1_distillation.py prepare "${shared[@]}" "${expert[@]}"
"$py" scripts/audit_m1_distillation.py fit "${shared[@]}" "${expert[@]}"
"$py" scripts/audit_m1_distillation_physics.py archives "${shared[@]}"
"$py" scripts/audit_m1_distillation_physics.py fit "${shared[@]}"
# 本轮 C 的物理对照触发的额外诊断
"$py" scripts/audit_m1_distillation.py extra "${shared[@]}" "${expert[@]}"
"$py" scripts/audit_m1_distillation_physics.py extra "${shared[@]}" --steps 3000
"$py" scripts/audit_m1_distillation_physics.py posterior "${shared[@]}" "${expert[@]}"
"$py" scripts/audit_m1_distillation_handoffs.py tasks "${shared[@]}" --candidate C3000
"$py" scripts/audit_m1_distillation_physics.py tasks "${shared[@]}" --candidate C3000
"$py" scripts/summarize_m1_distillation_audit.py --run "$run" --output "$result" \
  --formal-log "$recovery_run/train/training.jsonl"
"$py" -m pytest -q tests/test_m1_student_{recovery_replay,rsi,dagger}.py \
  tests/test_m1_cvae_command_latent.py tests/test_m1_tracking_validity.py
```

本轮实际根目录为 `/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/cvae_distillation_audit_20261230_211659`。

| 产物 | 路径 |
| --- | --- |
| 固定数据与共享抽样顺序 | `fixed.pt`、`sample_order.pt`、`assets.json` |
| 三主组 Prior | `{A,B,C}/step_{0000,0500,1500,3000}.pt` |
| 交替与架构对照 | `{D,decoder,direct}/step_{0000,0500,1500,3000}.pt` |
| 唯一新增完整验证的策略 | `C/step_3000.pt` |
| 前轮局部策略与数据 | `$local_run/{A,B}/step_3000.pt`、`$local_run/{dataset,cases}.pt` |
| 验证出生与同状态接管的逐帧动作 | `handoffs/{birth_*,live_*,archived_*}/*.npz` |
| 完整验证逐场结果 | `physics_tasks/birth20.json` |
| 审计报告原始测量包 | [raw.json.gz](results/m1_teacher_student_distillation_audit/raw.json.gz) |

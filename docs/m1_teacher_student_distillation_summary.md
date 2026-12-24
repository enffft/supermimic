# M1 Teacher–Student 在线蒸馏说明与闭环对照

本说明对应当前仓库分支 `feat/sugarv2-m1-student`。当前推荐的 Student 是历史 C Teacher 配套训练得到的 Best5220，而不是迁移到阶段 2 Teacher 后的最新 Student。原因是 Best5220 在保留测试布局上达到 69/100 完整任务成功，投放 167/250。最新 Teacher Student 的独立测试为 29/100，当前不作为推荐策略。

## 1. 当前采用的 Teacher–Student 组合

| 组件 | 实际文件 | 作用 |
|---|---|---|
| C Teacher | `logs/m1_multiball/tracking_only_reward.yhbSXyol/C/final/teacher.pt` | 生成 latent、运动目标和参考夹爪目标 |
| 推荐 Student | `logs/m1_multiball/student_dagger_formal_20261221_144416/train/best.pt` | 部署时只读取本体历史、Task 和 Command |
| 推荐 Student 完整状态 | `logs/m1_multiball/student_dagger_formal_20261221_144416/train/checkpoint_00005220/state.pt` | 可恢复 Optimizer、Replay、物理环境、历史和 RNG |
| Controller | `logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt` | 既有执行与归一化合同 |
| Motion Bank | `logs/m1_multiball/student_bc.VE5O70DU/demos` | 训练参考轨迹与任务几何 |
| Physical RSI | `logs/m1_multiball/student_dagger_formal_20261221_144416/pool` | Teacher 真实物理闭环产生的状态快照 |

C Teacher 的 SHA256 是 `bb883aec855d073188b04d56907ccac6561a671304811249e9fc95b7d9439bfa`。Teacher、Student Decoder、PD 执行和归一化参数在训练期间冻结。Student 只训练 Latent Encoder 和独立 Jaw Head。

## 2. Teacher 如何工作

Teacher 使用未来参考运动和显式命令。Reference Encoder 将当前控制帧对应的未来参考特征与 6D Command 编码成 64D latent。Action Decoder 同时读取机器人观测历史、4D Task、6D Command 和 latent，输出全身运动目标。

Teacher 的部署与训练执行合同如下。

- 历史观测为 10 帧本体历史，每帧 78 维。
- Task 为当前任务目标的相对位置和任务模式。
- Command 为 `[vx, vy, wz, tcp_body_x, tcp_body_y, tcp_body_z]`，沿用 Teacher 的坐标系和归一化。
- Decoder 生成腿部关节位置、轮部速度、机械臂关节位置以及夹爪控制所需的运动输出。
- 腿、轮、机械臂和夹爪目标经过现有 SI 到 Motor23 映射，最后由纯 PD 执行。
- Teacher 的 jaw 标签调用 `reference_jaw(command_frame)`，使用最终实际执行的参考夹爪位置目标。

辅助抓取始终开启。辅助逻辑只在原有几何、PLACE Gate、球高度和连续打开条件满足时建立或释放 CONNECT。训练和评测没有通过放宽辅助抓取或释放判据来增加成功率。

## 3. Student 网络和部署输入

Student 不接收完整参考轨迹、未来参考帧、Teacher latent、参考 clip 或参考时间索引。

Student 的部署输入只有以下内容。

1. 10×78 本体观测历史，其中包含实际上一时刻 Motor23 执行历史。
2. 4D 当前任务目标和任务模式。
3. 6D 显式 Command。

Student Latent Encoder 是重新初始化的 MLP，结构为 512 → 256 → 128 → 64。64D 输出使用与 Teacher 合同一致的 latent 范围。冻结的 C Teacher Action Decoder 接收 Student latent，生成腿、轮和机械臂运动目标。

Student 另有一个独立的轻量 Jaw Head。Jaw Head 读取 Student 自身的可部署特征和 latent，只输出夹爪位置目标。它不输出力矩，也不接收参考夹爪覆盖。Teacher 的参考 jaw 仅作为训练标签和诊断 Oracle 模式使用。

冻结 Decoder 仍然允许反向传播。Action Loss 的梯度经过 Decoder 回到 Student Encoder，因此 Student 训练的是能够产生正确运动目标的 latent，而不是直接拟合未经映射的 logits。

## 4. 在线 DAgger 数据流

训练没有独立离线 BC 预训练。每个采集控制步执行以下流程。

1. 物理环境先提供 Student 当前真实 qpos、qvel、球状态、Gate、参考 clip/frame 和上一实际动作。
2. 根据控制前的同一物理状态构造 Observation History、Task 和 Command。
3. Student 根据允许的三类输入产生 latent、运动目标和自主 jaw。
4. 冻结 Teacher 在同一物理状态、同一历史、同一 Task、同一 Command、同一参考时钟上查询 expert latent、运动目标和参考 jaw 标签。Teacher 额外读取未来参考，只用于生成标签。
5. 物理环境执行 Student 的实际动作。Teacher Execution Probability 为 0，因此正式 Student 训练没有 Teacher 接管。
6. 只有物理状态、MuJoCo warning、native reset 和执行控制均有效的转移写入 Replay。有限任务终止转移保留有效监督标签，NaN 和物理异常样本排除。
7. GPU 从 Replay 取批量样本更新 Encoder 和 Jaw Head，Teacher 和 Decoder 仍保持 eval 与冻结。

默认训练配置为 1024 个环境、每个采集块 8 步、每块 4 次更新、batch 2048、AdamW 学习率 3e-4、在线 Replay 容量 131072、梯度裁剪 1.0。131072 条容量在 1024×8 的采集规模下大约覆盖最近16个 Block。

## 5. RSI 和困难片段

Physical RSI 不是运动学直接初始化。先让冻结 Teacher 在训练 Motion Bank 上完成真实 MuJoCo 闭环，再保存有效物理快照。快照包含机器人和球的 qpos/qvel、Motor23 历史、Observation History、Reference、Gate、CONNECT 状态、辅助抓取状态和任务计时器。

初始化来源为：

- 30% 完整任务出生状态。
- 30% 均匀 Physical RSI 状态。
- 40% Difficult Starts 困难片段。

严重跌倒、NaN、MuJoCo 数值异常和不可恢复状态不进入池。轻度偏离保留给 DAgger 学习纠错，严重偏离持续超过阈值才终止。

在阶段感知版本中，Replay 采样仍以普通 Online 数据为主，同时从有效转移中抽取关键操作窗口。

- 85% 普通 Online 样本。
- 10% 抓取前和抓取窗口。
- 5% 抬升与释放窗口。

普通 Online 部分继续使用 50% 近期样本和 50% 全 Online Replay。抓取和抬升/释放候选采用同一参考帧重复数的反频率权重、无放回采样和两个专项集合互斥。历史 Anchor Replay 的20%对照实验已经完成，但完整成功从 Best5220 的12/16降到4/16，因此没有进入正式续训。

## 6. 蒸馏损失

动作监督先按物理动作范围归一化，再分组三项平均。

[
L_{mathrm{action}} =

rac{L_{mathrm{leg}}+L_{mathrm{wheel}}+L_{mathrm{arm}}}{3}
]

总损失为：

[
L =
L_{mathrm{action}}
+ 0.1L_{mathrm{latent}}
+ L_{mathrm{jaw}}
]

其中 latent Loss 是 Student latent 与 Teacher Reference Encoder latent 的 MSE，jaw Loss 是 Student 夹爪目标与最终实际 Teacher jaw 标签的误差。日志同时记录各动作组、latent、jaw、阶段分布和梯度范数。

已有固定输入诊断显示，当前新 Teacher 下加权 latent/action 梯度比约为 0.60–1.72，采样阶段中两者余弦为正。两组131 Block的 Action-only 消融没有提高完整任务成功率，因此当前没有移除 latent Loss，也没有解冻 Decoder。

## 7. 最佳 Student 的闭环能力

Best5220 的历史独立测试结果如下。

| 指标 | 结果 |
|---|---:|
| 完整任务成功 | 69/100 |
| 总投放 | 167/250 |
| 首球捕获 | 79/100 |
| 首球抬升 | 78/100 |
| 首球成功投放 | 78/100 |
| 跌倒 | 0 |

Best5220 的主要能力已经形成在接近、抓取、抬升、持球运输、篮筐对准和投放的连续闭环。固定16场重新评估为12/16完整成功、26球投放。旧 Student 在首球抬升后通常能够完成投放，运输和释放能力明显强于迁移到新 Teacher 后的 Student。

## 8. 当前最主要的失败位置

Best5220 的100场失败统计中，主要失败是抓取等待超时，共25场。另有4场掉球和2场投放等待超时。首球捕获79场、首球抬升78场，说明失败主要集中在抓取几何与时间重合，而不是已经成功持球后的基本运输能力。

已记录的物理证据显示，抓取失败通常由以下因素共同构成。

- TCP 没有在参考闭合窗口内稳定进入球的捕获半径。
- TCP 与球的相对位置虽然短暂满足几何条件，但夹爪闭合命令没有在同一时间窗口到达。
- 某些失败中，Student 运动轨迹的累积偏差使“可捕获几何窗口”和“夹爪闭合窗口”完全错开。
- 场景352的第二球诊断中，整段自主 jaw 轨迹没有几何合格与闭合同步的交集。Reference Jaw 对照能够改善该场景，说明夹爪时序参与失败，但上游 TCP 运动偏差仍然是重要因素。
- 少量运输和释放失败仍会发生，但在 Best5220 中不是主要统计来源。

最新阶段2 Teacher Student 的失败模式不同。它在首球捕获和抬升上可以达到93/100，却有33次掉球，其中31次发生在首次投放前。代表性案例中，TCP 和底盘在参考释放时刻尚未进入合法篮筐区域，释放命令随后触发了区域外 CONNECT 解约束。这个较弱的最新 Student 不能代表当前推荐 Best5220，但说明更换 Teacher latent/Decoder 合同会把主要失败从“抓取窗口错位”转移到“持球运输和释放前纠偏不足”。

## 9. Teacher–Student 并排视频

以下视频均来自真实 MuJoCo 闭环回放。左侧是旧 C Teacher，右侧是推荐 Student Best5220。两侧使用同一个 validation layout、相同出生任务和原有辅助抓取协议，分别进行独立闭环执行。视频不是固定动作标签的开环播放。画面使用 4 个控制步对应 1 个视频帧，仿真控制频率 50 Hz。

- [相同任务且两者成功：validation episode 741](/home/yifeiy/ws_supermimic_sugarv2/docs/results/m1_teacher_student_side_by_side/episode_741_both_success.mp4)

  Teacher 和 Student 都完成2球任务，均为 task_completed。

- [Teacher 成功、Student 失败：validation episode 789](/home/yifeiy/ws_supermimic_sugarv2/docs/results/m1_teacher_student_side_by_side/episode_789_teacher_success_student_failure.mp4)

  Teacher 完成4球任务。Student 在第一个球的 grasp_end_timeout 结束，投放数为0。该案例直接展示了推荐 Student 当前最常见的抓取窗口失败。

视频记录和逐场结果见 [videos.json](results/m1_teacher_student_side_by_side/videos.json)。视频来源为 [物理回放目录](../logs/m1_multiball/student_distillation_audit_20261222_134705/physical/)。

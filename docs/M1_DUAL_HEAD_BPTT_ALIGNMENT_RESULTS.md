# M1 双 Head Teacher 的 BPTT 对齐实验

基线提交 `bd0af4d`，学习器实现 `1a075e8`。阶段 A、B、C 都以旧运行 `train/wm_030min.pt` 中尚未更新的监督 Actor 为起点。训练在 RTX 4070 12 GB、UniLab MuJoCo 与 `go2_unilab` 中运行，分布为 1000 条 Motion Bank 的随机 1–4 球任务。主评测使用原来的固定 20 场与随机 40 场、完整出生、确定性动作和持球辅助。训练物理采样关闭辅助。报告末尾另列无辅助持球和运输诊断。[原训练结果](M1_DUAL_HEAD_TRAINING_RESULTS.md) · [退化专项诊断](M1_DUAL_HEAD_RL_REGRESSION_DIAGNOSIS.md)

## 结论

- **完整对齐方案未保住抓取。** 监督 Actor 在固定集抬升 15/20。C 阶段约 5、10、15、30 分钟分别是 14、10、5、0 场，最终随机集也从 30/40 降到 0/40。训练在 30 分钟快照后结束。
- **Critic 修复有独立收益，仍不足以稳定训练。** 截断了上一执行动作进入 bootstrap 的直接反传路径。只改 Critic 的 A 阶段中途降到 8/20，结束回到 14/20，留出起点上的价值 RMSE 降到 245.4。C 的价值梯度一度约为奖励梯度的 2–3 倍，且 Torque Head 与奖励梯度持续存在方向冲突。
- **结构化 WM 消除了 TCP 与关节状态的运动学不一致，动作响应仍失准。** 预热结束时，腿和机械臂的一步响应幅值约为真实扰动的 7% 和 3%，四步机械臂方向余弦为负。C 结束时 32 步 TCP 和球位置的预测误差进一步扩大。
- **先验损失开始提供恢复梯度，但未约束住累计漂移。** C 在同一批监督留出数据上的归一化力矩 MSE 从 0.000764 升到 0.1348。最接近历史 7 分钟的真实控制步数处，C 为 0/20，历史为 8/20，A 邻近快照为 8/20 与 14/20。此次单种子实验无法单独归因给 horizon、WM、Critic 或先验权重。[逐场配对数据](results/m1_dual_head_bptt_alignment/paired_physics.csv)

## 实现与官方对照

| 项目 | 官方 SuperMimic | 本轮 M1 |
|---|---|---|
| Critic 条件 | 状态表示、WM 任务目标和模拟器上下文 | 物理观测、参考与目标、规范化 Gate 及参考阶段，409 维。上一实际执行动作只在 Actor bootstrap 的输入处截断梯度 |
| Actor 优化 | 冻结 WM 和 Critic 参数，32 步 BPTT，折扣奖励与生存掩码加终端价值 | 采用相同主路径，保留 M1 换球 bootstrap。A 使用 H=4 的旧目标尺度，C 使用 H=32 并除以 H，再加先验损失 |
| Critic 优化 | 想象 GAE，目标和终端价值用奖励界限裁剪 | 真实物理和想象 GAE 各占 50% 的损失权重。每轮固定目标，5 epoch × 4 minibatch，Adam 2e-4 |
| 模型表示 | 广义坐标，从速度更新积分状态，并用 FK 推导连杆状态 | 根速度和关节速度积分，可微 Piper TCP 位置、姿态和速度，轮角沿用物理状态的零占位。球与接触由模型预测 |
| Replay | 1000 帧，replay ratio 16 | B/C 共 2,048,000 个实时槽位，比例 16。WM 窗口 75% 实时、12.5% 监督 Actor 和 12.5% C1 固定池 |
| 网络和批量 | WM 2048 宽，H=8，policy H=32 | WM 1024×3、H=8，有效批量 2048、microbatch 512，每轮 10 次。Actor 有效批量 4096、microbatch 1024，Adam 2e-5、β₂=.95 |
| Actor 先验 | 官方锚点辅助损失作用于 reference encoder latent | 完整冻结监督网络，在固定监督物理起点锚定 Action 和 Torque 输出。两个归一化 MSE 的初始系数各为 0.1 |

官方 Critic 条件没有 Actor 的动作历史通道，本轮保留其对真实价值拟合的信息量，并在 Actor 目标中隔离直接梯度路径。两个复现同样用分开的 Critic 输入、折扣与生存掩码，从已分离的 GAE targets 拟合价值。除以 H 的损失尺度与两个复现一致。5×4 批次每轮合计 20 次 Critic step。当前全部正奖励项之和的上界为 28.8，γ=.99 时价值上界为 2880。真实 GAE 在实际终止处截断，在普通采样块末使用真实下一状态价值，换球继续沿真实新目标。想象无法推进到正确的下一球物理状态，因此在换球边界使用新目标 Critic bootstrap 后结束当前序列。离散 Gate 无梯度，动作平滑奖励和 Actor 的历史动作递归保持可微。[官方 PolicyLearner](https://github.com/HybridRobotics/supermimic/blob/278681ec185fe031a30c63b17cd6ca0eb9102f1b/src/supermimic/learners/policy_learner.py) · [官方 WM Learner](https://github.com/HybridRobotics/supermimic/blob/278681ec185fe031a30c63b17cd6ca0eb9102f1b/src/supermimic/learners/wm_learner.py) · [官方 Learner 工具](https://github.com/HybridRobotics/supermimic/blob/278681ec185fe031a30c63b17cd6ca0eb9102f1b/src/supermimic/learners/learner_utils.py) · [官方 WM 环境](https://github.com/HybridRobotics/supermimic/blob/278681ec185fe031a30c63b17cd6ca0eb9102f1b/src/supermimic/envs/world_model_env.py) · [官方表示](https://github.com/HybridRobotics/supermimic/blob/278681ec185fe031a30c63b17cd6ca0eb9102f1b/src/supermimic/representations.py) · [官方 Runner](https://github.com/HybridRobotics/supermimic/blob/278681ec185fe031a30c63b17cd6ca0eb9102f1b/src/supermimic/runners/supermimic_runner.py) · [CuboiLeo 复现](https://github.com/CuboiLeo/SuperMimic-Reproduced/tree/3602aed6a397b3202ac052d688d47300f443a3ea/src/supermimic) · [NJU 复现](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/tree/f8f60d7bbdba68468c050ef100af02d752ca238e/src/supermimic)

| 文件 | 改动 |
|---|---|
| `dynamic_reference.py`、`dynamic_dual_head.py` | 独立 Critic 条件，按 Gate 计时上限和参考阶段归一化，旧 398 维模型仍可读取 |
| `dynamic_learning.py`、`dynamic_train.py` | 真实和想象 GAE 混合拟合、低频梯度诊断、先验保持和分阶段训练 |
| `dynamic_kinematics.py`、`g1_fk.py` | 复用 MuJoCo 模型的刚体变换常量，Torch 沿底盘到 TCP 的链计算 FK 和刚体速度传播 |
| `dynamic_execution.py`、`dynamic_exploration.py` | 分组 SI 干预先经过原位置、力矩与夹爪限幅，再生成一致的 `exec41` 和 `motor23` |
| `dynamic_wm_probe.py` | 在同一物理状态上给腿、轮、臂、爪做小幅及中幅正负干预 |

## 阶段 A · 仅 Critic 修复

旧预热 WM 及优化器从旧检查点加载，新 Critic 预拟合 20 步，之后用旧 H=4 和 192 帧 Replay 训练。共 **1,376,256** 个新物理步和 **133** 次 Actor 更新，耗时 **10.81 分钟**，吞吐 2,123 步/秒，训练进程 CUDA peak reserved 2,262 MiB。WM 更新 1,340 次，Critic 更新 2,680 次，含一次 20 步预拟合。历史 7.02、15.11 和 30.13 分钟的快照自 Actor 解冻以来分别经历 1,130,496、2,408,448 和 4,767,744 个真实控制步。[阶段 A 配置](../configs/m1_supermimic_dual_head_critic_only.yaml) · [阶段 A 汇总](results/m1_dual_head_bptt_alignment/stage_a_summary.json)

| 固定集有辅助 | 首球双指接触 | 首球抬升 | 持球 ≥2 s | 持球 ≥5 s | 运抵框上方 | 投放 | 完整成功 |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | 16/20 | 16/20 | 16/20 | 16/20 | 2/20 | 2/20 | 2/20 |
| 监督 Actor | 16/20 | 15/20 | 15/20 | 15/20 | 2/20 | 2/20 | 2/20 |
| 历史 RL 7 分钟 | 16/20 | 8/20 | 8/20 | 8/20 | 0/20 | 0/20 | 0/20 |
| 历史 RL 15 分钟 | 8/20 | 1/20 | 1/20 | 1/20 | 0/20 | 0/20 | 0/20 |
| 历史 RL 30 分钟 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| A · 688,128 步 | 8/20 | 8/20 | 8/20 | 8/20 | 1/20 | 1/20 | 1/20 |
| A · 1,032,192 步 | 9/20 | 8/20 | 8/20 | 8/20 | 1/20 | 0/20 | 0/20 |
| A · 1,376,256 步 | 14/20 | 14/20 | 14/20 | 14/20 | 2/20 | 0/20 | 0/20 |

A 中段退化后回升。与历史 7 分钟最接近的物理步数处均为 8/20 抬升，A 末尾回到 14/20。投放和完整任务仍低于共同起点。固定 20 场中的同一批 **75** 个无辅助物理起点上，新 Critic 的折扣回报 RMSE 从 A 中段 278.9 降到 A 结束的 245.4，Spearman 从 +0.624 升至 +0.737。旧预热 Critic 的同批 RMSE 为 948.1，相关 +0.358，历史 RL 7 分钟为 421.7 和 −0.329。真实 GAE、输入拆分和重新拟合共同变化，校准差异属于整套 Critic 改动的观测结果。[价值校准逐起点数据](results/m1_dual_head_bptt_alignment/critic_calibration_a.json)

自动微分测试对同一输入验证了 bootstrap 前向数值相同，上一执行动作梯度被切断，物理状态仍可反传。A 的低频诊断在第 22 个采样块测到 Action、Torque、主干的终端价值/奖励梯度范数比分别为 43.88、36.26、30.66。第 26 块分别为 21.97、50.28、37.72。价值梯度依然可以沿模型状态和生存掩码主导更新。该采样统计与历史固定状态探针的批次构成不同。

在同一批 30,526 条 C1 监督留出样本上，Torque 的归一化 MSE 从监督 Actor 的 0.000764 增到 A 中段的 0.0473 和 A 末尾的 0.1323。历史 7 分钟为 0.1315。A 末尾真实回放的力矩饱和率为 0.0068%。工程上的直接梯度修复与价值校准改善，仍伴随明显的动力学标签漂移。[学习时间线](results/m1_dual_head_bptt_alignment/stage_a_learning.csv)

## 阶段 B · 新模型和物理预热

旧 WM 在预留的 C1 物理回放上的 TCP–FK 不一致由 1 步 0.753 mm 增到 32 步 15.986 mm。旧 WM 的关节 1 步积分残差 RMS 约 0.00121，真实状态约 0.00042，按关节原生单位汇总并排除轮角。TCP 的真实位置与 FK 之间约 0.00022 mm。改用结构化 WM 后从随机 WM 权重预热，监督 Actor 完全冻结。两个固定数据池各记录 49,152 个控制步，监督 Actor 和 C1 分别有 41 和 45 次抬升、5,613 和 6,023 个双指帧、4,072 和 4,376 个双指运输段帧，两池均无投放。

固定池与实时 Replay 的每条 WM 窗口均用终止和多球切换掩码截断。固定池来自训练库，预留 C1 轨迹的场景哈希与整份 Motion Bank 和监督切分交叉核验。预热扰动每 8 步触发一次，保留四分之一无干预环境，每个触发环境仅对一个控制组施加正负扰动。腿和臂的扰动为 0.003/0.012 rad、轮为 0.04/0.16 rad/s、单指开度为 0.30/1.20 mm。真实记录保留最终物理控制。C 使用原温和 AR(1)。[完整配置](../configs/m1_supermimic_dual_head_bptt_aligned.yaml)

实际预热 30.52 分钟，采集 1,966,080 个真实控制步，完成 1,920 个 WM optimizer step。Critic 预拟合额外完成 20 步，Actor 更新为 0，权重与共同起点逐张量一致。训练进程的 CUDA 峰值保留显存为 4,030 MiB，实时 Replay 分配 2,258,944,000 字节。可见的 WM 训练损失由首块 0.06253 降至末块 0.01195。[预热检查点摘要](results/m1_dual_head_bptt_alignment/stage_bc_checkpoints.json) · [学习时间线](results/m1_dual_head_bptt_alignment/stage_bc_learning.csv)

### 同一批物理轨迹的预测误差

| WM | TCP RMSE 1 / 4 / 8 / 16 / 32 步，mm | 32 步底盘位置 RMSE，mm | 32 步球位置 RMSE，mm |
|---|---|---:|---:|
| 旧预热 WM | 0.28 / 1.26 / 2.76 / 5.40 / 10.05 | 4.17 | 17.36 |
| 新 WM 初始化 | 0.38 / 4.53 / 15.08 / 43.89 / 96.82 | 23.63 | 59.66 |
| B 结束 | 0.18 / 1.52 / 3.86 / 7.45 / 13.84 | 5.77 | 18.26 |
| C 结束 | 0.18 / 1.41 / 3.59 / 7.87 / 17.33 | 6.31 | 28.42 |

B 结束时，预测关节的 32 步末次积分残差约为 3.8×10⁻⁸，TCP–FK 偏差在报告精度内为 0。相同起点和已记录动作下，新 WM 的一步 TCP 误差低于旧 WM，4–32 步误差仍较高。C 结束后，32 步球位置误差较 B 增加了约 10 mm。8 步双指接触召回率、精确率和接触脱离命中分别为旧 WM 99.27%、98.78%、7/8，B 的 100%、96.57%、0/8，以及 C 的 99.76%、99.03%、5/8。脱离事件稀少，召回率主要反映持续接触帧。球体误差按留出轨迹统计。[旧 WM 留出验证](results/m1_dual_head_bptt_alignment/wm_previous_heldout.json) · [新 WM 留出验证](results/m1_dual_head_bptt_alignment/wm_aligned_heldout.json)

### 改变动作后的物理响应

各格为中幅正负配对扰动在可用任务阶段上的中位数，按「幅值增益 / 方向余弦」呈现。增益使用 WM 与 MuJoCo 响应范数之比。小幅扰动和逐阶段符号一致率收录在原始验证数据中。

| 控制组 | 旧 WM 1 步 | B 结束 1 步 | C 结束 1 步 | 旧 WM 4 步 | B 结束 4 步 | C 结束 4 步 |
|---|---|---|---|---|---|---|
| 腿 | .073 / .141 | .074 / .265 | .131 / .285 | .088 / .407 | .083 / −.018 | .148 / .100 |
| 轮 | .400 / .891 | .426 / .897 | .418 / .928 | 3.192 / .738 | 3.155 / .732 | 3.034 / .739 |
| 臂 | .043 / .058 | .034 / .814 | .052 / .592 | .094 / −.024 | .076 / −.179 | .134 / .044 |
| 爪 | 2.187 / .962 | 2.831 / 1.000 | 2.850 / 1.000 | 1.881 / .886 | 2.486 / .821 | .646 / −.121 |

B 改善了机械臂一步响应方向，幅值误差依然很大，四步方向误差仍在。C 末尾腿和机械臂幅值有所回升，轮和爪存在明显的幅值高估或方向错误。闭环优化所需的动作导数与记录轨迹上的位置预测精度，在这组数据上是两项不同的能力。[分组正负扰动数据](results/m1_dual_head_bptt_alignment/wm_aligned_heldout.json)

## 阶段 C · 32 步联合训练

12 GB CUDA 上完成一次足尺寸 H=32 × 4096 的执行、反传和单次 Actor step，四次 microbatch 后 Encoder、共享主干和两个 Head 的权重均改变。独立烟测峰值 2,294 MiB，隔离训练步测量含低频梯度诊断为 20.73 秒。冻结监督锚点初次与 Actor 输出完全相同，初始保持损失和梯度为零。归一化 Action 尺度对应各组残差的原尺度，Torque 用站立参数化的逐关节 residual scale。[完整批量烟测](results/m1_dual_head_bptt_alignment/h32_cuda_smoke.json)

预热后按用户要求结束进程并释放 GPU。C 通过 B 的检查点恢复 WM、Critic、Actor 和优化器，重建实时 Replay、物理环境和固定池，直接进入联合训练。30 分钟档案在 **31.03 分钟**的采样块边界写入，新增 **1,179,648** 个真实控制步，完成 **115** 次 Actor、**1,150** 次 WM 与 **2,300** 次 Critic 更新。完整进程峰值保留显存 **6,146 MiB**，约 **657 步/秒**。信号到达后额外采集一块 49,152 步，Actor、Critic、WM 与 30 分钟档案逐张量相同。以档案为正式终点统计。[检查点和计时](results/m1_dual_head_bptt_alignment/stage_bc_checkpoints.json) · [重建的固定池](results/m1_dual_head_bptt_alignment/fixed_replay_c.json)

### 辅助条件下的真实闭环评测

各计数列的单位为场。首球抬升要求真实物理事件，随后才会触发辅助。持球、运抵框上方和投放统计该场任意球，完整成功要求完成整场。

| 策略 | C 阶段新增真实步 | Actor 更新 | 首球双指 | 首球抬升 | 持球 ≥2 s / ≥5 s | 运抵框上方 | 投放 / 完整成功 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 监督 Actor | 0 | 0 | 16/20 | 15/20 | 15 / 15 | 2 | 2 / 2 |
| C 5.22 分钟 | 196,608 | 19 | 15/20 | 14/20 | 14 / 14 | 1 | 1 / 1 |
| C 10.32 分钟 | 393,216 | 38 | 13/20 | 10/20 | 10 / 10 | 0 | 0 / 0 |
| C 15.43 分钟 | 589,824 | 57 | 16/20 | 5/20 | 5 / 5 | 0 | 0 / 0 |
| C 31.03 分钟 | 1,179,648 | 115 | 1/20 | 0/20 | 0 / 0 | 0 | 0 / 0 |

在 15 分钟快照上，16 场有双指接触、只有 5 场抬升，说明此时仍能接触的场景中已经出现抬升失败。最终接触也退化。固定集从监督到 C 末尾，TCP 全段 RMSE 由 14.5 cm 降到 11.1 cm，但最近 TCP–球心距离中位数由 1.12 cm 升到 4.93 cm，底盘 XY RMSE 由 11.2 cm 升到 12.7 cm，轮心 RMSE 由 1.35 cm 升到 1.39 cm。全段参考跟踪与抓取对中测量不同，且全段 RMSE 受提前终止和等待阶段影响。[逐场结果与跟踪](results/m1_dual_head_bptt_alignment/paired_physics.csv)

| 随机 40 场，有辅助 | 首球双指 | 首球抬升 | 持球 ≥2 s / ≥5 s | 运抵框上方 | 投放 / 完整成功 |
|---|---:|---:|---:|---:|---:|
| C1 | 33 | 31 | 31 / 31 | 4 | 4 / 4 |
| 监督 Actor | 31 | 30 | 30 / 30 | 2 | 2 / 2 |
| C 31.03 分钟 | 6 | 0 | 0 / 0 | 0 | 0 / 0 |

无辅助的补充回放中，监督 Actor 在固定和随机集分别抬升 15/20 与 30/40，持球至少 2 秒分别为 11/20 与 22/40。两集合计持球 5 秒、运抵框上方、投放和完整成功均为 0。C 末尾在两集的抬升和各项后续任务指标均为 0。按原先的延长条件，本次结束于 30 分钟里程碑。[评测汇总](results/m1_dual_head_bptt_alignment/paired_physics_summary.json)

### 价值校准、反传来源和先验漂移

同一批 75 个无辅助监督物理起点上，B 预拟合后以及 C 5、15、30 分钟的回报 RMSE 分别为 950.3、605.3、309.2、454.3，Spearman 分别为 −.274、−.245、+.415、−.241。C 中期拟合排名有改善，最终排序转负，结果弱于 A 结束时的 RMSE 245.4 和 Spearman +.737。该评估使用相同轨迹的真实折扣回报，对 C 末期策略而言属于分布外诊断。[Critic 逐起点校准](results/m1_dual_head_bptt_alignment/critic_calibration_c.json)

| C 采样诊断时刻 | Action 价值/奖励梯度比 | Torque 价值/奖励梯度比 | 主干价值/奖励梯度比 | Torque 方向余弦 | 加权先验梯度范数 |
|---|---:|---:|---:|---:|---:|
| 6.60 分钟 | .79 | .59 | .48 | −.14 | .0085 |
| 11.70 分钟 | 2.86 | 2.67 | 2.71 | −.54 | .0253 |
| 16.80 分钟 | 2.87 | 2.33 | 1.58 | −.65 | .0536 |
| 28.38 分钟 | 2.12 | 1.86 | 1.48 | −.13 | .0866 |

终端价值反传已绕开上一动作的直接输入。经过 WM 和生存掩码的梯度依然能主导更新。以 28.38 分钟诊断为例，Action 与 Torque 的价值梯度范数在除以 H=32 后分别约 6.85 和 4.23，加权先验全网络范数约 0.087。梯度统计使用不同的诊断批次和参数分组，可比较数量级。31 分钟块内，两头和 Encoder、主干均有实际权重更新。训练采集的平均真实奖励由 C 首块 8.98 降至 30 分钟档案所在块的 8.02。同期想象奖励分量由 233.9 降到 210.4，价值分量由 6.4 涨到 402.1，Critic 裁剪率为 0。末块的真实和想象 GAE 目标均值分别为 583.2 和 628.4。[学习时间线](results/m1_dual_head_bptt_alignment/stage_bc_learning.csv)

| 策略 | 监督留出 Action MSE | 监督留出 Torque MSE | 固定集回放 Torque 饱和率 |
|---|---:|---:|---:|
| 监督 Actor | 0 | .000764 | 0% |
| C 5 分钟 | .000175 | .003149 | 0% |
| C 10 分钟 | .001100 | .013797 | .00026% |
| C 15 分钟 | .003658 | .038109 | .142% |
| C 30 分钟 | .024275 | .134800 | 5.410% |

监督留出误差基于原 C1 标签和原损失尺度。到 15 分钟时抬升已明显下降，饱和率仍低于 0.15%。30 分钟时 Torque 误差约为监督 Actor 的 176 倍，与 A 最终的 0.1323 同量级，固定集抬升差异很大。整体标签误差本身不足以定位具体失败指令。这个实验支持保留 C1 与监督 Actor 作为物理对照。若继续研究这套学习器，应优先复核可控通道的动作响应和留出价值排序，再用等物理步数的短对照检验先验约束或 BPTT horizon 的单独作用。[监督留出数据](results/m1_dual_head_bptt_alignment/torque_holdout_c.json)

## 复现与权重

以下命令使用独立训练目录。阶段 A 和默认 30 分钟阶段 C 的连续训练可通过运行脚本复现。

```bash
export M1_TEACHER_PYTHON="$HOME/miniconda3/envs/go2_unilab/bin/python"
export M1_ALIGNMENT_OUTPUT=logs/m1_multiball/teacher_dual_head_bptt_aligned_repro
m1_root="$M1_ALIGNMENT_OUTPUT"
mkdir -p "$m1_root"
scripts/run_m1_dual_bptt_alignment.sh critic > "$m1_root/a_critic.log" 2>&1
scripts/run_m1_dual_bptt_alignment.sh aligned 30 > "$m1_root/bc_aligned.log" 2>&1
```

本次实际在 B 结束时停止进程，之后用以下参数恢复 C。预热检查点存储的原始 RL 上限为 90 分钟，所以恢复时传入 90。监督进程在 `rl_030min.pt` 写入后发送 SIGTERM，让训练器完成当前采样块并保存终态。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
m1_root=logs/m1_multiball/teacher_dual_head_bptt_aligned
m1_old=logs/m1_multiball/teacher_dual_head_supervised_wm30_rl90
"$M1_TEACHER_PYTHON" -B -m supermimic.sugarv2.dynamic_train train \
    --resume "$m1_root/bc_aligned/wm_030min.pt" --output "$M1_ALIGNMENT_OUTPUT/c_resumed" \
    --wm-only-minutes 30 --minutes 90 --envs 2048 --steps 24 --bank-capacity 1000 \
    --seed 42 --checkpoint-every 10 --wm-validation-trajectory "$m1_old/eval/c1.fixed.npz"
```

| 本次运行的 checkpoint | 相对于 `logs/m1_multiball/teacher_dual_head_bptt_aligned/` |
|---|---|
| A 阶段 | `a_critic/teacher_000014.pt`、`a_critic/teacher_000021.pt`、`a_critic/teacher.pt` |
| B 预热完成 | `bc_aligned/wm_030min.pt` |
| C 各里程碑 | `c_resumed/rl_005min.pt`、`c_resumed/rl_010min.pt`、`c_resumed/rl_015min.pt`、`c_resumed/rl_030min.pt` |
| C 退出快照 | `c_resumed/teacher.pt` |

固定集和随机集评测使用以下命令。结果写到新目录。

```bash
m1_root=logs/m1_multiball/teacher_dual_head_bptt_aligned
export M1_ALIGNMENT_OUTPUT="$m1_root/recheck"
for minute in 005 010 015 030; do
    scripts/run_m1_dual_bptt_alignment.sh evaluate "$m1_root/c_resumed/rl_${minute}min.pt" "c$minute" fixed
done
scripts/run_m1_dual_bptt_alignment.sh evaluate "$m1_root/c_resumed/rl_030min.pt" c030 random
for split in fixed random; do
    scripts/run_m1_dual_bptt_alignment.sh evaluate "$m1_root/c_resumed/rl_030min.pt" c030 "$split" unassisted
done
```

同一个单球场景可直接回放 5 与 30 分钟权重。种子 91104 的 5 分钟策略完成投放，30 分钟策略在抓取阶段结束。两条命令均已执行无界面核验。

```bash
m1_root=logs/m1_multiball/teacher_dual_head_bptt_aligned
m1_ref=e7eaee7d9066-31e0539b3332-1-00000000000163e0
scripts/play_m1_dynamic_teacher.sh 1 "$m1_root/c_resumed/rl_005min.pt" --reference "$m1_ref" --assist-hold
scripts/play_m1_dynamic_teacher.sh 1 "$m1_root/c_resumed/rl_030min.pt" --reference "$m1_ref" --assist-hold
```

报告所用的逐场评测、监督留出误差、Critic 校准、WM 扰动和学习时间线在独立结果目录。训练使用的权重与完整日志留在本机。[结果目录](results/m1_dual_head_bptt_alignment)

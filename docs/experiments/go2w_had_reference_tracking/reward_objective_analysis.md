# Go2W HAD 与 SuperMimic 奖励目标对照

值得优先验证的改动是把连续轮腿轨迹跟踪纳入 Actor 和 Critic 共享的回报，并保留理想速度命令与累计 SE(2) 运动约束。现有离线评分已经把专家排在浅卸载策略之前。首轮对照可以沿用原系数，以检验长期价值是否需要体现步态质量。

## 上游实现

| 实现 | 奖励与价值目标 | Actor 的任务输入 |
| --- | --- | --- |
| HAD 官方 MuJoCo Warp 实现 | 对接触求解器做隐式微分，从外部定义的损失反传至物理状态和控制量。运动控制任务的奖励由调用方定义。 | 由调用方定义。[MJWarp PR #1535](https://github.com/google-deepmind/mujoco_warp/pull/1535) · [作者技术报告](https://etaoxing.com/reports/diff_mjw/diff_mjw.html) |
| `differential_policies` 的 G1 + SHAC | MJX 和 MJWarp 共用逐步回报。线速度跟踪权重 `1.0`，偏航速度 `0.75`，周期 Bézier 足高跟踪 `1.0`。脚端速度目标默认关闭，训练入口另设姿态稳定、动作率、脚间距等项。 | 速度命令和显式步态相位 `sin/cos`，足高目标按相位生成。[G1 奖励配置](https://github.com/saucesaft/differential_policies/blob/20c0c4c33fc5e8aaf3bca0a4da388ad78df0c2ad/envs/register_g1_29dof.py#L61-L91) · [观测](https://github.com/saucesaft/differential_policies/blob/20c0c4c33fc5e8aaf3bca0a4da388ad78df0c2ad/envs/register_g1_29dof.py#L667-L679) · [训练入口](https://github.com/saucesaft/differential_policies/blob/20c0c4c33fc5e8aaf3bca0a4da388ad78df0c2ad/train_g1.py#L92-L112) |
| SuperMimic 原版 motion tracker | 主要正回报来自根节点位置和姿态，以及跟踪刚体的位置、姿态、线速度和角速度。每步奖励进入 Actor 的折扣回报，也进入 Critic 的目标。 | 本体历史和 10 帧参考目标窗口。参考窗口按 5 个控制步的间隔取帧，覆盖约 0.9 秒。[奖励](https://github.com/HybridRobotics/supermimic/blob/9de62fb7f905fbe9510e0a18256cd39c945c66d5/src/supermimic/utils/tracking_reward.py#L47-L93) · [Actor 回报](https://github.com/HybridRobotics/supermimic/blob/9de62fb7f905fbe9510e0a18256cd39c945c66d5/src/supermimic/learners/policy_learner.py#L87-L108) · [Critic 目标](https://github.com/HybridRobotics/supermimic/blob/9de62fb7f905fbe9510e0a18256cd39c945c66d5/src/supermimic/learners/policy_learner.py#L150-L175) · [参考窗口](https://github.com/HybridRobotics/supermimic/blob/9de62fb7f905fbe9510e0a18256cd39c945c66d5/src/supermimic/representations.py#L95-L100) |

SuperMimic 在上述公开提交的速度分支也使用运动跟踪回报。训练时，三轴速度条件来自参考片段的根节点速度，经转换、平滑和加噪后送入速度 encoder。速度和 motion 分支共享 decoder，速度 encoder 还通过 latent 对齐辅助损失学习。[任务定义](https://github.com/HybridRobotics/supermimic/blob/9de62fb7f905fbe9510e0a18256cd39c945c66d5/src/supermimic/tasks/task_spec.py#L93-L147) · [共享奖励](https://github.com/HybridRobotics/supermimic/blob/9de62fb7f905fbe9510e0a18256cd39c945c66d5/src/supermimic/runners/supermimic_runner.py#L216-L220) · [共享 decoder 与 latent 对齐](https://github.com/HybridRobotics/supermimic/blob/9de62fb7f905fbe9510e0a18256cd39c945c66d5/src/supermimic/models.py#L200-L230)

论文 v3 §4.5 另行比较了两种速度 encoder 训练方式。使用速度任务回报的 encoder 在 672 个阶跃速度命令中有 650 个稳态误差更低，使用运动跟踪回报的基线在 15 个命令上更低。论文中速度回报只更新速度 encoder，共享 decoder 由运动跟踪分支训练。Go2W 只有一路盲踏 Actor，直接用本体历史和速度命令学习低速侧移，因此应保留速度目标，并独立检验参考轨迹对步态的作用。[论文 §4.5、§6、附录 B/G](https://arxiv.org/abs/2610.28480v3)

## 当前 Go2W 训练目标与实验证据

线速度、偏航速度和累计 SE(2) 运动的配置系数分别为 `0.25 / 0.15 / 0.15`，腿关节位置、运动变化和有效轮速分别为 `0.25 / 0.15 / 0.05`。六项采用各自的归一化尺度，`0.55 / 0.45` 仅是两组系数之和。机身速度及 SE(2) 的目标来自理想命令及其积分，轮腿目标来自连续的参考窗口。HAD 更换状态转移，沿用 WM 路径的奖励和 rollout 逻辑。[Go2W 奖励配置](../../../tools/go2w_reference/reference_tracking_expert_config.json#L5-L12) · [机身目标配置](../../../tools/go2w_reference/reference_tracking_expert_config.json#L127-L158) · [HAD rollout](../../../tools/go2w_reference/had_training.py#L129-L158)

在每个 H32 窗口内选定一个匹配起点，随后沿连续参考帧计算轮腿损失。已有真实历史可以提供相位提示。轮腿项作为 Actor 的有限窗口损失参与反传，Critic 的 TD(λ) 和 Actor 末端 bootstrap 估计逐步机身与安全回报。这个设计可以优化窗口内的轮腿误差，窗口后的卸载、落地和对角换撑收益则缺少直接的价值信号。这是有待验证的机制假设。[相位匹配补丁](../../../tools/go2w_reference/expert_reference_training.patch#L107-L118) · [Actor 目标与 Critic TD](../../../tools/go2w_reference/reference_tracking.patch#L198-L224)

- **离线排序。** `vy=±0.05 m/s` 时，V9 浅卸载策略的机身扣分约 `0.0082`，低于 MPC-WBC 专家的 `0.0287`。V9 的轮腿扣分约 `0.0732`，高于专家的 `0.0023`。六项合计给专家 `0.969`、V9 `0.919`。该重评分使用恒速段，排除了动作正则、失败惩罚和 Critic 末端估值，因此不能据此确定训练时各项梯度强弱。[逐项评分](../go2w_flat_reference_tracking/low_speed_diagonal_support.md#奖励为什么会允许这种运动方式)
- **闭环结果。** 对齐批量的 30 分钟 HAD 后训练完成 106 次 Actor 更新。八个有符号侧移指令的平均绝对稳态均速偏差从 `0.0073` 增到 `0.0425 m/s`。`vy=+0.05` 和 `+0.10 m/s` 的最终实测均速分别为 `+0.0073` 和 `+0.0069 m/s`，两档均无稳定交替换撑。相同系数下发生退化，仍需把动力学梯度、侧移专项采样和额外更新与奖励结构区分开来。[原版 MJLab 闭环评测](training_results.md#原版-mjlab-闭环结果)
- **梯度证据。** 在浅卸载状态，H32 侧向速度方向导数与有限差分的余弦按三种步长分别为 `−0.201 / 0.551 / 0.317`。因此即使离线排序正确，长窗口局部梯度仍需用实际物理损失下降复核。[迁移梯度验证](migration_validation.md#梯度验收与精度边界)

## 后续对照实验设计

1. **固定训练条件。** 两组加载 `model_21673.pt` 的同一 Actor、Estimator 和 WM，使用 HAD、2048 个平地环境、H32、4096 个 rollout 窗口和 1024 微批，固定采样、学习率、有效 Actor 更新数及评测种子。Actor 仍只使用本体历史、估计器反馈和三轴速度命令。
2. **让相位成为训练端可递推的状态。** 用真实历史为恒速段选择初始相位，随后按同一参考片段推进。启停继续遵守参考包络，重置时清除游标。将参考 ID、相位以及必要的参考状态提供给 Critic。每步只计算一次对应帧的轮腿代价，按有效帧、存活门控和折扣构成回报。正式对照前用相同参考窗口核对逐步代价的加总与原窗口损失的尺度。
3. **隔离 Critic 回报的影响。** 主对照两组使用同一相位推进和逐步轮腿代价，保留相同的 Actor 即时目标。一组的 Critic 只拟合机身与安全回报，另一组拟合加入轮腿跟踪的共享回报。轮腿项在共享回报中只计一次。两组先冻结 Actor，以相同预算拟合各自的 Critic 再开放 Actor 更新。原始窗口搜索方案可作回归基线，用于区分新相位推进规则的影响。
4. **按方向检查速度和步态。** 在原版 MJLab 中从普通站姿分别评估 `vy=±0.05、±0.10 m/s`，比较实测均速与命令的差、累计侧移、有效对角换撑、稳定支撑时长和轮轴滑移。保留 `±0.20 m/s` 作为已有侧移能力的回归档位。冻结权重时先记录速度、轮腿、末端 Critic 对 Actor 的分项梯度及余弦，并用少量动作扰动复核实际轨迹损失。

以上是源码和已有实验数据的审计。共享回报方案目前处于实验设计阶段。

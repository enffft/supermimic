# CoMotive M1 SuperMimic 第三轮动作合同与数值稳定性

Pure PD · Assisted Grasping · Reference-controlled Gripper

## Go2W 成功训练的实现对照

本轮读取上游实际源码 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`，并核对本机复现项目成功运行使用的 `4e68f21ba275c4dd99d9330e7671e6b6e36f3c51`、aligned/accelerated 补丁与 resolved_config。该运行于第 60,000 轮共采集 122,880,000 个真实转移，完成 59,700 次 Actor 更新，日志记载 55 次异常环境恢复、0 次 skipped update。使用 2048 环境、H8×2048×4 和 H32×4096、1024 Actor 微批、FP32 全编译。实际 Go2W 的 Actor 最后一层为 U(−0.01, 0.01)、零 bias，腿部偏移尺度为 (0.25, 0.6, 0.8) 每腿，使用在线 RunningNorm。M1 使用自身生成器的站姿及分关节动作幅度，同时保留现有 Encoder/Decoder、固定 Actor 观测归一化及结构化 WM。[成功运行配置及源码哈希](results/m1_supermimic_action_contract_and_stability/go2w_successful_run.json)

Go2W 的 `recover_invalid_envs` 在采集后隔离无效行并调用指定环境 reset，再以有效行更新 WM 统计。Go2W 的环境自动 reset 后终止转移可能不连续，因此其物理 mask 排除 terminated/truncated。本项目 MuJoCo 采集保留重置前终点，正常有限终止可同时用于动力学监督与真实事件标签。新的 M1 实现还读逐环境原生 warning 和仿真时间，识别有限值形式的自动 reset。

## 动作合同与默认站姿

`tools/ball_collection/kinematics.py::stand_pose(0.43, 0)` 对生成器 0.43 m 站高求 LegIK，其值与 800 个训练布局所有出生帧一致。臂部默认是 `tools/ball_collection/scene.py::HOME_ARM = (0, .8, -.4, .3, 0, 3.04)`。原 Motor23 标定的腿、臂中心与生成器相同，上一轮错误来自用机械全范围确定 ActionDecoder 的正负偏移。新策略合同 `m1_generator_stance_joint_offsets` 固化生成器默认姿态并保存工作空间，`q_desired = q_default + scale_sign·tanh(raw)`。轮子仍为速度目标，参考夹爪覆盖 Actor 的最后一通道。原 Motor23 标定、物理限位、PD 增益和力矩边界保持原值。

| 通道 | 默认站姿 / 速度 | 参考 min–max | 成功 Controller min–max | 原输出范围 | 新输出范围 |
|---|---:|---:|---:|---:|---:|
| FAR_ABAD | 0.000 | [-0.212, 0.233] | [-0.250, 0.338] | [-0.697, 0.523] | [-0.500, 0.500] |
| FAR_HIP | 0.992 | [0.903, 1.196] | [0.798, 1.187] | [-2.443, 2.443] | [0.450, 1.650] |
| FAR_KNEE | -1.815 | [-2.800, -1.657] | [-2.721, -1.479] | [-2.801, 2.801] | [-2.801, -0.700] |
| FAR_FOOT | 0.000 | [-2.050, 5.743] | [-3.677, 7.399] | [-9.000, 9.000] | [-9.000, 9.000] |
| FBL_ABAD | 0.000 | [-0.234, 0.212] | [-0.354, 0.252] | [-0.523, 0.697] | [-0.500, 0.500] |
| FBL_HIP | 0.992 | [0.903, 1.196] | [0.855, 1.176] | [-2.443, 2.443] | [0.450, 1.650] |
| FBL_KNEE | -1.815 | [-2.801, -1.657] | [-2.703, -1.471] | [-2.801, 2.801] | [-2.801, -0.700] |
| FBL_FOOT | 0.000 | [-2.050, 5.743] | [-5.144, 6.693] | [-9.000, 9.000] | [-9.000, 9.000] |
| RAR_ABAD | 0.000 | [-0.168, 0.181] | [-0.221, 0.251] | [-0.697, 0.523] | [-0.500, 0.500] |
| RAR_HIP | -0.992 | [-1.488, -0.927] | [-1.511, -0.919] | [-2.443, 2.443] | [-2.000, -0.450] |
| RAR_KNEE | 1.815 | [1.700, 2.327] | [1.562, 2.239] | [-2.801, 2.801] | [0.750, 2.750] |
| RAR_FOOT | 0.000 | [-2.050, 5.743] | [-3.921, 7.053] | [-9.000, 9.000] | [-9.000, 9.000] |
| RBL_ABAD | 0.000 | [-0.181, 0.167] | [-0.253, 0.213] | [-0.523, 0.697] | [-0.500, 0.500] |
| RBL_HIP | -0.992 | [-1.489, -0.927] | [-1.477, -0.901] | [-2.443, 2.443] | [-2.000, -0.450] |
| RBL_KNEE | 1.815 | [1.700, 2.328] | [1.547, 2.239] | [-2.801, 2.801] | [0.750, 2.750] |
| RBL_FOOT | 0.000 | [-2.050, 5.743] | [-5.422, 6.696] | [-9.000, 9.000] | [-9.000, 9.000] |
| piper_x_joint1 | 0.000 | [-0.000, 0.003] | [-0.336, 0.378] | [-2.618, 2.618] | [-0.650, 0.650] |
| piper_x_joint2 | 0.800 | [0.800, 2.937] | [0.748, 2.663] | [0.000, 3.140] | [0.250, 3.140] |
| piper_x_joint3 | -0.400 | [-2.452, -0.400] | [-2.672, -0.548] | [-2.967, 0.000] | [-2.967, -0.080] |
| piper_x_joint4 | 0.300 | [0.145, 1.222] | [0.105, 1.231] | [-1.570, 1.570] | [-0.350, 1.570] |
| piper_x_joint5 | 0.000 | [-0.000, 0.008] | [-0.054, 0.026] | [-1.570, 1.570] | [-0.350, 0.350] |
| piper_x_joint6 | 3.040 | [3.040, 3.092] | [3.007, 3.107] | [-3.140, 3.140] | [2.600, 3.140] |
| Jaw（双指共用） | 0.050 | [0.027, 0.050] | [0.022, 0.050] | [0.000, 0.050] | [0.000, 0.050] |

所有角度为 rad，轮速为 rad/s，夹爪为单侧滑移量 m。固定偏移在默认站姿两侧分别设定，膝关节保留正常方向及恢复余量，J6 工作空间为 [2.60, 3.14]。在 4,034,634 个训练参考帧以及 752 条成功 Controller 的 3,704,179 个实际执行目标中，各通道覆盖率为 100%（数值容差 2×10⁻⁶）。报告数据包含 24 个具名物理关节索引、轴、位置限位、驱动力限制、P1/P50/P99，以及旧标定中心和新默认姿态。旧 Actor 权重只能通过评测入口显式读取历史动作合同。新训练禁止 `--initialize`，完整恢复必须匹配新模型合同修订及数据身份。[逐关节审计](results/m1_supermimic_action_contract_and_stability/stance_contract.json)

SI OU 噪声在动作偏移后投影至策略工作空间，同一个物理标定仍用于采集、想象、实际执行目标与 Replay。87,740 个旧 RSI 快照中的 last 与历史 23D 动作均有限且位于归一化 Motor23 范围，旧观测合同保存的含义是实际已执行动作，因底层中心和尺度保持一致可直接复用。旧快照的状态、速度、历史与 CONNECT 锚点也通过有限性检查。[RSI 与旧统计审计](results/m1_supermimic_action_contract_and_stability/rsi_action_and_observation.json)

## 有效性、恢复与诊断

`PhysicsMonitor` 使用 MJBatch 的 `warning` 每环境 (7,2) 计数和原生 time。每步检查 BADQPOS/BADQVEL/BADQACC/BADCTRL 计数变化与 20 ms 时间连续性，同时验证完整 qpos/qvel、packed state、根和工具四元数、输入、实际动作及逐项奖励。碰撞、跌倒和任务超时本身保持正常语义。出现无效行时，记录首个异常的原生积分状态、状态动作、warning、任务与奖励，单独将异常行恢复到当前布局完整出生，清空其 OU、历史和奖励记忆，重置后再次检查有限性。

Replay 保存 `physics_valid`、独立 `event_valid` 和历史深度。H8 的 chronological prefix 从物理无效、done、timeout 或目标切换后的下一步截断；有限终止本身可被监督。Actor 仅从最近 10 个连续有效物理观测构造历史。跨换球的有效本体历史仍连续，因为 78D 历史观测只包含本体、上一 Motor23、高度及相对机身 TCP。无效位置在进入 WM 前使用有限、分离且没有监督损失的占位状态。WM Welford 更新只接收经过验证的物理对，统计更新检查有限性，全无效批次跳过。每轮记录总量、有效量、警告、自动 reset、速度分位数、输入截断率及在线统计。Actor、WM、Critic 的非有限优化器异常均保存 batch、Replay 索引、RNG、相应模型、优化器和逐层 FP64 诊断范数，以及可重放的预测序列。

实际 native 注入测试对单行 qvel 施加 10²⁰，MuJoCo warning 仅该行发生；四行采集中保留其余三行，WM 两套统计的 count 均为 3。空有效批次 count 保持 3。坏行实际 reset 到第 0 帧、噪声归零，正常行步数为 1。另验证 10 帧历史间的异常边界，以及 H8 中 NaN 无效输入相对删除无效行的损失和梯度等价。44 项本轮定向和历史控制路径回归测试通过。

## 初始化及全尺寸验证

新 Teacher 路径的 controller 只由 `checkpoint(metadata_only=True)` 用 meta device 读取 metadata，实际采集使用 freshly initialized 23D Actor。新的 Decoder 最后一层沿用 Go2W U(−0.01,0.01)、零 bias；参考编码中心仍使用原 Motor23 标定中心，Actor 观测固定中心尺度保持原已审计 Dynamics 训练统计。WM/Critic/Target/优化器均从头初始化。Step 0 Actor 最大腿偏移为 0.0066 rad、机械臂偏移为 0.0111 rad、轮速度为 0.091 rad/s（2048 混合出生/RSI 起点）。四个完整出生场景零跌倒，第一秒腿 RMSE 约 0.0507 rad，臂 RMSE 约 0.077 rad；未学习任务时均接近等待超时。初始化 metadata 包含实际路径、全部模型参数 SHA-256、逐层均值/标准差、优化器 state 大小均为 0、Replay 初始长度为 0、两套 WM count 均为 0；Critic 与 Target 的参数哈希相同。

四个开发场景执行完全零 logits 共 250 步（5 s）。12 腿和 6 臂的实际执行位置指令与生成器默认姿态的最大差为 0。四场均未跌倒、无 warning 或自动 reset，腿部和臂部对默认姿态的物理 RMSE 为 0.0553、0.0733 rad，根高度范围 0.4041–0.4279 m，最大 XY 漂移 1.37 mm。[零动作站立测试](results/m1_supermimic_action_contract_and_stability/zero_action_standing.json)

历史固定 Actor PROPRIO_CENTER/SCALE 的来源为单帧 Dynamics Network 的 `fit/frame/best.pt`，实际 SHA-256 与常量完全匹配，51 路中心和尺度最大差均为 0。参考轨迹每 20 帧采样及 RSI 历史末帧统计中，最大归一化截断比例分别约为 0.54%（夹爪速度）和 0.16%（J5 速度）。现有统计与真实纯 PD 学习分布的差异继续通过每轮截断率及保留 Replay 观测统计评价。[统计来源](results/m1_supermimic_action_contract_and_stability/normalization_source.json) · [参考和 RSI 分布](results/m1_supermimic_action_contract_and_stability/stance_contract.json)

完整 2048 环境、2048×H8、4096×H32 烟测完成 34,816 个真实转移且全部有效，40 次 WM、8 次 Actor、160 次 Critic 更新。H32 Eager/Inductor 梯度相对 L2 差为 5.67×10⁻⁸，Adam 增量相对差 4.02×10⁻⁶；H8 WM 梯度差 4.94×10⁻⁷，Adam 增量差 1.52×10⁻⁵。任务帧、事件 gate 及硬终止 mask 32 步一致。短测周期中位数约 0.942 s，采集 0.168 s，Actor 前向 0.267 s，反向 0.273 s，WM 单次更新 0.0270 s，Critic 0.0491 s，峰值 CUDA 2539 MiB，约 2,174 真实转移/s。上轮正式周期约 0.818 s；此次完整有效性检查与附加统计有额外开销。[完整短测](results/m1_supermimic_action_contract_and_stability/full_size_smoke.json) · [Eager/Inductor 对拍](results/m1_supermimic_action_contract_and_stability/compiled_parity.json)

## 结构化 WM 及奖励审计

保持 113→512→512→512→40、速度残差与 0.02 s 梯形积分。根速度在 packed state 中为世界速度，WM 局部输入与增量监督使用当前根姿态变换后的 body frame，预测后变换回 world frame。腿、轮、臂、爪的独立速度分组与原关节顺序反向重排一致，轮位置占位为 0，轮速保持真实值。关节限位投影及向外速度置零保持不变。CONNECT 在真实步前处理和想象预测时对齐，Replay 的 connected 为该物理步生效状态。动作空间改变范围，WM 输入仍为基于原 Motor23 标定的 normalized executed motor23。

当前所有奖励公式保留。记 `E(e,s)=exp(-e²/s²)`；关节组按关节取均值，根和 TCP 位置误差使用欧氏距离。

| 奖励 | 当前公式及尺度 | 激活及梯度 |
|---|---|---|
| Base position | 1.0 E(位置误差, 0.35 m) | 连续 |
| Orientation | 0.6 exp(−[1−dot²]/0.045) | 连续 |
| Leg position | mean(0.4 E(e,0.25 rad)−0.2(√(1+(e/0.5)²)−1)) | 连续，有无界负尾 |
| Arm position | mean(0.3 E(e,0.25 rad)−0.15(√(1+(e/0.5)²)−1)) | 连续，有无界负尾 |
| Jaw position | 0.1 E(平均开度误差,0.008 m) | 连续，夹爪命令由参考给定 |
| TCP coarse/fine | 0.6 E(位置误差,0.30 m)+0.6 E(位置误差,0.09 m) | 连续，经过 FK |
| Linear velocity | 0.7 E(线速误差,0.30 m/s) | 连续 |
| Wheel velocity | 0.35 exp(−mean(e²)/3²) | 连续，rad/s |
| Leg velocity | 0.15 exp(−mean(e²)/1.5²) | 连续，rad/s |
| Arm velocity | 0.15 exp(−mean(e²)/1.2²) | 连续，rad/s |
| Angular velocity | 0.10 exp(−mean(e²)/0.60²) | 连续，rad/s |
| Approach | 0.65 E(TCP 到球距离,0.30 m) | 抓取模式激活 |
| Grasp | +4 | 原有抓取/抬升事件一次 |
| Placement | +15 | 合法释放且稳定落框事件一次 |
| Slip | −0.5 mean(c (v_lateral/0.15 m/s)²) | 连续，soft contact c∈[0,1]，无界负尾 |
| Collision | −2 | 原接触布尔信号 |
| Fall | −7 | 原跌倒事件 |
| Smooth | −0.25 mean((Motor23_t−Motor23_prev)²) | 连续，范围 [−1,0] |
| Drop | −15 | 原合法掉球语义 |

连续正奖励上限 5.70。关节位置误差、TCP FK、速度和滑移由连续预测状态传播梯度，动作光滑项也有直接 Motor23 梯度。抓取、放置、碰撞、跌倒、掉球事件为离散判断，Actor 可通过相应回报对生存权重的影响及 Critic 形成间接学习信号。滑移计算使用轮轴世界坐标水平投影与接触点横向速度，轮轴自转不应进入横向分量。

同一四个开发布局上，旧成功 Residual Controller 复跑完成 10 次真实抬升与落框，平均总奖励 4.891、滑移项 −0.01057；上一轮 3M 坏 Best 四场跌倒，平均总奖励 0.468、滑移项 −0.270；旧 18M 反膝 Best 的最负单步中滑移项为 −5.316。新初始化 Actor 总奖励 2.362、滑移项约 −0.000098。各项 mean、std、P1/P50/P99、min/max、最大绝对值样本的状态动作及绝对奖励占比见数据。保持实际接触几何，仅对真实状态人工设置世界 Y 速度 100/1000/10000 m/s 后，滑移惩罚分别约 −4.99×10⁴/−5.00×10⁶/−5.00×10⁸；单独将轮自转速度增大 100 rad/s，横向速度差为 0。这验证了平方滑移可在异常根速度下形成巨大负值。上一轮 −15,437 真实批均值和 −1.17×10⁸ 想象回报的原始异常样本已丢失，无法逐项准确还原该批，历史日志与合成敏感性证据支持滑移是严重数值异常时的放大量之一。[现实奖励统计和极端样本](results/m1_supermimic_action_contract_and_stability/physical_rewards.json)

本机 Go2W 的真实 MJLab RewardManager 默认 `scale_by_dt=True`，其 reward buffer 按步长积分，`_step_reward` 记录未积分的奖励率。固定参考的 `core/imagine.py` 同样使用 `reward = dt * sum(weights[name] * value for name, value in terms.items())`，保持真实与想象 reward rate 的尺度一致。本轮的时间缩放仅进行固定 Replay 诊断，正式奖励保持旧定义。

Native MuJoCo 接触点 Jacobian、参考生成器横向速度与微分 FK 的最大误差分别为 3.43×10⁻⁹ m/s、3.43×10⁻⁹ m/s，轮底间隙差 9.84×10⁻⁹ m。测试涵盖复合基座姿态与速度、腿部扰动、指定自转速度和抓取姿态。当前没有证据要求修改滑移公式或权重。

### 固定 Replay 的 dt 对拍（第 500 周期）

同一 32 个有效 Actor 起点、相同 Actor/WM/Target Critic、H32 梯度图和 Adam 状态。B 将所有项乘以 0.02；C 仅缩放连续项，将 grasp、placement、collision、fall、drop 作为离散信号保留。这里使用的 Critic 权重固定，bootstrap 不随奖励乘法自动缩放。

| 量 | A 当前尺度 | B 全量 dt | C 连续项 dt |
|---|---:|---:|---:|
| H32 process return | 74.934 | 1.499 | 0.722 |
| Terminal bootstrap | 39.041 | 39.041 | 39.041 |
| TD(λ) target 均值 | 78.461 | 52.964 | 52.685 |
| Process 梯度范数 | 25.338 | 0.507 | 0.507 |
| Bootstrap 梯度范数 | 54.306 | 54.306 | 54.306 |
| 总 Actor 梯度范数 | 42.400 | 53.977 | 53.977 |
| 假想一次 Adam 参数增量 L2 | 0.01906 | 0.01874 | 0.01874 |

A 的直接过程梯度中，TCP coarse/fine 两项范数分别为 11.60、10.73，机身线速为 7.97，臂速度为 7.75。此样本的连续回报以跟踪为主，滑移没有出现异常量级。B/C 将过程与 bootstrap 的梯度比例从 0.4666 降为约 0.00933，并在固定 Critic 下使总梯度增大。C 的离散掉球回报保持原值，使其总过程回报低于 B。假想 Adam 更新使用独立模型副本。该对照表明直接套用 Go2W 的 dt 会明显改变当前学习信号和固定 Critic 的相对作用，后续若采用统一奖励时间单位，需要同时重新校准 Critic 和离散事件价值，本轮未更改训练奖励。[逐项梯度、回报、TD 目标及实际样本](results/m1_supermimic_action_contract_and_stability/dt_reward_cycle500.json)


同样的诊断在 1,000 周期的保留 Replay 上发现明显变化。当前尺度的过程/终端回报为 5.029/343.865，梯度范数分别为 1,309.92/847.92，合成梯度约 999.65。单独滑移项过程梯度范数为 **1,258.36**，接近总过程梯度范数，次高的姿态跟踪项为 84.75。该批逐步滑移奖励 P1 为 −15.43、最小为 −44.68，表明有限状态下的滑移梯度也可能主导 BPTT。全量 dt 后过程梯度变为 26.20，合成梯度约 831.23，终端价值仍为 343.865；本批没有离散奖励事件，因此 C 与 B 一致。当前模型的 bootstrap 与过程梯度方向并不完全一致，各项范数不可当作相加的百分比。[第 1,000 周期 dt 与滑移梯度审计](results/m1_supermimic_action_contract_and_stability/dt_reward_cycle1000.json)

一种后续诊断候选是在保留小误差平方近似和现有权重的前提下，将 z=v_lateral/0.15 的平方替换为 2(√(1+z²)−1)。它使大误差惩罚线性增长，并限制对横向速度的局部梯度。该方案尚需以固定真实/想象轨迹和 Critic 联合标定进行单独对照，当前训练保持原公式。

### 固定 Motor23 带的响应诊断

使用相同 24 个真实物理起点和成对动作脉冲，在真实 CPU MuJoCo 与 WM 中固定后续动作带，保留真实存活及目标边界。下表为速度响应方向余弦中位数，括号内为幅值比中位数。

| 周期 | 组 | H1 | H4 | H8 | H16 | H32 |
|---:|---|---:|---:|---:|---:|---:|
| 300 | 腿 | 0.352 (0.113) | −0.402 (0.073) | 0.588 (0.521) | 0.372 (0.538) | −0.195 (0.824) |
| 300 | 轮 | 0.947 (0.229) | −0.956 (0.267) | 0.758 (0.265) | 0.387 (3.485) | 0.064 (7.389) |
| 300 | 臂 | 0.677 (0.036) | 0.347 (0.120) | 0.731 (0.223) | 0.219 (0.293) | 0.094 (0.274) |
| 500 | 腿 | 0.555 (0.228) | −0.335 (0.218) | 0.731 (0.917) | 0.375 (1.355) | 0.058 (1.176) |
| 500 | 轮 | 0.963 (0.730) | 0.128 (0.209) | 0.894 (0.767) | 0.598 (5.063) | 0.007 (4.119) |
| 500 | 臂 | 0.639 (0.068) | 0.259 (0.273) | 0.754 (0.632) | 0.236 (0.763) | 0.359 (0.597) |
| 1000 | 腿 | 0.772 (0.469) | 0.564 (0.550) | 0.795 (0.921) | −0.013 (1.001) | 0.038 (1.049) |
| 1000 | 轮 | 0.982 (2.705) | 0.482 (0.671) | 0.447 (0.849) | 0.123 (4.730) | 0.235 (5.838) |
| 1000 | 臂 | 0.767 (0.281) | 0.832 (0.486) | 0.871 (1.219) | 0.085 (0.274) | 0.489 (0.359) |

第 1,000 周期将腿、轮、臂脉冲加大至 OU 的 SI 标准差（0.045 rad、1.35 rad/s、0.045 rad），结果进一步定位到 RAR/RBL 轮速 H8 方向一致率仅为 4.17%/25%，四个膝 H1 幅值比仅为 0.218–0.463，J6 H1 幅值比为 0.0179。仅在诊断中取消位置投影后，RAR 后轮 H8 方向一致率仍为 4.17%，J6 H1 幅值比仍为 0.0179。因此这两处响应问题在当前样本中即使移除投影仍存在。真实采集的 Motor23 重排最大误差 1.86×10⁻⁹ SI，TCP FK 与 MuJoCo 的位置差 3.87×10⁻⁷ m，实际 20 ms 梯形积分的基座位置 RMSE 8.20×10⁻⁵ m、关节位置 RMSE 6.77×10⁻⁴ rad。H1 方向总体正常、后续响应幅值及方向误差仍明显，现有证据指向学到的动态响应精度。全部 H8/H32 运行仍保留原结构和梯度。[周期 300](results/m1_supermimic_action_contract_and_stability/wm_cycle300.json) · [周期 500](results/m1_supermimic_action_contract_and_stability/wm_cycle500.json) · [周期 1000](results/m1_supermimic_action_contract_and_stability/wm_cycle1000.json) · [OU 幅度](results/m1_supermimic_action_contract_and_stability/wm_cycle1000_ou_amplitude.json) · [投影对照](results/m1_supermimic_action_contract_and_stability/wm_cycle1000_unprojected.json)


## 辅助夹取协议回归

辅助夹取继续采用上一轮经过物理验证的 reference-jaw early CONNECT 合同。每步参考夹爪命令覆盖 Actor 最后一通道，球心进入 TCP 45 mm 捕获区域、落入工具 X 方向指间且参考夹爪闭合时建立当前真实相对锚点。CONNECT 生效先于同一步 MuJoCo 积分，WM 使用相同的预步辅助判据和球体工具坐标关系。真实抬升、合法释放、稳定落框和多球切换仍通过原物理判据。三帧张开与篮口几何判定保持原实现。测试中的远处球体保持未附着，参考冻结在合法辅助捕获后解除。训练和既有 Residual Controller 复跑均使用当前辅助协议。上一轮全场景物理实验已记录 10 次辅助捕获、真实抬升和稳定落框，本轮成功 Controller 奖励复跑再次获得全部 10 个球的真实抬升及稳定落框。[辅助协议历史实测](m1_supermimic_joint_grasp_retraining.md#辅助协议与快照兼容)

## 可复现训练配置

网络尺寸、PD 增益（腿 250/9，臂 32/1）、物理控制频率（50 Hz、5 ms 子步×4）、力矩限制、奖励、参考夹爪和辅助抓取协议均沿用指定配置。训练布局 800，固定验证 100，保留测试 100。本轮优化只使用四个固定完整出生开发场景 541、588、352、789（分别为单球到四球），保留测试场景 16 单独用于训练结束后的异常姿态回归。

新的训练合同 revision 4 保存 policy action 类型及参数、有效 Replay 和 WM 统计规则，通过模型合同校验拒绝旧训练完整状态。新短训实际使用提交 `990a7c3a1091f44a814d63bbf899ff68195f9c3f`，网络初始化哈希与独立重建的 seed 731 参数完全一致。[初始化数据](results/m1_supermimic_action_contract_and_stability/initialization.json) · [独立哈希对照](results/m1_supermimic_action_contract_and_stability/initialization_hash_verification.json)

实际运行参数如下。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=2
logs="$PWD/logs/m1_multiball"
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
clean="$logs/student_bc.VE5O70DU/demos"
snapshots="$logs/alternating_formal.xxI3R155/seed"
run=$(mktemp -d "$logs/supermimic_action_stability_short.XXXXXXXX")
args=(--controller "$controller" --clean "$clean" --snapshots "$snapshots"
      --envs 2048 --steps-per-env 1 --replay-frames 512 --warmup 300 --actor-ramp 1000
      --actor-micro 1024 --wm-micro 2048 --compile all --transfer pageable
      --noise-si .045 1.35 .045 0 --noise-correlation .95)
python -u scripts/m1_supermimic_training.py train "${args[@]}" \
  --iterations 2000 --max-minutes 90 --checkpoint-at 0 300 500 1000 1500 2000 \
  --eval-every-steps 0 --output "$run/train" 2>&1 | tee "$run/run.log"
```

WM LR 2e−4，Actor LR 6e−5（1000 次线性 ramp），Critic LR 2e−4，γ=0.99，λ=0.95，Target τ=0.02，WM 每周期 4×2048×H8、Actor 1×4096×H32、Critic 5×4 次更新，Actor 每微批 1024，WM 每微批 2048，FP32 Inductor all，CPU Replay pageable，默认物理 CPU 亲和列表 0/2/4/6/8/10/12/14/16/18，OU SI 标准差腿 0.045 rad、轮 1.35 rad/s、臂 0.045 rad、夹爪 0 m，自相关 0.95，完整出生、均匀 RSI、困难 RSI 分别 30%/30%/40%。

本轮短训终止后，后续诊断只读取保留 checkpoint，独立输出至实验目录。训练启动后另外补充了首次超过 10⁶ 的有限梯度的裁剪前取证，调用与原 `clip_grad_norm_` 相同的范数和裁剪算子，单元测试验证 Adam 参数更新相同。该诊断增强不改变当前短训的优化计算，本轮短训运行的是上述训练提交。新非有限异常记录支持 Actor、WM 和 Critic 的完整批及逐层 FP64 范数，另有实际 native 环境首个异常转移记录。增加的有限大梯度取证供以后运行使用。

## 2000 周期短训结果

训练目录 `logs/m1_multiball/supermimic_action_stability_short.nI6SrIQK`，北京时间 2026-12-18 08:44:53 至 09:19:04，退出码 0，累计训练计时约 2017 s。保留周期 0、300、500、1000、1500、2000 的完整可恢复 checkpoint；Best 为周期 500（1,024,000 真实转移），Latest/Final 为周期 2000。该实验没有继承上一轮模型、优化器或 Replay。

| 数值 | 上一轮最后完整周期 | 本轮 2000 周期 |
|---|---:|---:|
| 周期 | 1549 | 2000 |
| 真实采集转移 | 3,172,352 | 4,096,000 |
| 有效真实物理对 | 未独立记录 | 4,096,000 (100%) |
| WM 更新 | 6,168 | 7,972 |
| Actor 更新 | 1,249 | 1,700 |
| Critic 更新 | 24,980 | 34,000 |
| WM 裁剪前梯度范数峰值 | 2.79×10¹⁸ | 15.677 |
| Actor 裁剪前范数峰值 | 1.403×10¹³（第 1538 轮） | 52,306.61 |
| Critic 裁剪前范数峰值 | — | 77,418.5 |
| 最低真实批均值奖励 | −15,437 | −4.043 |
| 最低想象过程回报 | −1.17×10⁸ | −64.950 |
| 退出 | WM 非有限范数 | 正常达到轮数 |

全程 WM state/delta 两个 normalization count 在每个周期均与累积有效对数量完全一致，最终各为 4,096,000。共有 13,919 个正常有限终止，记录到 0 个无效物理转移、0 个 BADQPOS/BADQVEL/BADQACC/BADCTRL 异常行、0 个自动 reset、0 个异常恢复。因实际短训没有触发异常行，坏行隔离由前述真实 native 注入及 NaN 梯度等价测试验证。WM 预测计算量 130,613,248、有效监督步数 129,361,920（99.04%）；Actor 想象计算量 222,822,400，其中硬终止掩码后的有效步 216,957,157（97.37%）。前 300 周期预热后的 WM/Actor 名义预测比例仍为 32:1、64:1，整段运行分别为 31.888、54.4，源于最初未满 H8 缓冲和预热安排。没有因无效 batch 跳过 WM 更新。

全段排除预热、周期评估、初始五次 Actor 更新的学习周期中位数 1.063 s（P95 1.324 s），1,927 条真实转移/s、123,304 条想象转移/s。同期存在 CPU 只读诊断；分别统计周期 301–500、501–1000、1001–1500、1501–2000 的周期中位数为 1.083、1.085、1.060、0.930 s。最后阶段为 2,203 条真实转移/s，相对于上一轮约 0.818 s（2,504/s）有约 12% 吞吐损失。全段各组件中位数为 CPU 采集 0.185 s（实际物理 0.080 s）、Actor 前向 0.294 s、反向 0.289 s、WM 单次更新 0.0275 s、Critic 20 次更新 0.0451 s，Actor/WM 单次传输 1.97/1.78 ms。CUDA 分配峰值 2542 MiB，进程 RSS 峰值 8507 MiB，NVML GPU 利用率采样中位数 50%。当前性能满足亚秒级稳态附近的参考目标，仍低于上轮吞吐。

[运行摘要](results/m1_supermimic_action_contract_and_stability/short_training_summary.json) · [2000 轮逐步数值](results/m1_supermimic_action_contract_and_stability/training_timeline.csv)

![2000 周期训练曲线](results/m1_supermimic_action_contract_and_stability/short_training.png)

### 开发集完整出生跟踪

以下为四个固定开发场景各场 RMSE 的算术平均。持续时间为控制步中位数，误差仅累积至各场终止。

| 周期 | XY m | Yaw rad | 腿 rad | 臂 rad | TCP m | 步数 | 跌倒 | 辅助捕获/抬升/落框 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.909 | 0.708 | 0.262 | 0.684 | 1.277 | 755.5 | 0/4 | 0/0/0 |
| 300 | 0.909 | 0.708 | 0.262 | 0.684 | 1.277 | 755.5 | 0/4 | 0/0/0 |
| 500 | 0.871 | 0.705 | 0.265 | 0.666 | 1.247 | 755.5 | 0/4 | 0/0/0 |
| 1000 | 0.919 | 2.185 | 0.477 | 0.913 | 1.351 | 755.5 | 0/4 | 0/0/0 |
| 1500 | 2.074 | 1.944 | 0.548 | 1.012 | 2.499 | 755.5 | 0/4 | 0/0/0 |
| 2000 | 1.456 | 1.609 | 0.643 | 1.123 | 2.069 | 652.0 | 2/4 | 0/0/0 |

全部 24 场开发评估的四膝反向目标及实际位置反向比例均为 0。最终 FAR/FBL/RAR/RBL 膝 RMSE 分别为 1.034、0.670、0.826、0.596 rad，表明符号一致后仍需学习正确幅度。最终两个抓取等待超时、两个跌倒（588 第 667 步、352 第 615 步）。Best 到第 500 轮之后全身跟踪持续退化，最终没有获得有效辅助捕获或多球能力。正常训练退出和约束内动作仅证明动作合同及本轮数值稳定性得到改善。[逐场评估，包括各膝误差及方向比例](results/m1_supermimic_action_contract_and_stability/development.csv)

保留场景 16 的独立训练后回归如下。上一轮同场 Best 第 34 步跌倒，FAR/RAR/RBL 分别 28/25/15 步目标反向。这次六个阶段在该场均为 0 反向目标、0 实际反向位置。

| 周期 | 控制步 | 终止原因 | 腿 RMSE rad | 臂 RMSE rad | TCP RMSE m |
|---:|---:|---|---:|---:|---:|
| 0/300 | 605 | 抓取等待超时 | 0.291 | 0.749 | 1.309 |
| 500 | 605 | 抓取等待超时 | 0.296 | 0.731 | 1.255 |
| 1000 | 605 | 抓取等待超时 | 0.505 | 0.992 | 1.062 |
| 1500 | 525 | 跌倒 | 0.545 | 1.047 | 3.117 |
| 2000 | 605 | 抓取等待超时 | 0.656 | 1.144 | 2.062 |

最终 TCP 距首球最小值 1.638 m，未获得辅助捕获。该保留场景在全部训练与 Best 选择完成后才运行，本轮没有用保留集调参。[场景 16 六阶段数值](results/m1_supermimic_action_contract_and_stability/scene16_regression.json)

### 纯 PD Actor 观测分布

以前的 Actor 固定统计中 J5 位置尺度为 0.01024 rad、J6 速度尺度为 0.05192 rad/s，归一化结果截断于 ±10。原参考与 RSI 通道截断低于约 0.54% 和 0.16%，实际纯 PD 采集分布出现数量级变化。从每轮所有有效观测加权计算截断比例，预热 0–300 周期 J6 速度 39.28%、J5 速度 16.68%。周期 501–1000 的 J5/J6/J4 速度分别 60.73%/56.73%/56.68%。1001–1500 周期 J5 位置 92.69%、J1 速度 83.54%，最终阶段 J5 位置 95.12%、J1 速度 69.23%、基座竖直速度 51.86%。这证明原 Dynamics 数据标定与当前带探索动作的观察分布已严重不匹配，截断后饱和通道丢失大量幅值信息。Go2W 通过在线 RunningNorm 适应训练策略分布变化。本轮依据用户范围保留 Actor 归一化公式及统计来源，后续优先考虑保持物理单位的重新估计与对拍。[逐阶段全量截断比例](results/m1_supermimic_action_contract_and_stability/observation_clipping_by_stage.csv) · [保留 Replay 采样分布](results/m1_supermimic_action_contract_and_stability/observation_distribution.csv)

### 最终 WM 固定动作带

| 周期 | 组 | H1 | H4 | H8 | H16 | H32 |
|---:|---|---:|---:|---:|---:|---:|
| 1500 | 腿 | 0.823 (0.600) | 0.613 (0.680) | 0.515 (1.210) | −0.102 (0.981) | 0.034 (1.430) |
| 1500 | 轮 | 0.933 (2.533) | 0.088 (0.502) | −0.761 (1.177) | 0.263 (3.395) | 0.026 (3.755) |
| 1500 | 臂 | 0.861 (0.465) | 0.900 (0.856) | 0.887 (1.015) | −0.005 (0.247) | 0.486 (0.457) |
| 2000 | 腿 | 0.862 (0.554) | 0.572 (1.074) | 0.517 (1.034) | 0.152 (0.801) | −0.168 (1.362) |
| 2000 | 轮 | 0.937 (2.134) | 0.038 (0.579) | −0.031 (1.110) | −0.017 (4.575) | −0.146 (11.529) |
| 2000 | 臂 | 0.908 (0.547) | 0.909 (1.527) | 0.802 (1.357) | −0.197 (1.058) | 0.415 (0.466) |

上表定义同前文。最终四膝 H1 的单通道正负脉冲均为方向 100% 一致，幅值比 0.728–1.003；RAR 后轮、RBL 后轮 H8 方向一致率仍仅 8.33%、45.83%。J6 H1 方向一致但幅值比只有 0.0807。轮组 H32 方向余弦为 −0.146，幅值中过估 11.529 倍。

24 个同样的真实起点使用固定名义动作带，不改变后续动作，按原目标物体和真实终止边界统计预测误差。第 2000 周期各时域状态 RMSE 如下。

| 量 | H1 | H4 | H8 | H16 | H32 |
|---|---:|---:|---:|---:|---:|
| 基座位置 m | .0019 | .0115 | .0209 | .0304 | .0660 |
| 基座姿态 rad | .0089 | .0663 | .1111 | .1685 | .3303 |
| 基座线速 m/s | .1687 | .1552 | .1607 | .1646 | .1992 |
| 腿位置 rad | .0173 | .0969 | .1333 | .1558 | .1497 |
| 臂位置 rad | .0238 | .1517 | .2190 | .2386 | .2456 |
| 轮速 rad/s | 3.068 | 1.941 | 3.206 | 2.697 | 2.262 |
| TCP 位置 m | .0070 | .0650 | .1300 | .1546 | .1608 |
| 球位置 m | .0042 | .0398 | .0817 | .1325 | .2133 |

第 1500 周期 H8 TCP/腿/臂位置 RMSE 分别 0.0632 m、0.0811 rad、0.1532 rad，后续 500 周期误差反而增加。实际动作索引、单位、方向映射及 20 ms 积分审计未发现错误，短期响应方向改善，轮速长时域响应、J6 幅值和多步位置误差仍不足以支持可靠的闭环学习。[周期 1500 各通道响应](results/m1_supermimic_action_contract_and_stability/wm_cycle1500.json) · [周期 2000 各通道响应](results/m1_supermimic_action_contract_and_stability/wm_cycle2000.json)

### 最终策略真实奖励与辅助回归

在同一四个开发场景上单独使用 CPU Actor 重放，成功 Residual Controller 完成 10 次辅助捕获、10 次合法释放，无辅助掉球，球体捕获前高度相对出生为 −0.462 至 −0.329 mm，TCP 至球距离 7.65–15.11 mm；实际抬升和稳定落框各 10 次，四个任务成功。新周期 2000 Actor 的真实步均奖励 −1.115，滑移 −1.405，最差单步总奖励 −59.31，P1 为 −16.34。该独立 CPU 复跑 1/4 跌倒（与训练内 GPU Actor 的 2/4 不同），没有任何捕获、抬升或落框。两组评估均显示策略没有达到正常跟踪。全量逐轮实际物理观测记录中的最负单步滑移项为 −391.12，其余惩罚项最负值包括掉球 −15、跌倒 −7、碰撞 −2、动作变化 −0.0609，滑移的负尾依然是主要风险。[实际逐项统计、各次捕获/释放及最大样本](results/m1_supermimic_action_contract_and_stability/trained_physical_rewards.json)

固定周期 2000 Replay 32 个起点的完整闭环 H32 过程/终端对照中，过程回报已为负值，而终端价值贡献仍然很高。

| 量 | A 当前尺度 | B 全量 0.02 | C 连续项 0.02 |
|---|---:|---:|---:|
| H32 process return | −31.409 | −0.628 | −0.634 |
| Terminal bootstrap | 626.448 | 626.448 | 626.448 |
| TD(λ) target 均值 | 728.995 | 737.297 | 737.271 |
| Process 梯度 | 2,492.32 | 49.85 | 46.67 |
| Bootstrap 梯度 | 5,321.77 | 5,321.77 | 5,321.77 |
| 总 Actor 梯度 | 4,763.92 | 5,299.71 | 5,300.38 |
| 假想 Adam 参数增量 L2 | 0.01514 | 0.01429 | 0.01429 |

滑移项单独的过程梯度范数达 2263.28，次高线速度跟踪 338.33，滑移单步最小值 −104.85，P1 −18.95。终端价值梯度范数超过过程梯度两倍，随训练过程价值贡献呈现明显偏离。固定 Critic 的诊断中，把奖励乘 dt 会进一步减弱连续过程相对于 bootstrap 的学习信号。按照当前证据，下一步应先解决观测统计截断、WM 动作响应精度及 Critic 价值尺度审计，再决定是否整体校准奖励时间单位。真实和想象的现有逐项奖励定义均保持一致。[第 2000 周期逐项回报和梯度](results/m1_supermimic_action_contract_and_stability/dt_reward_cycle2000.json)

同一批闭环想象中，32 步的全部有效预测状态均有限。H1/H8/H16/H32 的活跃行分别为 32/32/32/31，平均生存权重为 1.000/0.947/0.937/0.923。对应最大基座线速度分量 1.90/2.12/1.79/1.12 m/s，最大轮速分量 13.46/19.53/11.45/21.40 rad/s，最大机械臂速度分量 30.65/27.78/13.76/18.85 rad/s。活跃行 Target Critic 输出均值从 H1 的 577.13 增至 H32 的 931.30，仍需审计价值外推。逐步统计包含 raw logits、速度峰值、各项奖励、生存权重和 Critic 输出。此固定闭环样本未再出现历史量级的状态爆炸，但有限预测轨迹仍有明显价值与响应误差。

## 阶段验收结论

- **动作空间修复通过。** 四个膝关节的目标工作方向由生成器站姿和已验证正常运动范围约束，实际编译模型、关节轴、符号和 Motor23 标定没有改变。全量参考及成功 Controller 动作覆盖率 100%，新 Actor 极端及 OU 动作验证通过，所有保留阶段评估均无反向膝目标及实际反向位置。
- **真实有效性与短程数值验收通过。** 人工注入异常验证仅异常环境恢复，统计和 Replay 保留正常有限数据。正式配置 2000 周期完成，超过历史 1550 周期崩溃点，WM 梯度峰值 15.677，真实有效转移比例 100%。旧崩溃批次缺少对应的逐步状态与损失，无法确定当时具体哪个张量首先产生非有限值；滑移平方项的极端速度敏感性、历史 QACC 时间线及本轮实测梯度表明有明确风险，但观察还不能建立唯一因果链。
- **正式策略验收未通过。** 周期 500 以后跟踪性能退化，最终开发集 2/4 跌倒且无有效捕获。固定 Actor 统计出现严重饱和，后轮 H8 响应方向错误、H32 灵敏度大幅失真、J6 H1 幅值不足，过程奖励与 bootstrap 也存在较大梯度失衡。辅助协议通过旧成功 Controller 十球物理回归，但新 Actor 尚未学会到达、抬升和放置。独立测试布局 16 也显示后期全身位置误差提高。

正式 360 分钟训练暂缓。后续应在本轮既定网络和控制合同下针对观测统计及 WM 响应精度开展验证，并结合实际 Critic value 分布核对 TD(λ) 的尺度与外推误差。若后续短训通过上述策略和动力学验收，再以独立新目录启动正式训练。候选命令（未执行，使用前文同一组 `args`）如下。

```bash
formal=$(mktemp -d "$logs/supermimic_action_stability_formal.XXXXXXXX")
python -u scripts/m1_supermimic_training.py train "${args[@]}" \
  --max-minutes 360 --checkpoint-every-minutes 30 \
  --checkpoint-at 0 300 500 1000 1500 2000 \
  --eval-every-steps 3000000 --output "$formal/train" 2>&1 | tee "$formal/run.log"
```

已完成的短训保留阶段可直接播放；将 checkpoint 参数切换为 `train/best` 或 `train/latest` 可查看不同阶段，以下使用固定保留场景 16。

```bash
run="$logs/supermimic_action_stability_short.nI6SrIQK"
python scripts/m1_supermimic_training.py play \
  --controller "$controller" --clean "$clean" \
  --checkpoint "$run/train/latest" --episode-id 16 --cpus 0
python scripts/m1_supermimic_training.py diagnose \
  --controller "$controller" --clean "$clean" --snapshots "$snapshots" \
  --checkpoint "$run/train/latest" --per-count 4 --probes 24 --device cpu \
  --output "$(mktemp -d "$run/recheck.XXXXXXXX")/wm"
```

最终回归在 `go2_unilab` 环境运行 `test_m1_tracking_validity.py`、`test_m1_supermimic_tracking.py`、`test_m1_command_latent.py`、`test_m1_dynamic_multiball.py`、`test_m1_alternating_training.py`、`test_m1_student_bc.py` 共 46 项通过（8.94 s），完整 `test_m1_supermimic_alignment.py` 共 39 项通过（6.52 s）。共 85 项通过，包含 CUDA 动作梯度对拍、实际 native 失稳注入、历史控制、模拟积分及轮接触 Jacobian。警告为既有 Torch JIT API 弃用警告。[测试记录](results/m1_supermimic_action_contract_and_stability/test_results.json)

本轮没有开始六小时长训，保留旧实验、原 Motion Bank、RSI 快照池及历史 checkpoint。

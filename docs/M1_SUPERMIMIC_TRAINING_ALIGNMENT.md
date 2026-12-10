# CoMotive M1 Teacher 训练机制对齐

本次从 `d115effec092259b84d4a5ee7b4967e6992b16cc` 开发。上一轮约 2 亿个控制步后，最终权重在独立集 20/20 场景失稳。双向动作替换把当时的直接失稳原因定位到 12 路腿位置动作。本次单独修复了动作坐标和学习链路。首帧零动作物理测试通过，8 步 World Model、32 步 Actor BPTT、连续 Survival、imagined GAE 与 checkpoint 在 CPU 和 CUDA 均已运行。短测数据用于检验实现和资源需求，真实闭环抓放能力仍待长训后的独立评估。 [上一轮退化报告](M1_DYNAMIC_MULTIBALL_TEACHER_REGRESSION.md) · [逐场证据](../results/m1_multiball_teacher_regression/results.json)

## 官方实现与 M1 对齐范围

审计官方 `HybridRobotics/supermimic` 的 `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`。Runner 每条外层步收集每环境一个 transition，`Ratio` 根据新数据量累积学习预算。它将一个周期拆成 10 次独立 WM 更新及一次政策学习。官方 Replay 容量单位是**每环境控制帧**。官方当前切窗返回 8 帧状态，`_rollout` 实际评分 7 次预测，调度分母仍用 8；M1 存储真实步后 `next`，每窗口评分 8 个 transition，按实际定义计预算。 [Runner](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py) · [WM Learner](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/wm_learner.py) · [Replay Buffer](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/replay_buffer.py)

| 机制 | 退化版本 M1 | 官方当前提交 | 对齐后 M1 目标配置 |
| --- | --- | --- | --- |
| World Model | SiLU 384/384/256，79D 残差 | 2048/2048/2048，Linear/LayerNorm/GELU，表示层积分 | SiLU 1024/1024/1024，根位姿按 twist 积分；384/384/256、512/512/512、2048/2048/2048 可配置 |
| WM 时域 / effective / micro | 5 / 256 / 256 | 8 / 2048 / 2048 | 8 / 2048 / 512 |
| WM 更新 | 每 collection 一次 | 每学习周期 10 次 | 每周期 10 次；各次独立采样和 optimizer step |
| Actor imagination 时域 / effective / micro | 5 / 256 / 256 | 32 / 4096 / 4096 | 32 / 4096 / 1024 |
| Replay Ratio | 2048×24 下名义 0.026× | 16× | 配置 16×，分别记录实际预测量与有效预测量 |
| Replay 容量 | 3 个 24 帧采集块，窗口局限于单块 | 每环境 1000 帧环形存储 | 每环境 192 帧环形存储；跨采集块取窗 |
| Imagination termination | 复用物理布尔 fall | 参考高度和倾斜误差的最大归一化风险经 sigmoid | 复用 M1 真实物理门槛，分别按米和倾斜代理量设置 softness |
| Survival | 布尔 AND | 浮点累乘保留梯度 | FP32 浮点累乘，保留梯度；硬任务边界独立 |
| Critic 与 GAE | 真实 rollout；损失额外乘 0.04 | 想象轨迹，soft GAE；5 epochs × 4 batches | 默认想象 GAE；保留 `real_gae` 对照，默认同官方 epoch/batch |
| Bootstrap | 末状态价值截断到 ±30 | `gamma^H · survival · V`，奖励上界推导 `V_max` | 同公式，仅上界截断；正常换球在边界估值 |
| Optimizer | AdamW，Actor 1e-4，WM/Critic 3e-4，beta2 默认 .999 | 其余参数用 fused Adam；中间 Linear 权重用 Muon；LR 2e-4，Actor Adam beta2 .95 | Adam，无 weight decay，三模块 2e-4，Actor beta2 .95，保留 M1 Actor 小输出层初始化 |
| Gradient clipping | 全局范数 1 | 全局范数 1，随后 Actor 逐元素限幅 0.1 | 同顺序，完整有效批量累积后执行一次 |
| Normalization | 固定尺度，世界 XY/yaw，动作零点与观测共享 | 经验状态和标定后动作归一化，表示层显式使用物理积分 | 固定 M1 物理尺度，模型输入使用 Heading Frame 和实际裁剪动作，动作标定独立 |
| 计算精度 | FP32 | CUDA MLP BF16，物理量 FP32，有 compile/CUDA Graph | FP32 默认，可选 CUDA MLP BF16，物理量与累积 FP32，eager |
| 预热 | 每轮直接更新 Actor | 有编译捕获预热；Runner 随 WM 交替更新 policy | M1 可配置仅 WM 周期及独立 8 步 tilt RMSE 条件 |

Actor–Critic 的 `gamma=.99`、`lambda=.95`。本轮沿用 M1 每控制步的未乘 dt 奖励，所以 V 的上界为各正奖励项的上界和除以 `1-gamma`。默认夹爪权重 0.35 时 `V_max=2170`。Actor loss 取有效批量上的负累计回报均值，移除了旧的额外除 horizon。日志记录 successor value 的最小值、均值、最大值和超过上界的比例。官方使用 dt 缩放的奖励及对应的价值上界。M1 保留既有事件奖励尺度。 [Policy Learner](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py) · [WorldModelEnv](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/envs/world_model_env.py) · [Optimizer](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/learner_utils.py)

### 接口、表示及学习边界

- Teacher 保留 93D 本体、4D 当前任务、3D 显式速度命令、252D 未来参考、64D latent、164D Actor 输入和 23D 完整动作。编码器未来窗口仍是 50 Hz 的 `[0,2,5,10,20,35]`，最远 0.70 s。想象时域 32 帧对应 0.64 s，每一步重取该想象状态及对应目标、命令和未来参考。1–4 球继续使用同一网络和动态参考库。动作由 Actor 经 tanh 独立输出。
- 79D 对外物理状态仍含世界根位置和姿态、世界根线速度和角速度、22 关节和两夹指、当前球、真实 TCP、夹指接触及 TCP 速度。模型内部移除绝对 XY/yaw，机器人速度、TCP 与球相对位移等在 Heading Frame 中表示，再将预测的向量增量转回世界坐标。Actor 的根速度观测仍使用机身系。根位置和姿态用当前与预测 twist 的均值进行 50 Hz 积分。模型只输出其余 72D 的变化，避免将根位姿与预测的速度解耦。四轮仅预测速度，绝对轮角保持零。四元数每步归一化，TCP 预测与上一帧半球对齐，损失对 `q/-q` 等价。官方还通过关节加速度级预测和前向运动学显式积分，M1 保留其余物理通道的学习残差和固定物理尺度。79D 不描述所有球、脚轮接触力与篮框位置，预测接触及多球碰撞仍有可观测性限制。 [官方表示](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/representations.py) · [官方 Dynamics](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/models.py) · [M1 状态与模型](../src/supermimic/sugarv2/dynamic_reference.py)
- WM 损失按名义物理误差加权，关心根位姿和速度、腿位姿和速度、轮速、臂位姿和速度、夹指位置和速度、TCP 位姿与速度、球位置和速度、双指接触共 17 组。根姿态、腿位置、TCP 位置和夹指位置的标称误差分别为 0.10 rad、0.10 rad、0.05 m、0.008 m。先按组取通道均方再除名义误差平方。Micro-batch 分子按有效 transition 求和，统一除完整有效批量的有效 transition 数。Actor 按初始状态数加权。
- Replay 每帧每环境 915 B，192×2048 分配 359,792,640 B，约 343.1 MiB。保留 clip、frame、gate、实际动作、目标球、mode、换球及物理 done，并始终以同一环境连续取窗。真实终止那一步的前后物理状态可以用于拟合，Reset 后状态从新窗口起算。跨球 transition 排除出 WM 监督。想象到换球时停止旧球预测，通过场景中下一球的初始位置和预测机器人状态做 Critic 边界 bootstrap。被碰动过的下一球仍可能与该先验不同。回传时在该边界切断 GAE trace，真实 rollout 的 GAE 则可跨正常换球并使用当时真实新目标观测。
- 真实物理用原高度与倾斜门槛做硬终止，抓取超时、掉球、投放超时、任务完成仍走原门控。想象中按 `sigmoid(max((floor+0.18-z)/0.025, (tilt-0.293)/0.035))` 计算失稳概率，`tilt=2*(qx²+qy²)`。该概率同时进入原 -7 失稳代价和 `survival *= (1-p)`。任务边界另外屏蔽无效动力学段。WM 和 Critic 在 Actor 更新时冻结参数，继续通过二者的输入传播梯度。
- 每个正式配置采集块产生 49,152 个真实 transition，一个学习周期计划预测 163,840 个 transition，平均调度 4.8 个周期。预热默认完成 64 个 WM 周期。可选 `warmup_max_tilt_rmse` 在首次学习 Actor 前要求留出验证的 8 步 tilt RMSE 达标，默认预算门控未指定误差阈值。日志按采集块记录 real/imagined transitions、各 optimizer 更新次数、所有学习阶段时间、实际 Replay Ratio、leg/wheel/arm/jaw 的动作饱和率、显存和内存。 [学习器](../src/supermimic/sugarv2/dynamic_learning.py) · [训练入口](../src/supermimic/sugarv2/dynamic_train.py) · [目标配置](../configs/m1_supermimic_aligned.yaml)

## 动作默认姿态与范围

使用上一轮 80 条合格参考，共 347,985 帧。1–4 球各有 32、16、16、16 条。18 个位置关节的首帧最大差异约 `3.6e-15 rad`，所以采用经审核的第一条首帧，消去低于 `1e-5 rad` 的数值零。如果输入库的首帧不一致，`--birth-reference` 可显式指定已核验的出生参考。动作仍按既有 actuator 顺序映射，四个轮速度槽与腿关节槽交错。腿与臂命令为 `q_default + q_scale * tanh(logit)`，边界按实际物理关节与执行器限位裁剪。尺度取相对出生关节的最大偏移加裕度，裕度取偏移的 10% 并限制在 0.035–0.15 rad。轮速尺度为 9 rad/s，夹爪映射保留 0–50 mm 每指。动作限位、默认姿态和尺度一经建立便固定，在线参考超包络只记下拒收原因。模型也以裁剪后的归一化动作拟合。Actor 观测与未来参考继续使用旧中点和尺度作为特征归一化，物理目标使用独立的动作坐标。 [动作标定](../src/supermimic/sugarv2/dynamic_actions.py)

| 关节 | 旧零点 | 新零点 | 旧尺度 | 新尺度 | 物理限位 rad | 参考范围 rad | 有效目标范围 rad | 参考归一化范围 | 覆盖 | 动作区间受裁剪 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | ---: | ---: |
| FAR_ABAD_JOINT | 0.0118 | 0.0000 | 0.4811 | 0.2679 | [-0.6970, 0.5230] | [-0.2093, 0.2329] | [-0.2679, 0.2679] | [-0.7813, 0.8694] | 100% | 0.0% |
| FAR_HIP_JOINT | 1.0497 | 0.9919 | 0.4064 | 0.2392 | [-2.4430, 2.4430] | [0.9033, 1.1961] | [0.7527, 1.2311] | [-0.3703, 0.8537] | 100% | 0.0% |
| FAR_KNEE_JOINT | -2.2272 | -1.8147 | 0.8297 | 1.0805 | [-2.8010, 2.8010] | [-2.7970, -1.6575] | [-2.8010, -0.7341] | [-0.9091, 0.1455] | 100% | 4.4% |
| FBL_ABAD_JOINT | -0.0119 | 0.0000 | 0.4810 | 0.2679 | [-0.5230, 0.6970] | [-0.2329, 0.2091] | [-0.2679, 0.2679] | [-0.8694, 0.7804] | 100% | 0.0% |
| FBL_HIP_JOINT | 1.0496 | 0.9919 | 0.4064 | 0.2391 | [-2.4430, 2.4430] | [0.9033, 1.1960] | [0.7528, 1.2310] | [-0.3706, 0.8536] | 100% | 0.0% |
| FBL_KNEE_JOINT | -2.2277 | -1.8147 | 0.8302 | 1.0815 | [-2.8010, 2.8010] | [-2.7979, -1.6574] | [-2.8010, -0.7332] | [-0.9091, 0.1454] | 100% | 4.4% |
| RAR_ABAD_JOINT | 0.0064 | 0.0000 | 0.4342 | 0.2156 | [-0.6970, 0.5230] | [-0.1678, 0.1806] | [-0.2156, 0.2156] | [-0.7784, 0.8377] | 100% | 0.0% |
| RAR_HIP_JOINT | -1.2076 | -0.9919 | 0.5406 | 0.5460 | [-2.4430, 2.4430] | [-1.4882, -0.9270] | [-1.5378, -0.4459] | [-0.9091, 0.1189] | 100% | 0.0% |
| RAR_KNEE_JOINT | 2.0138 | 1.8147 | 0.5734 | 0.5638 | [-2.8010, 2.8010] | [1.7004, 2.3272] | [1.2509, 2.3784] | [-0.2028, 0.9091] | 100% | 0.0% |
| RBL_ABAD_JOINT | -0.0028 | 0.0000 | 0.4297 | 0.2075 | [-0.5230, 0.6970] | [-0.1725, 0.1669] | [-0.2075, 0.2075] | [-0.8313, 0.8043] | 100% | 0.0% |
| RBL_HIP_JOINT | -1.2061 | -0.9919 | 0.5387 | 0.5422 | [-2.4430, 2.4430] | [-1.4848, -0.9274] | [-1.5340, -0.4497] | [-0.9091, 0.1190] | 100% | 0.0% |
| RBL_KNEE_JOINT | 2.0121 | 1.8147 | 0.5711 | 0.5594 | [-2.8010, 2.8010] | [1.7010, 2.3232] | [1.2553, 2.3740] | [-0.2031, 0.9091] | 100% | 0.0% |
| piper_x_joint1 | 0.0017 | 0.0000 | 0.4117 | 0.0384 | [-2.6180, 2.6180] | [-0.0000, 0.0034] | [-0.0384, 0.0384] | [-0.0002, 0.0893] | 100% | 0.0% |
| piper_x_joint2 | 1.8680 | 0.8000 | 1.4780 | 2.2860 | [0.0000, 3.1400] | [0.8000, 2.9360] | [0.0000, 3.0860] | [0.0000, 0.9344] | 100% | 32.5% |
| piper_x_joint3 | -1.4254 | -0.4000 | 1.4354 | 2.2009 | [-2.9671, 0.0000] | [-2.4509, -0.4000] | [-2.6009, 0.0000] | [-0.9318, 0.0000] | 100% | 40.9% |
| piper_x_joint4 | 0.6842 | 0.3000 | 0.9482 | 1.0147 | [-1.5700, 1.5700] | [0.1460, 1.2224] | [-0.7147, 1.3147] | [-0.1518, 0.9091] | 100% | 0.0% |
| piper_x_joint5 | 0.0039 | 0.0000 | 0.4139 | 0.0428 | [-1.5700, 1.5700] | [-0.0000, 0.0078] | [-0.0428, 0.0428] | [-0.0002, 0.1826] | 100% | 0.0% |
| piper_x_joint6 | 3.0658 | 3.0400 | 0.4358 | 0.0866 | [-3.1400, 3.1400] | [3.0400, 3.0916] | [2.9534, 3.1266] | [-0.0001, 0.5958] | 100% | 0.0% |

J2 向负侧裁剪 32.5%，J3 向正侧裁剪 40.9%。这是出生收纳姿态靠近单侧物理极限、参考主要向另一侧展开造成的。缩小对称尺度至近侧限位会失去已审核的动作覆盖。四种球数各从 P0 做了 150 帧零动作物理仿真。四组均保持站立，末帧四轮均接触地面，未检测到非轮机器人几何与地面接触。根高度从 0.4300 m 下降到约 0.4052 m，最大倾角 0.00770 rad，腿臂零动作目标误差低于 `1e-6 rad`，末帧腿/臂实际最大 PD 跟踪差约 0.0994/0.1724 rad。轮目标严格为零，沉降时实际轮速峰值 2.48 rad/s。每指零动作目标 25 mm，参考出生开度为 50 mm。 [零动作检查入口](../src/supermimic/sugarv2/dynamic_train.py)

## 奖励梯度检查

原根位置、姿态、轮速、底盘线速度、腿和臂关节、TCP 和任务事件项继续使用。夹爪加入可配置的 `0.35 / (1 + mean((jaw-jaw_ref)^2)/0.025^2)` 状态跟踪奖励，通过物理预测状态产生梯度。此项没有参考动作标签。原 TCP 高斯在误差大时饱和，默认保留作为对照。可设 `reward.tcp_kernel: cauchy` 切换到相同尺度的长尾版本，本轮基准和正式配置均使用指数项。

| TCP 误差 m | 高斯奖励 | 高斯梯度范数 / m | Cauchy 奖励 | Cauchy 梯度范数 / m |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1.2000 | 0 | 1.2000 | 0 |
| 0.03 | 1.0738 | 7.95 | 1.0800 | 7.20 |
| 0.09 | 0.4415 | 9.81 | 0.6000 | 6.67 |
| 0.20 | 0.00860 | 0.425 | 0.2021 | 1.68 |
| 0.40 | 3.17e-9 | 3.13e-7 | 0.0578 | 0.275 |
| 0.80 | 5.82e-35 | 1.15e-32 | 0.0150 | 0.0370 |

在规范参考处，密集跟踪项各自达到峰值并有零误差梯度。根位置的高斯尺度为 0.24 m、底盘线速度为 0.20 m/s、轮速 RMS 为 3 rad/s、关节归一化 RMS 为 0.32，和有明显衰减的 TCP 项同属有界密集奖励。近失稳时，风险 sigmoid 在高度阈值的局部导数约为 -10/m，在倾斜代理阈值的局部导数约为 7.14。单元测试直接验证了靠近两个门槛时反向梯度方向，以及大 TCP 误差和夹指偏差时实际奖励函数的梯度。 [奖励与风险函数](../src/supermimic/sugarv2/dynamic_reference.py) · [测试](../tests/test_m1_supermimic_alignment.py)

## 验证和资源

开始时 `ws_supermimic_push_elevator` 中 PID 31404 正在运行 `go2_unilab` 的 Go2 approach-brace 3072 环境训练，affinity 为 0–19。独显 RTX 4070 SUPER 12282 MiB，采样时占 2821 MiB、利用率 71%，训练进程约 2408 MiB。主机 i5-14600KF 14 核 20 线程，RAM 总量约 15.4 GiB，可用 6.9 GiB，Swap 已用约 2.8 GiB。开发通过独立 worktree `/home/yifeiy/ws_supermimic_m1_alignment`，CPU 验证限制在核 19，BLAS/OMP/Torch 各一线程，屏蔽 CUDA。当时只读取训练进程状态，无进程操作、共享文件修改、缓存清理或依赖安装。收到该任务结束的通知后核实 PID 已退出，GPU 仅剩桌面进程，显存占用 407 MiB、主机可用约 8.9 GiB，再开始 CUDA 验证。

16 个针对性测试通过，覆盖 18D 首帧与动作包络、轮速零点、实际动作裁剪归一化、8 步自回归和首步梯度、32 步 BPTT、5 样本拆 2+2+1 的 WM/Actor loss 与梯度及更新结果、Replay Ratio 小数预算、跨 Reset/换球 mask、连续风险/Survival、Critic bootstrap/软 GAE、根位姿的 twist 积分、四元数符号和世界平移／旋转等变性、验证混淆矩阵、旧 schema 拒绝续训。合并既有球任务测试后共 27 项通过，6 项缺少可选本地测试资产而跳过。旧 M1 Action Contract 的 4 项测试在已有的 `supermimic` 环境通过，其中需要 `mjlab` 的一项在基线和本版的 `go2_unilab` 都无法导入。另运行 Python 编译、Ruff `F,I` 和 `git diff --check`。Ruff 规则范围为语法引用和导入，依赖包发出 36 条 TorchScript deprecation warnings。

CPU 32 环境 × 24 帧 × 4 块完成 3,072 个物理步，3 个学习周期，WM 6 次、Actor 2 次、Critic 4 次。WM 实际 Replay Ratio 1.00×；Actor 共 4,096 个 imagined transitions。第一周期只更新 WM。最后一块 WM loss 约 1.35，Actor loss -61.66，Critic loss 563.11，encoder、显式命令、夹爪梯度约 `3.00e-5`、`3.18e-5`、`5.41e-3`。CPU 续训另外完成 1,536 步并恢复 optimizer、计数、参考 ID 和随机数，四球 checkpoint 回放执行 32 帧。恢复时重新建物理环境与 Replay。另以 16 环境运行真实 GAE 对照，在墙钟预算到点后保存，共执行 384 个物理步、1 次 Actor 和 2 次 Critic 更新。早期 loss 只描述本次短测。

### CUDA 有界测试

| 环境 | 精度与模型 | 真实步数 | 训练耗时 s | WM / Actor / Critic 更新 | 实际 WM Replay Ratio | Torch 峰值保留显存 MiB |
| ---: | --- | ---: | ---: | --- | ---: | ---: |
| 32 | FP32，384/384/256 | 3,072 | 9.29 | 6 / 2 / 4 | 1.00× | 174 |
| 32 | BF16 MLP，384/384/256 | 3,072 | 9.36 | 6 / 2 / 4 | 1.00× | 200 |
| 128 | 根姿态积分前，FP32，1024/1024/1024 | 12,288 | 7.79 | 10 / 1 / 20 | 13.33× | 2,050 |
| 2048 | 最终版，FP32，1024/1024/1024 | 245,760 | 166.55 | 240 / 24 / 480 | 16.00× | 2,724 |

32 环境 CUDA 对照使用同一 seed，末块 WM loss 1.376694 / 1.376706，Actor loss -61.3287 / -61.3280，Critic loss 547.810 / 547.795。保留正式配置的 FP32。10 次独立 WM 更新、2048/512 WM 有效／微批和 4096/1024 Actor 有效／微批均在 2048 环境同时运行。2048 满规模 BF16、2048 隐藏宽度和所有批量组合未扫描。

2048 最终版共 491,520 个 WM 窗口，预测 3,932,160 次，其中有效 3,931,040，实际有效比例 15.995×。Actor 从 98,304 个真实状态展开 3,145,728 个想象 transition，有效 3,138,967。采集、WM、Actor、Critic 各耗时 9.07、70.46、85.23、1.53 s。物理步进约 36,639 步/s、采样约 27,100 步/s、包括学习约 1,476 步/s。主进程峰值 RSS 约 3,779 MiB，运行中最低可用 RAM 约 5,131 MiB。单个在线 worker 尝试 6 条、入库 4 条，其中 3 条不同 ID 被物理 Reset 命中，共 4 次。库从 80 增至 84 条。场景 Reset 的 TCP 误差小于 0.6 μm，三种多球 handoff 的物理状态变化均为零。

最后一块 WM loss 0.2115，Actor loss -229.31，Critic loss 133.63，平均实际 reward 2.245。Encoder、命令和夹爪梯度分别为 0.00521、0.000821 和 0.07097。Critic successor 值在约 43.9–275.5，均值 220.2，截断率 0。63 个已结束 Episode 中没有失稳，也没有真实抓取或投放。全部轮次已写入日志，第 2、4、5 个采集块的 checkpoint 均成功保存。

### 独立 World Model 验证

训练中每次从预留环境行采样，排除出 WM/Actor/两种 Critic 的学习样本。可用真实姿态、动作和步后状态评估 1、5、8、16、32 步的 RMSE 与失稳的 TP/FP/FN/TN、Recall、Precision、FPR、漏报率。实际终止后、目标切换后及轨迹末尾 padding 均遮罩。诊断命令另用 20 个未入训练库的布局，分别施加站立、直行、转向、腿命令扰动及侧倾/角速度扰动，通过原自由体物理记录连续轨迹。没有使用这些探针动作训练策略。

最终版由全新的初始权重完成相同预算后，侧倾探针的单步根姿态 RMSE 从独立预测四元数增量时的 0.131 rad 降至 0.00866 rad。同一 20 次真实终止从全部漏报改善为 14 次检出、6 次漏报，174 个正常单步无误报。这说明根姿态约束修复了短时不受速度约束的旋转，但模型仍缺少大扰动下的多步覆盖。

| 预测步长 | 侧倾有效窗口 | TP / FN / FP / TN | 召回率 | 根姿态 RMSE rad |
| ---: | ---: | --- | ---: | ---: |
| 1 | 194 | 14 / 6 / 0 / 174 | 70% | 0.0087 |
| 5 | 124 | 0 / 12 / 0 / 112 | 0% | 0.0855 |
| 8 | 91 | 0 / 8 / 0 / 83 | 0% | 0.1306 |
| 16 | 36 | 0 / 5 / 0 / 31 | 0% | 0.2275 |
| 32 | 2 | 0 / 1 / 0 / 1 | 0% | 0.3266 |

单步侧倾 precision 100%，误报率 0%，漏报率 30%。5 步及以上没有正预测，precision 无分母。正常站立、直行、转向三组 8 步根姿态 RMSE 为 0.0063、0.0062、0.0093 rad，32 步为 0.0477、0.0436、0.0423 rad。实际腿扰动没有触发终止，但该组 32 步误报 20/500，根姿态 RMSE 0.353 rad。侧倾探针包含较大外加初始倾斜和空中支撑缺失，5 轮短测的物理 Replay 没收集到失稳。有效抓放和大扰动长时域预测仍需依据有失稳样本的正式训练后验证。

同一份 2048 短测策略在 20 个独立场景从完整出生状态开始实际闭环执行，关闭 RSI 和探索。1–4 球各 5 场，所有场景维持站立，以首球超时终止，运行 7.70–12.68 秒。全组有效抓取和投放均为零。以此核验开局没有复现旧权重的 0.8 秒全场失稳。150 分钟任务使用同样的动作坐标和有效批量，从头训练并保留 64 个仅 WM 学习周期。

## 复现命令

命令在包含本提交的代码目录运行。若使用独立 worktree，将 `assets` 设为原仓库目录。所有例子的输出放入新目录，正常训练会按指定采集块间隔及时间结束保存 checkpoint。

```bash
conda activate go2_unilab
assets=/home/yifeiy/ws_supermimic_sugarv2
export PYTHONPATH="$PWD/src:$PWD:$assets/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
root="$assets/logs"
scene="$root/m1_unilab_physics_benchmark/scene/scene.xml"
banks=(--bank "$root/m1_dynamic_center32" --bank "$root/m1_multiball/train_2"
       --bank "$root/m1_multiball/train_3" --bank "$root/m1_multiball/train_4")
heldout=(--bank "$root/m1_multiball/eval_1" --bank "$root/m1_multiball/eval_2"
         --bank "$root/m1_multiball/eval_3" --bank "$root/m1_multiball/eval_4")
mkdir -p logs
out=$(mktemp -d "$PWD/logs/m1_alignment_repro.XXXXXXXX")
cli=(python -m supermimic.sugarv2.dynamic_train)
cpu=(0 2 4 6 8 10 12 13 14 15 16 17)

# 首帧、动作范围和真实零动作仿真
"${cli[@]}" audit-actions --scene "$scene" "${banks[@]}" --output "$out/actions.json"
"${cli[@]}" zero-action --scene "$scene" "${banks[@]}" --cpu-ids 19 --steps 150 --output "$out/zero.json"

# 全部新增单元测试和动态换球回归测试
CUDA_VISIBLE_DEVICES= taskset -c 19 python -m pytest -q \
  tests/test_m1_supermimic_alignment.py tests/test_m1_dynamic_multiball.py
# 按子功能重复执行时，分别使用 -k 'wm_micro or autoregressive'，
# -k 'actor_32 or handoff_bootstraps'，或 -k 'replay_ratio or replay_wrap'。

# 有界学习 Smoke Test
CUDA_VISIBLE_DEVICES= taskset -c 19 "${cli[@]}" train --device cpu --cpu-ids 19 \
  --scene "$scene" "${banks[@]}" --envs 32 --steps 24 --iterations 4 \
  --learning-config configs/m1_supermimic_smoke.yaml --checkpoint-every 2 --output "$out/smoke"

# GPU 目标有效批量 benchmark。将预热设为 0，以短预算覆盖 Actor/Critic 路径。
BENCH_CONFIG="$out/target.yaml" python - <<'PY'
import os
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path("configs/m1_supermimic_aligned.yaml").read_text())
cfg["learning"]["warmup_cycles"] = 0
Path(os.environ["BENCH_CONFIG"]).write_text(yaml.safe_dump(cfg))
PY
"${cli[@]}" benchmark --device cuda:0 --cpu-ids "${cpu[@]}" --scene "$scene" "${banks[@]}" \
  --envs 2048 --steps 24 --iterations 5 --learning-config "$out/target.yaml" \
  --online-workers 1 --worker-cpus 19 --online-attempts 6 --online-seed 310000 \
  --checkpoint-every 2 --output "$out/gpu_benchmark"

# 独立物理验证以及四球回放
"${cli[@]}" validate-wm --checkpoint "$out/gpu_benchmark/teacher.pt" "${heldout[@]}" \
  --cpu-ids 19 --output "$out/diagnostics.json"
"${cli[@]}" evaluate --checkpoint "$out/gpu_benchmark/teacher.pt" "${heldout[@]}" \
  --steps 750 --output "$out/policy_eval.json"
"${cli[@]}" replay --checkpoint "$out/smoke/teacher.pt" --bank "$root/m1_multiball/eval_4" \
  --ball-count 4 --steps 32 --output "$out/replay.npz"

# 可选，续训只接受本轮兼容版本。重新建立 Rollout 和 Replay。
CUDA_VISIBLE_DEVICES= taskset -c 19 "${cli[@]}" train --resume "$out/smoke/teacher.pt" \
  --envs 32 --steps 24 --iterations 2 --cpu-ids 19 --device cpu --output "$out/resume"

# 全新 2048 环境 Teacher。只使用已审核 bank，新建网络与优化器。
"${cli[@]}" train --device cuda:0 --cpu-ids "${cpu[@]}" --scene "$scene" "${banks[@]}" \
  --envs 2048 --steps 24 --minutes 150 --learning-config configs/m1_supermimic_aligned.yaml \
  --config experiments/m1_motion_generation/20261209_dynamic_multiball/randomization.yaml \
  --online-workers 1 --worker-cpus 19 --online-attempts 0 --online-seed 410000 --checkpoint-every 10 \
  --output "$out/teacher_150min"
```

Checkpoint 使用 `m1_dynamic_command_latent_aligned_v3`，记录动作定义、归一化、模型容量、有效与微批量、想象时域、风险、奖励版本、Critic 模式、比例预算、优化器、随机数及参考库顺序。旧 V1/V2 可按原坐标回放。使用 `--bank-from-checkpoint` 时只提取路径和场景元数据，用 meta tensors 跳过旧权重，仍然新建所有网络。线上收尾新参考在恢复时重新检查动作包络。正式进程使用新目录，旧结果和日志仍可作为对照。

## 可选的抓后持球辅助

`train --assist-hold` 在仿真中复用旧 Teacher 的抓后 CONNECT 辅助。只有当前球真实双指接触通过原 12 帧抓取门控、球心达到原 35 mm 抬升阈值且夹爪命令仍低于 30 mm 时才接合。接合点取实测球心相对工具的位置。夹爪继续由 Actor 控制。连续三帧命令达到 30 mm 会立即解除辅助。球底在篮框开口和框沿上方才记为合法释放，随后仍需真实篮底接触、静止及机械臂安全撤离。提前开爪计掉球。Reset 清除约束，后续目标有各自的约束槽。

Replay 记录每次物理预测是否在辅助下步进。World Model 学习及 BPTT 共享同一拿起和释放门控，辅助有效时根据 TCP 位姿推导球的跟随状态。原始双指接触字段仍取传感器或模型预测。已知运动学用于辅助阶段的球状态近似，物理引擎继续求解实际约束、反力和自由落体。日志按球数分别记录 `assist_engaged`、`assist_active_steps`、`assist_releases`、`assist_drops`。

从旧无辅助 checkpoint 加 `--assist-hold` 可以切换。后续续训继承 checkpoint 的设置，`--no-assist-hold` 可切回。独立 `evaluate` 和 `replay` 默认运行无辅助物理。需要成对对照时显式追加 `--assist-hold`。辅助始于实际抓起，因此首球还抓不起时不会产生辅助介入。辅助运输与投放结果需按对应设置解释。

### 150 分钟训练结果与回放

从头训练 50.43 分钟后在第 98 个采集块切换辅助，从原 checkpoint 续跑 99.59 分钟至第 272 块。总计 13,369,344 个物理控制步。辅助段结束了 18,878 个回合，其中 251 次失稳；真实抓取、落框和辅助介入均为零。参考库最终 473 条。

相同 20 个独立场景从完整出生状态评估，关闭探索和 RSI。第 98 块与第 272 块均为 0/20 失稳、0/20 抓取；每场最近 TCP 至球心距离的中位数由 1.594 m 降至 0.274 m。最终策略有 2/20 场出现指垫触球，双指接触为 0/20。开启辅助复测得到相同结果。最终策略在最近点的单指开度指令中位数为 49.97 mm；首球接触前五帧初始化的诊断也得到 49.99 mm 及 0/20 双指接触。当前仍需改善最后接近和闭爪。

从仓库根目录运行 `./scripts/play_m1_dynamic_teacher.sh 4` 可在 MuJoCo Viewer 中回放最新对齐版 checkpoint 的四球独立场景。第一个参数可选 1 到 4，第二个参数可指定 checkpoint 路径。默认使用无辅助物理，`--assist-hold` 可切换辅助对照，`--headless` 只保存物理回放文件。

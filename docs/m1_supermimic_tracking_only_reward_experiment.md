# M1 SuperMimic 纯参考运动跟踪奖励实验

2026-12-21 · Pure PD · Assisted Grasping · Reference-controlled Gripper

本轮沿用 77e06e5 的动作空间、Encoder/Decoder、结构化 WM、CPU MuJoCo 真实交互及 800/100/100 Motion Bank 划分。依据全身跟踪质量重新定义奖励，与原任务奖励和原 bootstrap 目标分别对照。

## 1. 奖励合同

Baseline 原公式及默认 CLI 行为保持兼容；新增 `--reward-version tracking_only_v1`。两类物理/想象奖励通过同一 `ReferenceTrackingReward.evaluate` 计算，静态配置由 `REWARD_CONFIGS` 选择。定义 $E(x,w,s)=w\exp(-x^2/s^2)$，$P(x,w,s)=w(2-\sqrt{1+x^2/s^2})$。向量使用平方范数；关节组逐通道运算后取平均；速度项沿用原组内平方均值（线速度使用平方范数）。

| 项目 | Baseline | tracking_only_v1 | 激活 |
|---|---|---|---|
| Base XYZ | E(1.0, .35 m) | 拆为 XY 与高度 | 全程 |
| Base XY | 包含于 XYZ | P(.8, .20 m) | 全程 |
| Base height | 包含于 XYZ | P(.8, .05 m) | 全程，当前参考高度 |
| Orientation | .6 exp(−[1−dot²]/.045) | P(1.0, .20 rad)，SO(3) 最短旋转角 | 全程 |
| Leg position | 各关节 .40 指数 − .20 鲁棒项，尺度 .25/.50 rad | P(2.0, .25 rad)，逐关节平均 | 全程 |
| Arm position | 各关节 .30 指数 − .15 鲁棒项，尺度 .25/.50 rad | P(1.5, .25 rad)，逐关节平均 | 全程 |
| Jaw position | E(.10, .008 m) | 0 | 旧全程 |
| TCP coarse | E(.6, .30 m) | E(.25, .30 m) | 全程 |
| TCP fine | E(.6, .09 m) | 0 | 旧全程 |
| Linear velocity | E(.7, .30 m/s) | E(.30, .30 m/s) | 全程 |
| Angular velocity | E(.10, .60 rad/s) | E(.15, .60 rad/s) | 全程 |
| Wheel velocity | E(.35, 3 rad/s) | 同左 | 全程 |
| Leg velocity | E(.15, 1.5 rad/s) | 同左 | 全程 |
| Arm velocity | E(.15, 1.2 rad/s) | 同左 | 全程 |
| Approach | E(.65, .30 m) | 0 | 旧非 PLACE |
| Grasp | +4 | 0 | 旧抓取事件 |
| Placement | +15 | 0 | 旧合法放置事件 |
| Slip | −.5 mean(c(vlat/.15)²) | 0 | 旧软接触 |
| Drop | −15 | 0 | 旧掉球终止 |
| Collision | −2 | −2 | 碰撞 |
| Fall | −7 | −7 | 跌倒转移 |
| Smooth | −.25 mean((m−m_prev)²) | −.02 mean((m−m_prev)²) | 全程，Motor23 归一化坐标 |

原表中 (E(w,s))、(P(w,s)) 省略误差参数。参考姿态取对应时钟帧，等待时仍按现有 Motion Bank 规则将应静止的参考速度置零。姿态误差由相对四元数的向量范数和绝对标量部分经 atan2 求得，四元数正负等价。辅助 CONNECT、物体捕获、实际抬升、稳定落框、当前目标切换及终止条件仍由原物理/参考状态机处理。零权重项输出零，不再构建无用的平方侧滑及任务奖励计算。

理论单步全连续正奖励上界 7.45，γ=0.99 时全局折扣上界为 745；无正事件加成。原合同上界 646。新核心 P 的状态误差导数为 (-we/(s^2\sqrt{1+(e/s)^2}))，向量形式同理。逐关节平均后腿/臂单关节梯度绝对上界分别为 0.667/1.0 reward/rad，机身高度为 16 reward/m，XY 梯度范数 ≤4 reward/m，旋转角 ≤5 reward/rad。在合法动作工作区及已归档 800 条参考极值下，保守组奖励下界为腿 −5.470、臂 −5.558；使用完整机械限位给出的更宽保守下界为腿 −22.940、臂 −15.798。这些是各关节独立最坏误差的保守组合，非观测到的状态。根位置跟踪没有有限全局负下界，保持大误差纠正梯度。

[工作区误差及梯度范围](results/m1_supermimic_tracking_only_reward_experiment/reward_range.json)

## 2. 同状态真实奖励审计

用 12 月 20 日完整 Best 26368、Final 27489，复用上一轮单环境场景 16 和 319。两个奖励对同一真实状态、执行命令、参考帧、事件及上下文计算。实际 reward 调用与共享 evaluate 逐项最大差为 0。场景 16 完成 1529 步并成功，包含接近、转向、抓取、运输、投放、回收。Final 场景 319 312 步跌倒。

| 量 | Best 16 baseline | Best 16 tracking | Final 319 baseline | Final 319 tracking |
|---|---:|---:|---:|---:|
| 单步平均 | 4.282 | 3.866 | 0.233 | −1.876 |
| 单步最小 | −22.757 | −0.927 | −36.841 | −10.676 |
| 腿位置平均 | −0.009 | −0.547 | −0.070 | −1.139 |
| 高度项平均 | — | 0.490 | — | −0.236 |

在同一实际生产场景出生点人工构造理想姿态，逐方向扰动位置、关节，检查误差导数。高度偏差 −0.15m 时，原位置奖励的纠正导数为 +2.04，新高度项为 +15.18 reward/m。零误差时总奖励 7.45 且梯度为零；SO(3) 正负等价、近零有限梯度、5.29rad 严重关节误差仍有纠正梯度均通过测试。

同一场景 16 前 250 个控制步，仅替换控制目标的冻结 Actor 物理对照：

| 指标 | 原 Best | 参考腿部 + 原 Actor 臂轮 | 全参考 PD |
|---|---:|---:|---:|
| 腿 RMSE (rad) | .5947 | .0558 | .0556 |
| TCP RMSE (m) | .0345 | .1298 | .1669 |
| 原奖励均值 | 4.094 | 4.306 | 4.226 |
| 新奖励均值 | 3.891 | 6.543 | 7.119 |
| 新腿部项均值 | −.798 | 1.951 | 1.952 |
| 新高度项均值 | .372 | .711 | .709 |

新奖励明显增大了正常参考姿态的相对优势。上述物理替换仅用于诊断，保留真实 PD 与其他任务状态，不参与训练控制。

**终止风险。** 对完成的真实轨迹逐步计算到 done/switch 的 γ 折扣回报，与同状态假设立即跌倒（本步跟踪值减 7 后终止）比较。Best 16 的非终止步中没有立即跌倒回报更高的样本，最大优势 −11.78；Final 319 的非终止步全部存在该局部反事实优势，最大 +242.83，最负连续回报 −252.35。反事实保持当步状态和奖励不变，并非实际跌倒动力学。它表明在严重偏离时提前终止存在潜在优化诱因。本轮依照约定保留原跌倒惩罚和终止规则，训练需同时监测参考覆盖、跌倒及真实回报。

[真实逐阶段与人工扰动对拍](results/m1_supermimic_tracking_only_reward_experiment/paired_rewards.json) · [前 5 秒物理对照](results/m1_supermimic_tracking_only_reward_experiment/physical_counterfactual.json)

## 3. H32 局部梯度

使用上一轮相同真实状态、历史及实际第一动作 SI 扰动。后续 Actor 和 WM 完整 H32 闭环计算，所有参数固定。方向为目标朝对应参考关节移动；以下为各组过程目标（不含 terminal）的方向导数，正值支持纠正。

| 时间 / 关节 | 原过程 | 原完整 | 新过程 | 新 + 旧 bootstrap（诊断） | 新 raw 过程 |
|---|---:|---:|---:|---:|---:|
| 1.00s FAR_HIP | +0.3584 | +0.2179 | +1.3128 | +1.1722 | +1.426e-03 |
| 1.00s FBL_ABAD | +0.0037 | +0.1152 | +0.4238 | +0.5353 | +7.856e-06 |
| 1.00s RAR_HIP | -0.0062 | +0.1729 | +0.7460 | +0.9250 | +1.244e-02 |
| 1.00s RBL_KNEE | +0.1443 | +0.4903 | +1.6409 | +1.9869 | +1.666e-06 |
| 5.00s FAR_HIP | +0.7025 | +0.4831 | -0.2646 | -0.4840 | -7.794e-04 |
| 5.00s FBL_ABAD | -0.0893 | -0.1845 | +1.1090 | +1.0138 | +9.049e-05 |
| 5.00s RAR_HIP | -0.1524 | +0.3171 | +1.2423 | +1.7119 | +3.635e-02 |
| 5.00s RBL_KNEE | -0.1053 | -0.0736 | +0.6648 | +0.6964 | +2.616e-06 |
| 7.08s FAR_HIP | -0.1239 | -0.0530 | -0.3977 | -0.3268 | -2.247e-04 |
| 7.08s FBL_ABAD | -0.1199 | -0.2690 | +2.1962 | +2.0470 | +2.683e-05 |
| 7.08s RAR_HIP | -0.1618 | -0.2422 | +0.7169 | +0.6365 | +4.082e-03 |
| 7.08s RBL_KNEE | -0.2721 | -0.2707 | +0.6913 | +0.6926 | +8.773e-08 |

原过程 4/12 正向，原完整 6/12，新过程 10/12，新 + 旧 bootstrap 10/12。5s FAR_HIP 的腿部 H32 自身方向 −.559，机身高度 +.166，说明闭环递推已改变腿部直接状态奖励的动作导数；7.08s 的腿部方向 +.393，但臂位置 −.586、高度 −.251。两处残余反向均来自全身跟踪及模型反馈耦合，已关闭的 TCP fine 和 slip 梯度为零。不能以直接状态偏导代替完整动作梯度。饱和 raw 通道的梯度仍较小；不修改动作工作区。

固定训练 Replay 32 起点的参数梯度（使用旧 target 仅作诊断）：

| 初始权重 | 新过程回报 | 过程 L2 | Bootstrap L2 | 过程与核心梯度余弦 | 完整与核心梯度余弦 |
|---|---:|---:|---:|---:|---:|
| 26368 Best | 86.68 | 1220.46 | 341.70 | +.9866 | +.9817 |
| 27489 Final | −25.12 | 1000.53 | 8639.25 | +.9954 | −.2278 |

新过程目标在原异常状态下大幅改善纠正方向，Final 使用继承旧 Critic 时完整梯度仍会反向。新奖励价值必须独立校准。

[局部完整梯度](results/m1_supermimic_tracking_only_reward_experiment/new_reward_posture_gradients.json) · [Best 固定 Replay](results/m1_supermimic_tracking_only_reward_experiment/best_initial_replay_gradient.json) · [Final 固定 Replay](results/m1_supermimic_tracking_only_reward_experiment/old_final_replay_gradient.json)

## 4. 实验设置

训练源为 `logs/m1_multiball/supermimic_action_stability_20261220_0800.3ej3t4DI/train/checkpoints/block_00026368`（54,001,664 真实转移）。实验目录 `logs/m1_multiball/tracking_only_reward.yhbSXyol`。本轮以此 Best 完整物理状态、Replay、探索/RNG、Actor/WM 参数与优化器为共同初始化；A 恢复原 Critic 和原合同；B、C 新建 Critic/Target 与 Adam，旧 Replay 仅复用有效物理转移及连续历史，原奖励标量标为不可用，随真实采集建立新奖励。新/旧奖励与 bootstrap 权重是严格恢复合同的一部分。旧合同默认值保持兼容。训练计数及既有 Actor LR 调度沿用源 checkpoint，B/C 新价值更新计数从零开始，额外校准更新独立记录。

A 原奖励、bootstrap=1；B tracking_only_v1、bootstrap=1；C tracking_only_v1、bootstrap=0，Critic 与 Target 继续训练。两者分别用同一随机初始权重、相同训练布局真实完整 task segment 做校准；每个 segment 在 done/switch 结束，异常/截尾片段剔除。12 个训练布局用于拟合，4 个独立训练布局用于验证，不使用开发或保留测试布局拟合 Critic。以真实 MC γ 回报最小验证 RMSE 选择校准 epoch，Target 同步校准值，恢复训练 RNG 后开始学习。Actor 校准期间冻结。固定 Critic 不做 value clamp。

各组预算为 20 分钟有效墙钟（包含训练内评估、checkpoint 与首次编译，独立价值预校准不计入），2048 env、WM batch 2048 H8×4、Actor batch 4096 H32×1、micro 1024、Critic 20 更新、Replay 512、FP32 Inductor all、CPU 10 个物理线程、OU SI .045/1.35/.045/0、自相关 .95，保留原 RSI 比例及 all-train split。

所有固定开发集评估使用同样 1–4 球布局。替换原任务成功优先的 Best 排序。每个已访问参考帧按实际观测的六项误差（XY、高度、SO3、腿、臂、TCP），尺度分别 .20/.05/.20/.25/.25/.30，求 (1/(1+(e/s)^2)) 平均，重复访问同一帧先求均值，未覆盖帧为零。整个参考长度上取均值，作为覆盖加权质量；随后比较跌倒、参考推进、饱和及轮接触匹配。这样停留及提前结束不能仅凭短前缀小误差获得高分。另记录实际相位 RMSE、真实等待秒数、完整完成、落框和终止原因。

编译对拍使用 Best 固定 Replay 的 Actor micro 1024、WM 2048、H1/H8/H32，先 eager 再 Inductor。H32 过程/终端目标最大差 1.22e−4、相对 L2 4.02e−7，Actor 梯度相对 L2 3.32e−5，TD(λ) 相对 L2 7.81e−6。H8 WM 损失相对 L2 1.24e−5、裁剪后梯度相对 L2 4.54e−6。采用相同 FP32 与已有编译设置。冷准备/编译对拍独立于三组训练预算。[编译对拍](results/m1_supermimic_tracking_only_reward_experiment/compiled_parity.json)

A 首次尝试在周期性梯度取证处触发 Inductor donated buffer 的 retain_graph 限制，尚未到第一个正式周期评估。保留目录 `A_donated_buffer_failure` 及错误日志，从同一个源 Best 重新开始 A。修改取证使用独立 32 起点的 eager H32 图，在正式编译更新之前测量过程、bootstrap 与核心梯度，避免在编译反向图上重复 backward。取证不修改模型、优化器及训练 RNG。

### 4.1 Critic 校准实测

B/C 校准数据、30 个 epoch 的验证轨迹、选择 epoch、初始梯度等输出逐项完全相等。初始化参数哈希验证 A/B/C 的 Actor 与 WM 位级一致，B/C 的 Critic 和 Target 也位级一致。B/C 新 Critic 初始 Adam state 数量为 0，Target 与 Critic 参数一致。校准 16 个训练布局，共 47,026 个完整有效 segment 中的起点。其中拟合 38,972 条，独立验证 8,054 条，无异常 lane 或未完结片段。30 epochs、600 次优化器更新，选择第 30 epoch。

| 真实验证 | 校准前 | 校准后 |
|---|---:|---:|
| MC 回报均值 | 343.946 | 343.946 |
| Critic 均值 | 0.100 | 347.600 |
| 偏差 | −343.846 | +3.654 |
| MAE | 343.902 | 43.216 |
| RMSE | 362.364 | 57.950 |
| 超过理论 745 比例 | 0 | 0 |

校准后固定 Replay 过程 L2 1220.46，bootstrap L2 3529.11，核心梯度 L2 1426.36，过程与核心余弦 +.9866，完整目标与核心余弦 +.3457。真实价值校准明显改善数值误差，但 bootstrap 的局部梯度规模依旧较大。这是 B/C 需要独立比较的原因，C 保留全部 value 诊断及 TD(λ) 更新，只在 Actor 反传时完全排除 terminal。

[校准 B](results/m1_supermimic_tracking_only_reward_experiment/calibration_B.json) · [校准 C](results/m1_supermimic_tracking_only_reward_experiment/calibration_C.json) · [初始化 A](results/m1_supermimic_tracking_only_reward_experiment/initialization_A.json) · [初始化 B](results/m1_supermimic_tracking_only_reward_experiment/initialization_B.json) · [初始化 C](results/m1_supermimic_tracking_only_reward_experiment/initialization_C.json)

## 5. 三组短训结果

A、C 分别完成约 20.65、20.62 分钟墙钟预算（最终评估完成后退出）。B 在连续两次评估严重退化后于 10.70 分钟安全结束。完整 checkpoint、Replay 及所有周期日志均保存在各自运行目录。三组均从周期 26368 开始。

| 量 | 初始化 Best | A Final 27466 | B Final 27001 | C Best/Final 27627 |
|---|---:|---:|---:|---:|
| 新增真实转移 | 0 | 2,248,704 | 1,296,384 | 2,578,432 |
| 新增 Actor 更新 | 0 | 1098 | 633 | 1259 |
| 腿 RMSE rad | .6023 | .5373 | .5456 | **.0309** |
| 臂 RMSE rad | .2136 | .2224 | .4855 | **.0108** |
| Base XY RMSE m | .0548 | .0503 | .6961 | **.0186** |
| Base height RMSE m | .0588 | .0358 | .1204 | **.0036** |
| Base SO(3) RMSE rad | .1369 | .1199 | .3825 | **.0126** |
| TCP RMSE m | .0302 | .0313 | .7074 | **.0177** |
| 参考覆盖率 | 99.95% | 99.95% | 3.73% | 99.95% |
| 末帧推进比例 | 99.97% | 99.97% | 3.73% | 99.97% |
| 覆盖加权跟踪质量 | .6818 | .7262 | .0125 | **.9932** |
| 动作饱和率（22 个自主通道） | 17.21% | 14.11% | 52.50% | **0%** |
| 轮接触匹配比例 | 75.90% | 70.24% | 38.19% | **89.25%** |
| 平均等待秒数 | .17 | 1.085 | 0 | 0 |
| 等待超时场次 | 0 | 0 | 0 | 0 |
| 完整任务成功 / 4 | 4 | 4 | 0 | 4 |
| 首球辅助捕获 / 4 | 4 | 4 | 0 | 4 |
| 首球实际抬升 / 4 | 4 | 4 | 0 | 4 |
| 稳定落框 / 10 | 10 | 10 | 0 | 10 |
| 跌倒 / 4 | 0 | 0 | 4 | 0 |
| 平均回合控制步 | 4974 | 5020 | 135 | 4966 |

以上为固定开发集 541/588/352/789（依次含 1/2/3/4 球）的各场 RMSE 等权平均。B 的腿部误差只覆盖早期短前缀，覆盖分数已惩罚未访问帧，不能把 B 较小的腿部 RMSE 理解为有效的全回合改善。

![开发集跟踪曲线](results/m1_supermimic_tracking_only_reward_experiment/development_tracking.png)

### 5.1 C 的学习顺序

| 评估时间 min | 周期 | 腿 RMSE rad | 臂 RMSE rad | XY RMSE m | 高度 RMSE m | TCP RMSE m | 覆盖率 | 成功 / 4 | 落框 / 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 初始 | 26368 | .6023 | .2136 | .0548 | .0588 | .0302 | 99.95% | 4 | 10 |
| 5.08 | 26659 | .0721 | .0204 | .1010 | .0063 | .1204 | 13.41% | 0 | 0 |
| 10.64 | 27001 | .0448 | .0183 | .0322 | .0042 | .0349 | 63.18% | 1 | 5 |
| 15.39 | 27309 | .0366 | .0133 | .0244 | .0046 | .0271 | 70.89% | 2 | 5 |
| 20.61 | 27627 | .0309 | .0108 | .0186 | .0036 | .0177 | 99.95% | 4 | 10 |

五分钟时腿和臂的误差已经大幅下降，但底盘定位尚不准确，四场均抓取等待超时（平均等待 4.98 秒）。十分钟时单球完整完成，三场取得首球辅助捕获及真实抬升。十五分钟时单/双球完整完成，三球放置两球，四球首球等待超时。最终四个场景都完成全程参考，平均停滞时间为零，且四场控制时长接近参考原长。这验证了先恢复正常全身姿态再恢复底盘定位和任务推进的学习过程。相对于初始化，最终腿部误差下降 94.87%，臂部下降 94.93%，高度下降 93.93%，TCP 下降 41.30%。训练后真实单环境双球复播也独立确认两个球均完成放置。

### 5.2 饱和及实际观测截断

所有关节的 raw logits P50/P95/max、tanh 导数 P1/P50/P99、动作近边界比例、78D 实际观测截断与各阶段误差保存在逐场 JSON。下表每项为四场统计量等权平均。饱和定义为距策略工作区任一边界 ≤1% 全宽，自主 22 通道统计排除参考控制的夹爪。

| 量 | 初始 | A Final | B Final | C Final |
|---|---:|---:|---:|---:|
| FBL_ABAD 近边界 | 99.94% | 99.97% | 98.30% | 0 |
| RBL_KNEE 近边界 | 99.94% | 99.97% | 98.30% | 0 |
| FBL_ABAD max abs(raw) | 9.18 | 11.33 | 19.35 | .787 |
| RBL_KNEE max abs(raw) | 11.47 | 13.77 | 21.80 | .525 |
| FBL_ABAD tanh 导数 P50 | 1.95e−4 | 3.33e−5 | 7.83e−11 | .9563 |
| RBL_KNEE tanh 导数 P50 | 1.26e−5 | 5.43e−7 | 1.50e−11 | .9939 |
| Actor 最大单通道实际截断率（±15） | 93.21% | 99.94% | 85.92% | .69% |

C 在原固定动作工作区、原 tanh 参数化、原固定观测归一化下恢复了可优化动作区间。最终 J5 位置没有超 ±15 的观测，原高截断通道随正常姿态的恢复下降。剩余最高为 J6 速度 0.69%，其次是后腿关节速度通道 0.125%。由于 C 从历史 Best 已成功恢复，本轮三个对照均保留相同初始 Actor，未混入随机初始化实验。

[所有开发评估逐场数据和阶段误差](results/m1_supermimic_tracking_only_reward_experiment/development_scenes.json) · [开发汇总 CSV](results/m1_supermimic_tracking_only_reward_experiment/development.csv)

## 6. 价值漂移与训练性能

![训练期回报、优化梯度和价值曲线](results/m1_supermimic_tracking_only_reward_experiment/training_curves.png)

| 训练期中位统计 | A | B | C |
|---|---:|---:|---:|
| 真实步均奖励 | 4.088 | −5.827 | 7.160 |
| 过程回报 | 116.38 | −36.67 | 194.31 |
| 终端 bootstrap | 300.68 | 812.98 | 331.44 |
| Critic value | 420.60 | 900.06 | 494.74 |
| TD(lambda) target | 420.59 | 898.97 | 494.54 |
| Actor 裁剪前梯度 L2（全批） | 440.34 | 3801.49 | 23.75 |
| WM 裁剪前梯度 L2 | .872 | 3.577 | 1.120 |
| Critic 裁剪前梯度 L2 | 1171.37 | 22193.95 | 2758.60 |
| 稳态周期 s | .846 | .806 | .775 |
| 真实转移 / s | 2422 | 2540 | 2642 |
| Actor imagination 转移 / s（按 64:1） | 155,000 | 162,568 | 169,110 |
| 峰值 CUDA allocated MiB | 2541 | 2502 | 2502 |
| 有效物理转移 | 100% | 100% | 100% |
| native 数值警告 / 自动 reset | 0/0 | 0/0 | 0/0 |

A 的原奖励在这次恢复后逐渐改善但仍然存在显著腿部姿态偏差。B 在首个评估前已发生价值大幅增长，五分钟时覆盖率 11.5%、一场跌倒及三场抓取等待超时，十分钟时覆盖率 5.5%、四场跌倒，过程奖励持续为负、bootstrap 及 Critic 值大幅越界。按用户要求在 633 次新增更新时保存完整状态和最终评估后安全停止 B（约 10.70 分钟）。无非有限梯度退出。相同初始状态的 C 持续改善到全程完成。B 的价值校准成功并未防止之后 TD 自举的价值漂移，因此价值校准不能单独作为允许长期 Actor bootstrap 的充分依据。

### 6.1 最终真实回报独立验证

使用与价值校准验证相同的四个训练布局重新做确定性完整物理回放，以当前 Actor 产生的实际奖励计算每个连续 task segment 折扣回报，终止或切换时回报归零。每个 checkpoint 使用其自己的奖励合同。全部完整片段，无无效环境，无截尾。三个末端策略行为不同，因此样本数不同。

| 量 | A Final | B Final | C Final |
|---|---:|---:|---:|
| 有效真实回报样本 | 20604 | 801 | 20474 |
| 真实 MC 回报均值 | 414.00 | −603.61 | 705.21 |
| Critic value 均值 | 438.56 | 587.60 | 645.97 |
| Critic−MC 偏差 | +24.56 | +1191.21 | −59.24 |
| Critic RMSE | 63.01 | 1281.16 | 73.28 |
| Critic 超本合同上界比例 | 0% | 45.94% | 0% |

B 的最终价值偏差大且正向越界，C 最终仍存在价值低估。原始数据同时记录 Target Critic 的偏差与范围。

在各自最终 Replay 固定 seed 731 采样 32 个真实起点，H32 可微对照如下。旧奖励 A 的余弦列为腿部梯度，新奖励 B/C 为五个核心姿态跟踪项的组合梯度。

| 量 | A Final | B Final | C Final |
|---|---:|---:|---:|
| Process 梯度 L2 | 424.19 | 1201.22 | 21.89 |
| Bootstrap 梯度 L2 | 798.45 | 35592.34 | 467.71 |
| 假设全量 bootstrap 合成 L2 | 852.08 | 35944.76 | 474.74 |
| Process 与所列核心梯度余弦 | −.296 | +.999 | +.642 |
| 全量 bootstrap 与所列核心梯度余弦 | −.418 | +.312 | +.316 |

C 的实际优化目标只有过程回报。即使 Critic 没有超过理论上界，C 最终样本中的 bootstrap 梯度仍是过程梯度的约 21.4 倍。因此不能仅因 C 已恢复跟踪就把 bootstrap 重新设为 1。安全跌倒惩罚保留。C 最终四场没有提前倒地或冻结逃避跟踪惩罚。这个正面结果不消除严重偏离状态中提前终止可能具有回报优势的理论风险。

[训练汇总 CSV](results/m1_supermimic_tracking_only_reward_experiment/training_100_cycle.csv) · [A 真实价值](results/m1_supermimic_tracking_only_reward_experiment/final_value_A.json) · [B 真实价值](results/m1_supermimic_tracking_only_reward_experiment/final_value_B.json) · [C 真实价值](results/m1_supermimic_tracking_only_reward_experiment/final_value_C.json) · [C 最终梯度](results/m1_supermimic_tracking_only_reward_experiment/final_gradient_C.json)

## 7. 双球实际物理执行视频

![双球场景 588，左参考姿态、右 C 最终真实物理闭环](results/m1_supermimic_tracking_only_reward_experiment/double_ball_18s.png)

场景 588 为固定双球开发布局。采用 C 第 27627 周期最终权重，独立 CPU MuJoCo 完整出生回放，4022 个真实控制步，两球稳定落框，完整任务成功，无跌倒。单环境腿部 RMSE .03086 rad，臂部 .01084 rad，机身高度 .00365m，TCP .01808m。参考机器人使用物理执行时钟对应的 Motion Bank 姿态，左列球体位置取实际场景用于共同的视觉对照。右列为物理闭环状态。两列共用平滑跟踪视角、缩放与相同真实时间，关闭渲染阴影及地面反射以便观察关节。参考侧为运动学姿态，实际侧为 Pure PD + Assisted Grasping + Reference-controlled Gripper。视频为 1600×540、30 FPS、2414 帧、80.467秒、原速。ffprobe 及全视频解码均通过。

本地完整 MP4 位于 `logs/m1_multiball/tracking_only_reward.yhbSXyol/video_C/reference_vs_physical_follow.mp4`。原始回放 0588.npz、场景文件及固定视角版本同目录保留。视频的第 18 秒截图已入库。[视频评估数据](results/m1_supermimic_tracking_only_reward_experiment/video_metrics.json) · [视频属性](results/m1_supermimic_tracking_only_reward_experiment/video_probe.json)

## 8. 下一阶段建议与复现

本轮推荐 C 的 **tracking_only_v1 + actor_bootstrap_weight=0.0**，使用 C 最终完整状态 `logs/m1_multiball/tracking_only_reward.yhbSXyol/C/checkpoints/block_00027627`，其 Best/Final 对应同一 Actor 周期。保留已有 Critic 独立 TD(λ) 学习与诊断，并以覆盖加权质量选择模型。后续价值专项验证应同时考虑真实回报误差和 bootstrap 的动作梯度。本轮开发集四场成功是重要阶段性证据，尚未重新进行 100 场完整保留集测试或长时收敛验证。四场开发布局不足以估计泛化成功率，长程训练需持续监测相同开发集，最终再使用独立保留集。无需重新生成参考、历史 RSI 或更改控制参数。

下列为播放及续训准备命令（续训预算由用户后续指定）。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=logs/m1_multiball
run="$logs/tracking_only_reward.yhbSXyol"

python scripts/m1_supermimic_training.py play \
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
  --clean "$logs/student_bc.VE5O70DU/demos" \
  --checkpoint "$run/C/best" --split validation --episode-id 588 --cpus 0

# Example: set additional_minutes to the desired budget before invoking.
checkpoint="$run/C/final"
additional_minutes=180
total_minutes=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["elapsed_s"]/60+float(sys.argv[2]))' "$checkpoint/clock.json" "$additional_minutes")
python scripts/m1_supermimic_training.py train \
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
  --clean "$logs/student_bc.VE5O70DU/demos" \
  --snapshots "$logs/alternating_formal.xxI3R155/seed" \
  --resume "$checkpoint" --output "$logs/tracking_only_continuation_$(date +%Y%m%d_%H%M%S)" \
  --reward-version tracking_only_v1 --actor-bootstrap-weight 0.0 --selection tracking \
  --envs 2048 --steps-per-env 1 --replay-frames 512 --warmup 300 \
  --wm-batch 2048 --wm-micro 2048 --actor-batch 4096 --actor-micro 1024 \
  --seed 731 --noise-si .045 1.35 .045 0 --noise-correlation .95 \
  --device cuda --compile all --transfer pageable --iterations 80000 \
  --max-minutes "$total_minutes" --eval-every-steps 2000000 \
  --checkpoint-every-minutes 15 --checkpoint-keep 16 --eval-at-end \
  --gradient-diagnostics-every 100
```

三组实验的实际运行命令和后续只读审计命令见运行目录及入库脚本。回归测试 33 项通过，包含新奖励/几何导数、真实与共享函数一致性、bootstrap 零权重梯度等价、覆盖率对提前终止和冻结的处理，以及旧控制/WM/Replay/归一化逻辑。新奖励完整尺寸编译对拍及三个实际短训均通过运行验证。本轮长程正式训练尚未启动。

[训练命令](results/m1_supermimic_tracking_only_reward_experiment/run_group.sh) · [后验审计命令](results/m1_supermimic_tracking_only_reward_experiment/post_training.sh) · [33 项测试结果](results/m1_supermimic_tracking_only_reward_experiment/tests_final.log)

## 9. 新生成场景的独立测试

根据追加要求，在三组训练和模型选择全部完成之后，使用当前 `tools.ball_collection.dynamic_bank` 生成独立的 20 条参考轨迹，单球至四球各 5 条。配置为 `experiments/m1_motion_generation/20261209_dynamic_multiball/randomization.yaml`，配置 SHA256 为 `e7eaee7d90668c2cee8a1009fae79cf6219b59f3d6e38215bcd5dd15cf6110a0`，生成器 SHA256 为 `ff576bae4ca80f0eb5cbb71762f6a97917cb8c080b4034035da602ee507c786b`。每组按 seed 顺序选取前五个几何审核通过的场景。24 次纳入索引评估的生成尝试得到 20 个合格布局，失败原因包括几何碰撞、球体布置间距和轮腿工作区。额外并行在途生成结果留在本地归档。

新布局 seed 与旧数据的 seed 无交集，全部原始 1000 条 scene.json 的几何指纹重新计算后确认零重叠。测试集位于 `logs/m1_multiball/tracking_only_reward.yhbSXyol/novel_bank`，在原训练目录之外建立独立索引。两份冻结 Actor 以相同 CPU MuJoCo、20 环境批次、完整出生和确定性动作测试，辅助抓取及参考夹爪继续启用。

| 完整成功 | 原始 Best 26368 | C Final 27627 |
|---|---:|---:|
| 单球 | 5/5 | 5/5 |
| 双球 | 4/5 | 5/5 |
| 三球 | 2/5 | 5/5 |
| 四球 | 4/5 | 4/5 |
| 总计 | 15/20 | **19/20** |
| 稳定落框 | 36/50 | **47/50** |
| 首球辅助捕获 / 实际抬升 | 18/20 | **20/20** |
| 跌倒 | 1/20 | **0/20** |

| 全身质量 | 原始 Best | C Final |
|---|---:|---:|
| Leg RMSE rad | .5950 | .0325 |
| Arm RMSE rad | .2102 | .0109 |
| Base XY RMSE m | .0630 | .0186 |
| Base height RMSE m | .0560 | .0036 |
| SO(3) RMSE rad | .1522 | .0125 |
| TCP RMSE m | .0323 | .0181 |
| 参考覆盖 | 81.74% | 96.49% |
| 覆盖加权质量 | .5571 | .9585 |
| 轮接触匹配 | 74.83% | 88.60% |
| 动作饱和率 | 16.26% | 0 |
| 平均等待时长 s | .470 | .304 |

C 唯一未完成的是四球场景 1016（seed 2026126101），已稳定放置首球，第二球抓取等待超时，参考推进 30.77%。该次测试支持 C 的全身跟踪能力能从开发场景泛化至相同生成分布的新布局。20 个新场景样本规模有限，原独立 100 场保留测试仍可在后续正式训练结束时使用。全部新场景只用于测试。

[新测试集索引](results/m1_supermimic_tracking_only_reward_experiment/novel_test/episodes.jsonl) · [生成与去重证据](results/m1_supermimic_tracking_only_reward_experiment/novel_test/generation.json) · [逐场配对 CSV](results/m1_supermimic_tracking_only_reward_experiment/novel_test/paired_scenes.csv) · [原始 Best](results/m1_supermimic_tracking_only_reward_experiment/novel_test/initial.json) · [C Final](results/m1_supermimic_tracking_only_reward_experiment/novel_test/C.json)

复用新测试集闭环评估命令如下。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
run=logs/m1_multiball/tracking_only_reward.yhbSXyol
python scripts/m1_supermimic_training.py evaluate \
  --controller logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt \
  --clean "$run/novel_bank" --checkpoint "$run/C/final" \
  --output "$run/novel_recheck_$(date +%s)" --split test --batch 20 --device cpu
```

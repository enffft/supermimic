# M1 SuperMimic 异常腿部姿态、WM 纠正梯度与奖励对照

2026-12-20 · Pure PD · Assisted Grasping · Reference-controlled Gripper

基于 `976eeb9` 和 12 月 20 日 3.5 小时续训的完整 checkpoint，使用真实 MuJoCo 单环境闭环复现、固定动作带的 WM 响应对拍、H32 闭环 BPTT 逐项微分，以及固定训练 Replay 的奖励候选对照。所有模型权重保持原样。

## 1. 结论

- 关节姿态确实严重异常。Actor 主动生成过度屈曲、伸展和外摆的目标，两个关节长期贴近工作空间边界。实际关节、控制链及参考坐标的实测一致性支持学习到的异常姿态这一判断。
- WM 可以预测一阶纠正方向，但短时幅值低估，随时域增长响应方向逐渐不可靠。它接受动力学监督，姿态纠正由 Actor 对想象回报的优化完成。
- 当前腿部奖励对实际角误差仍有明确纠正梯度。梯度穿过 WM、多步 Actor 反馈和其他奖励后会改变方向。三个实际起点的 12 个重点关节中，完整 H32 目标只有 6 个局部纠正方向为正。TCP 精细跟踪、轮速、线速度、滑移和 bootstrap 均出现与纠正方向相反的贡献。
- 即使完整目标支持纠正，tanh 饱和也能将梯度衰减五至七个数量级。FBL_ABAD 与 RBL_KNEE 尤其明显。
- 真实物理中直接给腿部参考目标，前 5 秒腿部 RMSE 从 0.595 降至 0.056 rad，四轮接触恢复且原始总奖励提高。TCP 误差同时扩大，说明已学习的机械臂、机身高度及腿部姿态存在协调耦合。
- 已实测去掉侧滑/TCP 精细项、权重减半、替换为更温和的函数。侧滑 Pseudo-Huber 在 Final 的固定 Replay 上将过程梯度范数从 1244 降至 484，但终端价值梯度仍严重占优。没有发现仅替换某一项就普遍恢复各关节纠正方向的证据。正式奖励暂时保持原配置。

## 2. 实验身份及闭环复现

训练目录 `logs/m1_multiball/supermimic_action_stability_20261220_0800.3ej3t4DI`。Best 完整状态 `train/checkpoints/block_00026368/state.pt`，54,001,664 个真实转移，26,068 次 Actor 更新。Final 完整状态 `train/checkpoints/block_00027489/state.pt`，56,297,472 个真实转移。评估目录 `eval.Z2ptSSs1`（位于同一训练目录）。本次详细诊断目录 `joint_debug.pvUpdbvx`。

控制资产来自 `ppo_b120.QMkruPLP/train/teacher_1300.pt` 的 metadata，纯 PD 路径不读取旧 Controller 策略输出。加载 revision 4 的完整状态，检查当前模型合同及 teacher.pt 中每个 Actor 张量与 state.pt 完全一致。复制真实采集的 10 帧历史、reference frame、gate、上一实际 Motor23 及真实接触。诊断未开启 OU 探索。

| 之前的 100 场完整出生评估 | Best | Final |
|---|---:|---:|
| 完整任务成功 | 62 | 0 |
| 首球辅助捕获 / 实际抬升 | 80 / 80 | 0 / 0 |
| 稳定落框 | 146/250 | 0/250 |
| 跌倒 | 8 | 87 |
| 腿部 RMSE rad | 0.5932 | 0.6395 |
| TCP RMSE m | 0.0341 | 0.5116 |

单环境重复播放实际取得以下结果。319 在此前批量评估成功，但独立单环境因放置等待超时失败。保留两种实测结果，场景 16 作为本次明确成功的诊断对象。

| 权重 / 场景 | 控制步 | 终止 | 腿 RMSE rad | TCP RMSE m |
|---|---:|---|---:|---:|
| Best / 16 | 1529 | 完整成功 | 0.574 | 0.0285 |
| Best / 319 | 1945 | 放置超时 | 0.593 | 0.0261 |
| Final / 319 | 312 | 跌倒 | 0.647 | 0.5344 |

![Best 场景 16 的真实姿态与当前参考帧，1s](results/m1_supermimic_joint_posture_gradient_debug/best_16/pose_00050.png)

真实机器人前腿明显折叠、后腿异常伸展，且部分轮子离地。参考姿态明显不同。场景 16 真实基座高度中位数仅 0.371m，参考为 0.430m。四轮依次接触地面的帧比例为 49.2%、85.7%、94.6%、96.1%，参考接触标记均为 92.8%。真实四轮同时接触仅 539/1529 帧，参考标记四轮同时接触 1309/1529 帧。实际接触与参考接触为不同数据源，数值用于描述支撑分布。

[场景 16 全部关节审计](results/m1_supermimic_joint_posture_gradient_debug/best_16/joint_audit.json) · [场景 319](results/m1_supermimic_joint_posture_gradient_debug/best_319/joint_audit.json) · [Final 场景 319](results/m1_supermimic_joint_posture_gradient_debug/final_319/joint_audit.json)

## 3. 关节顺序、符号及控制目标

在真实回放中从 MuJoCo 编译模型读取具名 joint 的 qpos/dof 地址、axis、range、limited、actuator ctrlrange、forcerange、gain、bias。将参考档案、packed state、具名关节、Actor logits 重建结果及实际 Motor23 逐通道对比。

| 对拍 | 最大绝对差 |
|---|---:|
| MuJoCo 具名非轮关节 qpos 与 packed q | 0 rad |
| 原始参考关节值与回放 reference qpos | 1.20e-7 rad |
| logits 经动作合同重建，与记录的 Motion23（除参考夹爪） | 9.54e-7 SI |
| Motor23 反归一化与 Motion23 | 2.38e-7 SI |
| Motor23 反归一化，与 MuJoCo native ctrl（两指展开为 24 通道） | 1.86e-9 SI |

轮子角位置在 packed state 中故意为零占位，实际轮速仍保留。位置误差只比较非轮关节。执行器 leg gain/bias 对应 250/9，arm 对应 32/1；腿部限力矩 ±180Nm、机械臂 ±100Nm，native actuator 其余具体量值见 JSON。没有修改轴、符号、PD 和真实机械限位。

场景 16 的几个典型关节中位数如下（rad）。target 从直接记录的完整动作获得。

| 关节 | Reference | Actor target | Actual | 实际 RMSE rad | 动作距工作空间边界 ≤1% 的比例 |
|---|---:|---:|---:|---:|---:|
| FAR_ABAD | -0.041 | +0.434 | +0.428 | 0.487 | 0.59% |
| FAR_HIP | +0.982 | +1.639 | +1.619 | 0.633 | 50.29% |
| FAR_KNEE | -1.797 | -2.601 | -2.596 | 0.671 | 0.00% |
| FBL_ABAD | -0.022 | -0.500 | -0.512 | 0.483 | 99.87% |
| FBL_HIP | +1.002 | +1.484 | +1.519 | 0.503 | 0.13% |
| FBL_KNEE | -1.832 | -2.213 | -2.357 | 0.431 | 0.00% |
| RAR_ABAD | +0.006 | +0.091 | +0.045 | 0.308 | 0.00% |
| RAR_HIP | -1.002 | -0.498 | -0.408 | 0.628 | 23.48% |
| RAR_KNEE | +1.832 | +1.594 | +1.686 | 0.360 | 0.00% |
| RBL_ABAD | +0.004 | -0.033 | -0.022 | 0.141 | 0.00% |
| RBL_HIP | -0.991 | -1.215 | -1.375 | 0.376 | 0.00% |
| RBL_KNEE | +1.812 | +0.750 | +0.686 | 1.188 | 99.87% |

膝关节物理方向符号保持前负后正，但正常工作区内依然存在很大的姿态偏差。正负方向正确并不能作为全身运动质量的充分判据。

## 4. 相同出生状态下的真实物理目标替换

三个对照均从场景 16 完整出生运行 250 步（5 秒），保留原模型、控制增益、夹爪协议及 MuJoCo 动力学，使用原奖励真实计算：

- 原 Actor。
- 仅将腿部 SI 目标替换为参考下一帧位置，轮速、机械臂继续由同一个 Actor 闭环计算。
- 腿、轮、臂均执行对应参考位置/轮速，夹爪仍由原协议控制。

这些替换只用于诊断。三个实验都未跌倒。

| 量 | 原 Actor | 参考腿部 | 全参考 PD |
|---|---:|---:|---:|
| 腿 RMSE rad | 0.5947 | 0.0558 | 0.0556 |
| Base XYZ RMSE m | 0.0645 | 0.0364 | 0.0551 |
| TCP RMSE m | 0.0345 | 0.1298 | 0.1669 |
| 四轮各自接触率 % | 97.6/14.0/96.4/96.4 | 100/100/100/100 | 100/100/100/100 |
| 单步腿部奖励 | −0.0493 | +0.3798 | +0.3800 |
| 单步 TCP coarse+fine | +1.1139 | +0.6890 | +0.4900 |
| 单步滑移奖励 | −0.2121 | −0.00053 | −0.00031 |
| 单步总奖励 | 4.0937 | 4.3057 | 4.2256 |

![同一出生场景的物理对照截图，各列使用相同相机](results/m1_supermimic_joint_posture_gradient_debug/physical_counterfactual.jpg)

直接参考可以恢复正常腿形，纯 PD 实际根高度及机械臂位置仍受负载和跟踪误差影响。例如全参考 PD 在 1 秒时根 Z 比参考低 22mm，J3 实际比参考偏 +0.200rad。只恢复腿部时，第 249 步机械臂 J2/J3 相对参考偏 −1.04/+1.09rad。已经适配旧姿态的闭环臂控制不能立即适配改变后的支撑几何。原始奖励在这个短时物理段实际上偏好正常腿部对照；这为进一步改进策略提供了可测量的目标，尚未证明直接参考控制可以完成整个任务。

[逐项真实奖励和截图 qpos](results/m1_supermimic_joint_posture_gradient_debug/physical_counterfactual.json)

## 5. WM 能否提供正确的纠正方向

两类测试采用不同的后续动作定义。

1. 固定动作带。在真实闭环的第 50、250、354 步分别保存物理快照及完整当前观测，选 FAR_HIP、FBL_ABAD、RAR_HIP、RBL_KNEE。第一次动作向当前参考方向改变 0.15rad，剩余 31 个 Motor23 使用原真实带，保持任务及对象身份。相同 snapshot 恢复后测量原动作带与扰动带的差值，并与 WM 对拍。所有 12 条在 H32 内有效，没有跨越回合或换球边界。
2. 完整闭环 BPTT（下一节）。每步重新计算 Actor，后续动作仍带梯度；测量真实训练目标的第一动作局部方向导数。

固定带结果。响应方向比对的是被扰动关节的实际位置变化符号；幅值比仅为局部扰动的比值，长时域响应趋近零时应结合原始数值理解。余弦为全 12 腿关节响应向量。

| Horizon | 同向数 / 12 | WM/真实幅值比中位数 | 腿部响应余弦中位数 |
|---|---:|---:|---:|
| H1 | 12 | 0.477 | 0.982 |
| H4 | 12 | 1.103 | 0.983 |
| H8 | 10 | 1.249 | 0.861 |
| H16 | 6 | 1.555 | 0.696 |
| H32 | 9 | 0.680 | 0.684 |

第 50 步 FBL_ABAD 目标 +0.15rad 修正的实际 H1 位置响应 +0.04853rad，WM +0.01814rad。RBL_KNEE +0.15rad 的实际 H1 响应 +0.04934rad，WM +0.02000rad。第 354 步 FBL_ABAD H8 实际 −0.00068rad，WM +0.00266rad。长期微小响应的符号变化需要结合接触、其他关节及实际幅值。结果支持短期动作方向合同正确，同时 WM 的幅值和较长时间递归响应仍存在误差。此前训练 Replay/RSI 全动作扰动审计也记录 Best 轮组 H8 方向余弦 −0.106、H32 幅值比 16.164，轮速相关长程梯度尤其需要审计。

采用现有物理 snapshot 恢复函数（qpos、qvel、参考时钟、gate、CONNECT 锚点等），两条带使用同样的恢复方式；微小长时差值会受 native 求解器内部历史影响。两次完整运行的原始三起点梯度与响应结果一致。该测试覆盖 3 个状态的 4 个重点关节，结论适用于这些起点及既有动作响应对照，不能外推为全状态空间的精确 WM。

[H1/H4/H8/H16/H32 实际与预测逐关节变化](results/m1_supermimic_joint_posture_gradient_debug/posture_gradients.json)

## 6. 为什么 H32 仍然没有纠正姿态

### 6.1 梯度真正走过的路径

`TrackingWorldModel` 监督损失拟合真实下一个状态和接触事件。Actor 更新时 WM 参数冻结，保留对输入动作及递归状态的梯度。令 $m_t$ 为实际 Motor23，$s_{t+1}=f_\omega(s_t,m_t,m_{t-1},c_t)$，Actor 最大化

$$
J=\sum_{t=0}^{31}\gamma^t a_t r(s_{t+1},m_t,ref_t)+\gamma^{32}a_{32}V_{\rm target}(s_{32})
$$

其中 $a_t$ 为生存权重。腿部奖励 `joint_tracking` 在整个误差范围启用，直接对带限关节计算 SI 误差而无角度环绕，其公式为

$$
r_l=\frac1{12}\sum_j\left[0.4\exp(-e_j^2/0.25^2)-0.2(\sqrt{1+(e_j/0.5)^2}-1)\right].
$$

当误差非零时，直接状态偏导指向纠正。第 50 步 FBL_ABAD 实际误差 −0.504rad，直接状态偏导 +0.0329 reward/rad；RBL_KNEE 误差 −1.239rad，偏导 +0.0309。第 354 步 FBL_ABAD 的偏导 +0.0481。没有因任务阶段关闭本项。硬 termination 和 switch 后续掩码只在任务边界生效，三个 H32 样本的最后一步软生存权重仍为 0.9997、0.9982、0.9963。

控制动作的梯度是状态奖励、WM 的物理 Jacobian、多步反馈及终端价值共同作用的结果。下表使用实际执行目标 SI 作为第一步独立可微扰动，后续 Actor 与 WM 正常计算，未修改网络权重。每项梯度包括相应折扣及生存权重。方向定义为从当前目标朝参考关节移动。因此正数鼓励纠正，负数反对纠正。H1/H8 列在原始 JSON 中为对应过程前缀，H32 完整目标额外包含真实训练所用的 bootstrap。事件判据的离散分支保持现有训练定义。

![H32 方向梯度](results/m1_supermimic_joint_posture_gradient_debug/correction_gradients.png)

| 时间 / 关节 | 腿位置 | TCP fine | 轮速 | 侧滑 | 全过程 | Bootstrap | 完整目标 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.00s FAR_HIP | +0.039 | +0.547 | +0.015 | −0.052 | +0.358 | −0.141 | +0.218 |
| 1.00s FBL_ABAD | +0.009 | +0.112 | +0.014 | −0.039 | +0.004 | +0.112 | +0.115 |
| 1.00s RAR_HIP | +0.002 | −0.164 | +0.080 | +0.029 | −0.006 | +0.179 | +0.173 |
| 1.00s RBL_KNEE | +0.053 | −0.254 | +0.084 | +0.044 | +0.144 | +0.346 | +0.490 |
| 5.00s FAR_HIP | −0.040 | +0.440 | +0.065 | +0.001 | +0.702 | −0.219 | +0.483 |
| 5.00s FBL_ABAD | +0.082 | −0.251 | −0.067 | +0.036 | −0.089 | −0.095 | −0.184 |
| 5.00s RAR_HIP | +0.063 | −0.114 | −0.029 | +0.024 | −0.152 | +0.470 | +0.317 |
| 5.00s RBL_KNEE | +0.031 | +0.278 | −0.088 | −0.007 | −0.105 | +0.032 | −0.074 |
| 7.08s FAR_HIP | +0.034 | −0.061 | +0.146 | +0.064 | −0.124 | +0.071 | −0.053 |
| 7.08s FBL_ABAD | +0.074 | +0.056 | −0.096 | −0.377 | −0.120 | −0.149 | −0.269 |
| 7.08s RAR_HIP | +0.081 | +0.150 | −0.344 | −0.017 | −0.162 | −0.080 | −0.242 |
| 7.08s RBL_KNEE | +0.014 | −0.184 | −0.054 | −0.052 | −0.272 | +0.001 | −0.271 |

例如 7.08s 的 FBL_ABAD 侧滑局部梯度为 −0.377，超过腿部 +0.074 五倍；5.00s 同一关节 TCP fine 梯度 −0.251，腿部 +0.082。7.08s 的 RAR_HIP 轮速项 −0.344，也抵消腿部 +0.081。1.00s RBL_KNEE 即使完整目标鼓励纠正，单独 TCP fine 梯度仍反方向。这验证了真实存在奖励竞争，而非仅从奖励权重推测。并非所有样本都由同一奖励主导，部分时刻 TCP 或 bootstrap 也支持纠正。

### 6.2 动作参数化饱和

Actor 运动映射为默认站姿加分方向幅度乘 tanh。在未额外裁剪时局部导数为 $s_{\pm}(1-\tanh^2(z))$。当 z 的绝对值过大，动作仍然处于正确工作区，但反向传播到 raw logits 的梯度非常小。

| 时间 / 关节 | Actor raw | 当前目标 rad | 参考 rad | 完整目标对 SI 的方向导数 | 完整目标对 raw 的方向导数 |
|---|---:|---:|---:|---:|---:|
| 1.00s FBL_ABAD | −5.794 | −0.500 | −0.009 | +0.1152 | +2.14e-6 |
| 1.00s RBL_KNEE | −7.621 | +0.750 | +1.816 | +0.4903 | +4.98e-7 |
| 5.00s FBL_ABAD | −5.054 | −0.500 | −0.036 | −0.1845 | −1.51e-5 |
| 7.08s RBL_KNEE | −8.627 | +0.750 | +2.221 | −0.2707 | −3.44e-8 |

1s 的 RBL_KNEE 本体误差 −1.239rad，tanh 理论导数 9.61e-7。正确方向的过程及 bootstrap 信号几乎无法改变当前饱和输出。网络共享参数仍可能改变其他输出或后续状态，因此 raw 局部导数不能直接当成整个网络的梯度范数。

### 6.3 训练 Replay 中的梯度尺度及 Critic

沿用训练档案中相同的 32 个有效历史起点、H32 和固定 target 权重，用 checkpoint 中真实训练 reference catalog 顺序恢复条件。之前的全网络梯度测量得到如下结果，使用本次独立子集 reference 加载的诊断可复现到约 1e-5 相对误差。

| 信号范数 / 回报 | Best | Final |
|---|---:|---:|
| 腿位置单独参数梯度 L2 | 81.43 | 61.55 |
| TCP fine 单独参数梯度 L2 | 592.69 | 46.55 |
| 轮速单独参数梯度 L2 | 193.30 | 48.93 |
| 侧滑单独参数梯度 L2 | 232.10 | 1033.10 |
| 过程参数梯度 L2 | 696.50 | 1244.22 |
| Bootstrap 参数梯度 L2 | 341.70 | 8639.23 |
| 过程回报 | 111.30 | 21.95 |
| Bootstrap 回报 | 301.77 | 541.64 |

范数不能直接相加成百分比。Best 上完整目标参数梯度与腿部过程梯度余弦 +0.398，Final 上变为 −0.535。Final Critic 抽样值 44.14% 超过包含全部正事件的保守全局上界 646，Best 为 0%。已终止有限真实 Replay 段的价值平均误差为 Best +155.70、Final +538.62。行为数据含探索及不同版本策略，这个误差为行为回报诊断。上界超出提供独立的价值发散证据。Final 过程梯度仍偏向腿部目标，但终端梯度足以反转总参数方向。后期失效不仅仅是滑移或跟踪奖励竞争。

[原始训练 Replay 梯度与 Critic 数据](results/m1_supermimic_joint_posture_gradient_debug/prior_replay_gradient_and_critic.json)

## 7. 去掉、减半、替换奖励的针对性对照

根据本轮追加要求，对侧滑和 TCP fine 分别测试以下三个办法，另外测试同时减半和同时替换函数。所有对照复用完全相同 H32 可微状态轨迹、WM、Actor 和 target Critic，重新计算过程项并对完整目标反向微分，不改变任何训练 checkpoint。

原侧滑 $r=-0.5\operatorname{mean}(c x^2)$，$x=v_{lat}/0.15$。候选 Pseudo-Huber 为
$$
 r=-0.5\operatorname{mean}[2c(\sqrt{1+x^2}-1)] .
$$
它与原式在零误差附近二阶曲率一致，较大误差改为线性增长，保持接触概率 $c$ 及 0.15m/s 尺度。原 TCP fine 为 $0.6\exp(-\|e\|^2/0.09^2)$，候选有理式为 $0.6/(1+\|e\|^2/0.09^2)$，峰值与近零曲率一致，远端信号更宽。半权重分别为 0.25 和 0.30。

### 7.1 真实状态起点 H32 纠正方向

12 个局部方向，统计完整目标中正方向的个数以及平均方向梯度（单位回报/rad）。

| 候选 | 正方向 / 12 | 平均方向导数 | 7.08s FBL_ABAD |
|---|---:|---:|---:|
| 当前 | 6 | +0.0586 | −0.269 |
| 侧滑移除 | 7 | +0.0876 | +0.108 |
| 侧滑减半 | 6 | +0.0731 | −0.080 |
| 侧滑 Pseudo-Huber | 6 | +0.0598 | −0.258 |
| TCP fine 移除 | 7 | +0.0122 | −0.325 |
| TCP fine 减半 | 5 | +0.0354 | −0.297 |
| TCP fine 有理式 | 6 | +0.0538 | −0.266 |
| 两项减半 | 5 | +0.0499 | −0.108 |
| 两项替换函数 | 6 | +0.0549 | −0.255 |

5s FBL_ABAD 删除 TCP fine 后的方向从 −0.184 变为 +0.066；同时 1s FAR_HIP 从 +0.218 变为 −0.329。删除侧滑能够改善 7.08s FBL_ABAD，但该时刻其他三个关节仍为负。当前样本的滑移量接近正常范围，Pseudo-Huber 在小误差下保留原滑移梯度，所以变化较小。移除某个项会同时移除该项在另一些状态促进姿态恢复的梯度。

### 7.2 同一训练 Replay 中的完整参数梯度

Best/Final 分别从自己的 Replay 取与上一节一致的固定 32 个起点。余弦比较各候选完整目标参数梯度与当前腿部过程梯度，刻画一次局部优化方向的相容性。原 target Critic 的参数、bootstrap 梯度、参考及 survival 全部保留，故属于固定旧价值下的局部诊断，长期训练和重新拟合价值后的结果需要实际学习验证。

| 候选 | Best 过程 L2 | Best 完整 L2 | Best 腿梯度余弦 | Final 过程 L2 | Final 完整 L2 | Final 腿梯度余弦 |
|---|---:|---:|---:|---:|---:|---:|
| 当前 | 697 | 656 | +0.398 | 1244 | 8087 | −0.535 |
| 侧滑移除 | 636 | 670 | +0.566 | 295 | 8492 | −0.587 |
| 侧滑减半 | 657 | 653 | +0.490 | 742 | 8276 | −0.563 |
| 侧滑 Pseudo-Huber | 654 | 637 | +0.454 | 484 | 8392 | −0.576 |
| TCP fine 移除 | 406 | 433 | +0.401 | 1247 | 8089 | −0.535 |
| TCP fine 减半 | 487 | 470 | +0.462 | 1246 | 8088 | −0.535 |
| TCP fine 有理式 | 656 | 617 | +0.406 | 1245 | 8095 | −0.535 |
| 两项减半 | 420 | 458 | +0.604 | 743 | 8277 | −0.563 |
| 两项替换函数 | 612 | 597 | +0.468 | 485 | 8400 | −0.576 |

Best 完整梯度与腿部奖励相容性在两项减半时最高，但这 3 个真实起点的正方向数反而下降。侧滑移除令 Final 的过程梯度缩小 76%，Pseudo-Huber 缩小 61%，而 bootstrap 仍为 8639，合成梯度与腿部梯度的余弦更加负。这是价值发散仍然必须单独处理的直接证据。减少过程梯度的绝对大小并不保证整体学习方向改善。TCP fine 是 Best 的重要任务信号，现有证据支持审计减半与替代函数，不支持直接全面删除。

[Best 固定 Replay 候选结果](results/m1_supermimic_joint_posture_gradient_debug/reward_variants_best.json) · [Final 固定 Replay 候选结果](results/m1_supermimic_joint_posture_gradient_debug/reward_variants_final.json)

## 8. 已发现并修正的诊断代码问题

`command_latent.normalize_inputs` 中 Actor 实际截断阈值为 ±15，历史 `PhysicalTracking.collect` 却记录归一化绝对值超过 10 的比例为 observation_clip_fraction。之前报告用该旧字段解释实际截断，口径偏差。WM 的在线归一化独立使用 ±10 并保持原样。

场景 16 直接读取真实物理观测和 checkpoint 的固定 Actor mean/scale，重新统计两个阈值。

| 观测 | 超过 ±10 | 超过实际 ±15 | 最大归一化绝对值 |
|---|---:|---:|---:|
| J5 位置 | 99.74% | 90.19% | 32.04 |
| J6 速度 | 6.34% | 4.91% | 138.98 |
| J5 速度 | 6.21% | 4.12% | 63.98 |
| RAR_KNEE 速度 | 2.81% | 1.90% | 25.43 |

J5 在实际阈值下依然严重饱和。这也是一个明确的输入信息丢失问题，但无法仅据此证明腿部异常由该通道单独引起。

修复 `tracking_model_train.py` 记录实际 `INPUT_CLIP` 并增加 `observation_clip_threshold`；更新两个离线审计入口。历史 batch 日志缺少阈值字段按 10 解释，离线聚合按阈值分别输出。旧实验数据及报告保留原值，历史所谓截断率需按超过 ±10 的比例解释。测试注入归一化值 12 和 16，确认新日志对应比例为 0 和 1。Actor 归一化、网络前向、奖励、PD、辅助协议及训练合同本身没有变化。

[真实逐通道双阈值统计](results/m1_supermimic_joint_posture_gradient_debug/best_16/observation_clipping.json)

## 9. 后续修复优先级

本次局部证据支持先使用同一完整 checkpoint/固定训练 Replay 做独立对照，关注以下三个因素：

1. 保留站姿增量和现有物理限位，研究如何在不破坏动作工作区和原有策略语义的情况下恢复饱和关节的可优化性。先用目标距边界比例、raw 分布、SI/raw 纠正梯度衡量。
2. 侧滑项优先候选为保持小误差曲率的 Pseudo-Huber，另设半权重对照；TCP fine 优先候选为 0.30 权重，不直接取消粗细 TCP 整体跟踪。以全身参考误差、轮接触、底盘和 TCP、真实辅助抬升放置共同评价。对固定旧 Critic 的奖励改写会改变 value 语义，后续训练需重新校准相应价值。
3. Critic 的后期过估计及 bootstrap 梯度反向需要专项修复；同步审计 WM 的长程轮速/接触响应与旧 Actor 固定观测标定。没有证据表明进一步单独放大腿部奖励能够解决以上所有问题。

本次候选属于冻结 checkpoint 的局部实验，尚无候选重新训练后的任务成功率。没有用保留场景选择正式训练参数。

## 10. 复现命令与回归

在工作目录下：

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=logs/m1_multiball
run="$logs/supermimic_action_stability_20261220_0800.3ej3t4DI"

python scripts/m1_supermimic_training.py play \
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
  --clean "$logs/student_bc.VE5O70DU/demos" \
  --checkpoint "$run/train/best" --episode-id 16 --cpus 0

python scripts/audit_m1_posture_gradients.py \
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
  --clean "$logs/student_bc.VE5O70DU/demos" \
  --checkpoint "$run/train/checkpoints/block_00026368" \
  --output "$run/posture_probe_$(date +%s)" --cpus 0 2

python scripts/audit_m1_posture_gradients.py \
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
  --clean "$logs/student_bc.VE5O70DU/demos" \
  --checkpoint "$run/train/checkpoints/block_00027489" \
  --output "$run/final_reward_probe_$(date +%s)" --cpus 0 2 --replay-only

python -m pytest -q tests/test_m1_tracking_validity.py \
  tests/test_m1_supermimic_tracking.py tests/test_m1_command_latent.py
```

定向及历史相关回归测试 30 项通过。仅提交诊断脚本、统计口径修复、报告和轻量数据，保留所有训练目录及模型。

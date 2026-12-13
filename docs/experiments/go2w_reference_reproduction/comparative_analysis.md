# V7 与 UniSuperMimic TGI 的对比

参考 V7 使用 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`，本项目使用 `ceb5be47acca429d3d62060234fe0a6dd06d5f7b`。当前 V2 取 90 分钟完整 checkpoint，另保留 60 分钟 V2 和修正执行器后的四小时 V1。结构、可部署观测和控制各用本来的协议。 [源码和 checkpoint 审计](data/contracts.json)

## 相同条件下的行为

相同 81 个平地命令和种子、10 秒窗、起步时本机名义关节位置、零速度和同一偏航扰动，两个模型各由自己的原生 MuJoCo 控制器执行。

| 平地 | V7 40,000 | TGI V1 4h | TGI V2 90m |
| --- | ---: | ---: | ---: |
| 停止 | 3/3 | 0/3 | 3/3 |
| 前进 | 9/9 | 9/9 | 9/9 |
| 后退 | 9/9 | 6/9 | 0/9 |
| 侧移 | 1/24 | 0/24 | 0/24 |
| 转向 | 17/18 | 0/18 | 0/18 |
| 耦合 | 5/9 | 0/9 | 0/9 |
| 切换 | 6/9 | 3/9 | 0/9 |
| 总计 | 50/81 | 18/81 | 12/81 |

V7 在 ±0.20 m/s 侧移的原生 MuJoCo 稳态有向均值约 +0.180 和 −0.189 m/s，全程横向 RMSE 约 0.082 和 0.074 m/s，仍超严格容差。作者 MJLab/Warp CPU 的这两个指令各为 3/3。当前 TGI 的原生路径几乎没有相同的侧向响应。 [V7](data/v7_common_flat.json) · [TGI V1](data/tgi_v1_common_flat.json) · [TGI V2](data/tgi_v2_common_flat.json) · [速度对照图](figures/common_flat_tracking.png)

共同台阶采用 TGI 的外轮廓，距起点 0.80 m 首个立面，连续楼梯四级，踏面 0.30 m。命令为 +0.50 m/s，采用共同着地和机身姿态判据。保留各自机器人、执行器、接触参数和碰撞阈值。

| 台阶和连续楼梯 | V7 | TGI V2 | TGI V2 三种初始朝向均通过的最高档 |
| --- | ---: | ---: | ---: |
| 单级上台阶 | 18/18 | 6/18 | 4 cm |
| 单级下台阶 | 18/18 | 18/18 | 20 cm |
| 连续上楼 | 18/18 | 6/18 | 4 cm |
| 连续下楼 | 18/18 | 12/18 | 12 cm |

[参考共同阶梯逐例](data/v7_common_steps.json) · [TGI 共同阶梯逐例](data/tgi_v2_common_steps.json)

## 训练与控制的实际差异

| 参数 | 参考 V7 | TGI V2 |
| --- | --- | --- |
| Actor 输入 | 5×49，含每帧命令、上一动作，无轮速，RunningNorm + ELU | 5×50 加当前 3D 命令，含轮速，固定尺度 + SiLU |
| WM | 机身系 38D，加当前和上一动作、7D 动力学上下文、273D 地形，残差预测状态和 3D 局部位姿 | H8 结构化积分、当前动作、281D 地形，无独立上一动作输入，无参考式随机化上下文 |
| 真实步长 / 控制周期 | 5 / 20 ms | 5 / 20 ms |
| Actor batch × H | 8,192 × 32 | 256 × 8 |
| WM 批量 / 每轮次数 / 窗长 | 2,048 / 4 / 8 | 512 / 6 / 8 |
| 预热 | 300 轮 | 64 个真实收集步与 40 轮 WM-only |
| Critic | 5×4，Target Critic 软更新 0.02，输入归一化缓存直接同步 | 2×4，在线 Critic，为 TD(λ) 目标维护回报均值/方差 |
| 腿 Kp / Kd | [20,20,40] / [1,1,2] | [40,40,40] / [1,1,1] |
| 腿动作 | [0.25,0.60,0.80] rad，相对作者站姿 | 同幅值，相对不同站姿，裁剪到配置关节限位 |
| 轮速度限幅 / 速度增益 / 力矩限幅 | ±35 rad/s / 2 / ±45 N·m | ±15 rad/s / 0.5 / ±15 N·m |
| 编译模型的质量 / 主体主惯量 | 19.126408 kg / [0.107027,0.0980771,0.0244531] kg·m² | 同值 |
| 轮地接触 | 半径 0.086 m，半宽 0.026 m，condim 3，摩擦 [0.8,0.02,0.001]，impratio 10 | 轮碰撞体近似尺寸相同，condim 6，摩擦 [0.8,0.02,0.01]，impratio 100 |

V7 Critic 使用真实状态的机身速度、命令、摩擦/质心、上一动作和地形。V7 的 Actor 对冻结 Target Critic 的输入求导，TD(λ) 用同一 Target 网络生成。TGI 的 Actor 同样能对 Critic 输入求导，Actor bootstrap 和 TD(λ) 均读取在线 Critic。两者都用 Adam 和总梯度范数 1.0 的裁剪，参考 Actor 额外做元素级 0.1 裁剪。V7 公开训练的基础 LR 为 0.0002、Actor 倍率 0.3，TGI V2 基础 0.0004。V7 的 WM 对真实窗预测机身系残差和位姿增量，正常连续前缀做真实状态、接触和轮力回归，首个碰撞终止样本只进入碰撞 BCE。TGI 在结构化积分后做动力学与接触辅助监督，严重事件另采样，Actor 生存权重停止梯度。V7 的碰撞概率和倾角生存代理可通过 Actor 目标反传。 [参考学习器](https://github.com/uwvwko-zzz/go2w-supermimic/blob/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2/go2w_supermimic/core/train.py) · [原始想象目标](https://github.com/uwvwko-zzz/go2w-supermimic/blob/9d15569a8e7d688eda27b3ed2ae14315ea90bbd2/go2w_supermimic/core/imagine.py) · [TGI 学习器](../../../src/unisupermimic/rl/algos/supermimic/learner.py)

V7 的体速度跟踪率项为 `2 exp(-||e_xy||²/0.25)` 和 `2 exp(-e_wz²/0.5)`，每步再乘 0.02 s。两边 Rolling Gate 都按 `exp(-(vy/0.25)²-wz²)` 放松转向和侧移的腿部惩罚，且在约 2–6 cm 地形起伏间逐步关闭。V7 的腿速惩罚额外随机身倾斜减至原来的 20%，髋外展偏差在障碍上仍受较强约束。TGI 的重力法向、局部 relief、脚轮轮廓与附加速度误差、碰撞和越障项使用自己的实现。同样的 Gate 数值不代表同样的梯度。V7 探索使用归一化 0.15 的 OU，轮目标标准差量级约 5.25 rad/s，TGI V2 轮约 2.25 rad/s，动作饱和、关节裁剪和 reset 另有影响。实际加权 Reward 有限差分保留原始 RewardManager 输出。 [原版奖励有限差分](data/v7_exact_reward_fd.json)

公开 V7 的 40,000 轮保存了 163,840,000 条真实转移、39,700 次 Actor 更新，配置对应约 104.07 亿想象转移和约 520.36 亿 Critic 累计训练样本。TGI V2 90 分钟为 17,948,672 条真实转移、20,880 次 WM 更新、3,440 次 Actor 更新、27,520 次 Critic minibatch 更新，对应约 704.5 万想象转移、1,409 万 Critic 样本。V7 每条真实转移对应约 63.5 条想象转移，TGI V2 约 0.393。单次 128 倍的配置差异与实际物理训练时长、目标覆盖都有关，无法由两次非等预算运行分离。V7 公开 PT 不含 Replay，无法复原逐技能历史起点比例。TGI V2 最末 524,288 个真实步中，平地纯侧移有 14,891 个，但 `|vy|≤0.05` 的纯侧移样本为零。实际 Actor 纯侧移起点为 46,924 / 880,640，约 5.33%。这排除了“完全没采到侧移”，也显露了低速起步覆盖的缺口。 [计数与分布](data/contracts.json)

## 对拍和排序

在同一完整积分快照上，做 ±0.01/0.03/0.05 的腿或轮扰动。每套环境都使用自己的控制协议，报告 H1/H8/H16/H32。V7 包含单步和连续八步、固定动作带和闭环、两次平地运动锚点及 2/4/8 cm 上楼接触锚点。TGI 保留既有单步固定和闭环探针。下面仅取侧移与旋转的闭环单步，共同比较终点 `vx,vy,wz` 响应余弦。 [V7 原始配对](data/v7_paired.csv) · [TGI V1](data/tgi_v1_paired.csv) · [TGI V2 60m](data/tgi_v2_60_paired.csv) · [TGI V2 90m](data/tgi_v2_paired.csv)

| 指标 | H1 | H8 | H16 | H32 |
| --- | ---: | ---: | ---: | ---: |
| V7 响应余弦中位数 | 0.976 | −0.342 | 0.060 | 0.220 |
| TGI V1 响应余弦中位数 | 0.883 | 0.669 | 0.023 | 0.046 |
| TGI V2 90m 响应余弦中位数 | 0.973 | 0.483 | 0.441 | 0.754 |
| TGI V2 90m bootstrap/过程奖励梯度绝对值中位比 | 10.65 | 0.96 | 1.82 | 0.49 |

V7 与 TGI 的快照取样数量和接触状态不同。H8 处两者的动作响应都有问题，V7 在这组探针上甚至更差。V7 的真实 RewardManager 独立对拍中，单步扰动 H8 的真实与 WM 奖励有限差分符号相同 4/5，H16 为 3/5。TGI V2 90m 在相应侧移与转向 H8 子集中 10/11 同号，H16 和 H32 各 6/11。梯度大或同号只说明该局部探针，无法代替整策略评测。 [梯度分解数据](data/paired_summary.json) · [对比图](figures/paired_diagnostics.png)

碰撞独立自然留出 H1 有 17,623 个负例、0 个正例，阈值下无误报，无从估计自然分布的召回。事件补充留出 14/64 为正例，H1/H8/H32 召回为 6/14、4/14、3/14，H8 PR-AUC 1.0，仍有阈值漏检。本组证据没有显示碰撞概率普遍高估导致保守。 [独立留出](data/tgi_v2_collision_holdout.json)

| 优先级 | 证据级别 | 问题、实测证据和处理 |
| --- | --- | --- |
| 1 | 历史确定性错误，当前控制差异有直接物理证据 | 早期 TGI V1 左右执行器接错，原 Replay 重放和只改接线反事实已证实，当前 named-actuator V1/V2 已修正。当前 TGI V2 轮速增益、范围和力矩都更小。固定动作带只把轮增益 0.5 改为 2.0，H8 同向轮脉冲的前后速度导数绝对值中位数由 0.233 变为 0.645，说明当前执行器增益确实改变了动作响应。使用真实动作和定向脉冲验证控制后再选择遗留实现的物理改动。 |
| 2 | 直接实验支持局部机制 | 旧 TGI 的侧移和偏航在同条件下基本失效。轨迹误差小不能保证动作梯度正确，H8 响应和长时域真实奖励符号可分离。继续用多个接触状态的成对探针核验过程奖励与终值，再使用成功基线的平地固定评测筛选修改。 |
| 3 | 定量差异明确，因果待验证 | 实际想象、WM 和 Critic 预算与采样覆盖差异很大，同时改变过动作协议、奖励和课程。缺少 Target Critic、WM 未显式使用上一动作都只是候选因素。下一轮每次只对齐一项预算或改一项价值机制，保持物理、初始权重和评测相同。 |

[错接复现](../go2w_tgi_blind_v1_failure_investigation.md) · [单变量轮增益脉冲](data/tgi_v2_wheel_gain_probe.json)

复现入口位于 `tools/go2w_reference/`。参考动力学探针用独立环境运行 `diagnose.py --reference <clone> --checkpoint <V7 PT> --output <新目录>`，原版真实 RewardManager 交叉验证用相同参数运行 `verify_rewards.py`。旧 TGI 可以在项目环境运行 `python -m tools.diagnose_go2w_tgi_action_response --checkpoint <完整 last.pt> --output <新目录> --reward-gradients`，碰撞留出运行 `python -m tools.validate_go2w_tgi_collision --checkpoint <完整 last.pt> --output <新目录> --episodes 64 --steps 300`。

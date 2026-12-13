# M1 CoMotive 动力学前馈与 PPO Teacher 开发报告

实现提交 `8f573757d664737ab5bf990a55e9eee92b2d76dd`。对照起点为 `0b6bfca639de9ea97134b7d8489f3edac50fecfd`。本轮只做代码开发、确定性物理回放和有界的 PPO 功能验证。新的 PPO 采样、动态库熟练度验收和 A/B 回放统一使用**抓取后持球辅助与物理释放投放**。训练和评测使用现有 MuJoCo CONNECT 协议。接合前仍须满足真实双指资格和实测抬升门槛。合法开爪后，球体靠真实物理落入篮框。报告中所谓落框均依赖实际框底接触与稳定判定。

## 1. 历史 Teacher 与 C1 复现

核查了 `fb7e1f1` 的训练归档、`43a4c8f` 和 `4e58936` 的 Teacher 与 UniLab 代码、`ea2657d` 的残差复盘和 `520dcd3` 的 A 表接口。历史 PPO 使用 72D 篮框相对物理状态、23D 上步动作和六帧 252D 参考。编码器为 `252→192→128→64`，残差网络为 `256→192→128→23`，Critic 为 `347→256→128→1`。下一帧参考电机锚点包含近似支撑与重力前馈、参考速度补偿和夹爪预压。锚点在标准化坐标裁到 ±0.97，再执行 `tanh(atanh(anchor)+residual+noise)`。历史 RSI 从独立单球参考的抓取前帧采样。#295→#1049 的归档续训使用真实 rollout PPO 和带辅助搬运，从已经具备抓取能力的权重起步。[历史训练报告](M1_UNILAB_TRAINING_REPORT.md) · [残差复盘](M1_TEACHER_RESIDUAL_RETROSPECTIVE.md)

| 历史检查点 | 本轮有辅助协议 | 实测抬升 | 越沿 | 最终落框 | 严格稳定放置 |
|---|---|---:|---:|---:|---:|
| #295 | 原始八段及旧 TCP | 8/8 | 8/8 | 1/8 | 0/8 |
| #1049 | 同一八段及同一场景 | 8/8 | 8/8 | 8/8 | 3/8 |
| #2000 Tracker | 原 validation + test，原跟随辅助，pickup 协议 | 25/30 | — | — | — |

#295 与 #1049 的复现使用原始 checkpoint、`dataset_index.jsonl` 及归档场景。八段的顺序、标定动作中心和尺度均通过断言。#2000 的 25 次抬升均持球满 2 秒，跟随辅助与本轮 PPO 的 CONNECT 是两个协议。旧 Teacher 的辅助释放、最终落框、碰框及严格放置采用各自原口径。与最新随机 1–4 球 C1 的结果分别解读。[历史权重和场景摘要、逐场事件](results/m1_dynamics_prior_ppo/assisted_history.json)

当前 C1 复现使用固定 20 场与随机 40 场，50 Hz，完整出生，确定性零残差。A 表沿用 `qfrc_bias − JᵀF + Kd·qd_ref`、近似竖直支撑分配和既有缓存。C1 继续使用下一帧标定动作、前向增益 3、偏航与侧向差速增益 1.5、0.0975 m 轮半径与 ±3 rad/s 几何反馈限制。J1 逐步接入方位反馈，限幅 ±0.35 rad。单指预压最大 5 mm，抓取使用标定夹持中心。闭爪等待、35 mm 实测抬升门槛、safe-lift 推迟最多 12 帧、篮框偏航门控与换球时钟沿用已验证实现。A 表有辅助固定集首球抬升 16/20、落框 2 球，随机集抬升 31/40、落框 4 球。[逐场与缓存签名](results/m1_dynamics_prior_ppo/assisted_ab_replay.json) · [C1 执行](../src/supermimic/sugarv2/dynamic_execution.py)

## 2. B 表动力学与物理结果

在编译后的场景上，取自由基 6 自由度和按实际执行器顺序排列的 24 个机器人关节自由度。使用 `mj_fwdPosition`、`mj_fwdVelocity`、`mj_fullM` 和 `mj_jac`，逐帧计算

[
b = M(q^{ref})\ddot q^{ref} + q_{bias} - q_{passive} + J_{ball}^{T}m_{ball}(\ddot x_{ball}^{ref}-g),
\qquad
\tau_{ID} = b_j - J_{c,j}^{T} F_c .
]

质量矩阵包含机器人关节耦合和 armature。场景球体自由坐标在机器人需求与输出中剔除。关节阻尼、弹簧和其他已计入 MuJoCo 被动力的项通过 `qfrc_passive` 扣除。求解器未对库仑摩擦损失、关节限位反力及非轮地碰撞单独建模。参考速度以 0.02 s 采样，先做 1 帧标准差的轻量高斯滤波，再用中心差分和端点单边差分取加速度。自由基角速度和角加速度从世界系旋转至 MuJoCo 自由关节的局部坐标。四元数只用于姿态及坐标转换。名义球载荷使用计划附着区间内的球心轨迹与质量，分区间求导并通过球心 Jacobian 映射。参考附着标签只参与离线载荷计算。[B 表计算](../src/supermimic/sugarv2/contact_dynamics.py)

轮地 QP 使用每轮三个世界系力分量，最小化

[
\left\|W(J_{c,b}^T F-b_b)\right\|_2^2 + 0.002\|F\|_2^2 + 0.02\|F-F_{prev}\|_2^2,
\qquad W=\operatorname{diag}(1,1,1,1/0.45,1/0.45,1/0.45).
]

约束为 `0 ≤ Fz ≤ alpha × 1.5mg`、保守摩擦棱锥 `|Fx|+|Fy| ≤ μFz`，其中 `μ ≤ 0.65` 并考虑实际模型地轮摩擦参数。执行器与关节两种实际力矩限制的交集进入 QP。滚轮接触点由编译模型的圆柱轮胎与地平面构造，近零外倾按踏面宽度连续插值，离地高度按圆柱最低点计算。接触 Jacobian 包含轮关节旋转，`Jc·qd` 作为参考滚动一致性诊断。支撑计划从参考读取，FK 高于平面 15 mm 时禁用该接触。短接触窗以两端较小的 smoothstep 权重为准，默认加载和卸载窗 5 帧，摆动段严格零力。浮动基平衡使用软目标，力和力矩残差保存在标签中。[接触规划与 QP](../src/supermimic/sugarv2/contact_dynamics.py)

B 表分别保存 30D 广义加速度、计划接地与有效接地、支撑权重、力、点速度与离地高度、24D 逆动力学需求、18D `Kd·qd_ref`、18D 未裁完整前馈、执行偏移、浮动基残差、名义负载和每帧 QP 状态。执行前取 12 腿关节与 6 臂关节，将 `τ_ID+Kd·qd_ref` 转成等效位置偏移并先裁到 ±0.22 rad，再沿用 A 表的锚点标定与终端物理投影。训练每步只查选定的一张表。轮轴力矩保留用于求解约束和诊断，运行时仍发轮速。共有 23 个命令通道，分别为 12 腿、4 轮、6 臂和 1 对称夹爪。编译模型腿 PD 为 (250, 9)，臂 (32, 1)，夹爪 (850, 4)，轮速度增益 0.5。物理每步 5 ms，每 4 个子步发一次新命令。

缓存沿用原子目录发布与摘要核验。A 表协议保持原样。B 键包括参考内容与记录摘要、ID、模型与执行器签名、TCP、球质量、接触约束、求解器版本和参数。新参考通过已有几何与动作检查后，先完成动力学缓存校验，再加入 Motion Bank 并原子更新公开索引。实时控制只使用打包张量。退役停止采样，等在用 lane 释放后迁移帧与标签，并按相同映射更新引用。QP 失败时整条参考回退 A 并存原因，避免逐帧切换造成力矩跳变。单独验证了 B 缓存生成、入库、重复拒绝与压缩后标签逐元素一致。完整 1,000 条活动库通过 A 表入口加载，完整 B 标注尚未批量生成，本轮对配对回放的 60 条和缓存入库样例完成 B 标注。[打包和索引重映射](../src/supermimic/sugarv2/dynamic_reference.py) · [缓存与回退](../src/supermimic/sugarv2/dynamic_tables.py)

### 有辅助 A/B 配对回放

| 指标 | A 固定 20 | B 固定 20 | A 随机 40 | B 随机 40 |
|---|---:|---:|---:|---:|
| 首球真实双指 | 16/20 | 20/20 | 33/40 | 39/40 |
| 首球真实抬升 | 16/20 | 19/20 | 31/40 | 39/40 |
| 持球 2 秒 / 5 秒，累计球数 | 16 / 16 | 23 / 23 | 31 / 31 | 45 / 45 |
| 搬到篮框上沿，累计球数 | 2 | 9 | 4 | 21 |
| 物理落框 / 回合终点仍在框内 | 2 / 2 | 9 / 9 | 4 / 4 | 20 / 20 |
| 完整场景成功 | 2/20 | 4/20 | 4/40 | 9/40 |
| 换球 / 跌倒 | 0 / 0 | 5 / 0 | 0 / 0 | 11 / 0 |
| Base XY RMSE，cm | 10.63 | 10.21 | 9.52 | 10.52 |
| Base Yaw RMSE，rad | .302 | .208 | .299 | .213 |
| TCP RMSE，cm | 13.06 | 10.15 | 12.23 | 10.29 |
| 轮心 RMSE，mm | 12.83 | 11.05 | 12.81 | 11.19 |
| 接地侧滑 RMS，mm/s | 19.91 | 15.71 | 19.72 | 16.06 |
| 转向抬轮 RMSE，mm | 28.97 | 21.17 | 29.00 | 21.42 |

在 302,740 个参考帧中，全部 B QP 状态为 `solved`，60 条参考中实际回退 0 条，计划接地与 FK 可用接地分歧为零。合成约束不可行的测试返回 infeasible。站立时质量矩阵对称正定，最小特征值约 $1.51×10^{-5}$，重力 463.80 N，四轮法向力合计 463.57 N。浮动基残差为 0.233 N 与 0.0104 N·m。站立控制 50 步，机身高度 429.22–429.93 mm，未失稳。运动参考固定集逐场 P95 残差的中位数为 8.18 N 与 3.84 N·m，逐场最大接触点水平速度分量的中位数为 0.0183 m/s。A/B 对同一固定 20 条的带压缩发布耗时中位数 1.17/1.30 s，含当时 CPU 负载。最大等效前馈标注绝对值 51.43/53.70 N·m，相邻帧最大跳变量 31.54/30.85 N·m。数值来自整条参考标注，执行依旧按实际动作限幅。B 的随机集 XY 误差较 A 增大，且多完成了 11 次换球，整段 RMSE 涵盖的阶段随结束时间变化。[标注与站立数据](results/m1_dynamics_prior_ppo/annotation.json) · [A/B 逐场数据](results/m1_dynamics_prior_ppo/assisted_ab_replay.json)

## 3. PPO Teacher

Actor 使用 `93D 本体与上步动作 + 4D 目标 + 3D 显式速度指令 + 64D latent`。Reference Encoder 为 `252→192→128→64`，未来参考间隔 `[0, 2, 5, 10, 20, 35]`。Actor 主体为 `164→256→192→128→23`。独立 Critic 为 `363→256→128→1`，输入原始参考条件与 11D 阶段和任务计数。历史权重的观测、TCP、锚点和残差协议不同，复现时在原协议载入。新策略叠加物理单位残差 `s*tanh(u)`，腿臂 ±0.10 rad、轮 ±1.5 rad/s、单指 ±5 mm。A/B 两种模式下，最后一层零初始化的确定性 Actor 与名义控制的 `motor23` 最大绝对误差均为 **0**。默认高斯 logit 标准差沿用旧值 .085/.11/.09/.14，靠近零残差时约对应 .0085 rad/.165 rad/s/.009 rad/.7 mm。

CPU MuJoCo 同步采样，全部有效 transition 进入真实 GAE。采样与优化均在未变换的真实采样 logit 上计算同一高斯密度。tanh 和电机限位是固定执行映射，PPO 比率通过存下的 raw 动作计算，投影后命令用于物理与动作正则。自然任务结束、物理失败和任务内等待超时截断 GAE。采样块时间截断通过边界实际后继 Critic bootstrap。换球留在原 episode，下一步 Critic 读取新目标与真实物理状态。断点恢复载入 Actor、Critic、两个 AdamW 状态、活动库与 sidecar 身份、随机生成器状态及步数计数，仿真 lane 从正常 RSI 重新创建。

默认参数为 1024 环境、64 步、3 epoch、8 minibatch、$\gamma=.99$、$\lambda=.95$、ratio clip .2、Actor/Critic 学习率 8e-5/3e-4、Critic MSE 权重 .04、entropy 系数 0、全局梯度范数上限 1。一次常规迭代对应 65,536 真实步与各 24 次优化器更新。动作方差固定。默认 A 表，B 通过配置或 `--table table_b` 选择。PPO 入口只依赖真实物理 rollout 和固定表。既有 SuperMimic 学习器继续走原入口。[PPO 入口](../src/supermimic/sugarv2/dynamic_ppo.py) · [配置](../configs/m1_dynamics_prior_ppo.yaml)

### Reward Function Restoration and Adaptation

奖励以 50 Hz 按真实 transition 计算。记 $E(x;s)=\exp(-\|x\|^2/s^2)$，$r$ 为姿态四元数点积平方，$q_n$ 是按关节标定尺度归一的跟踪误差，$h$ 是相对目标球出生球心的实际升高。历史跟踪权重用实测、无缺失持球时的 1，计划运输但脱手时乘 .65。BPTT 旧版用参考附着标记控制双指奖励启用。恢复版在真实抬升资格后启用现有仿真持球辅助，持续奖励要求实测球心距 TCP 小于 45 mm、相对速度低于 .35 m/s，并有双指接触或已接合的物理辅助。抓起事件、合法释放与框底接触判定继续由当前任务提供。

| 项目 | #1049 历史公式 / 权重 | 修改前 BPTT | 本轮 PPO 公式 / 权重及适配 | A 固定实测范围 |
|---|---|---|---|---:|
| 机身位置 | $E(\Delta xyz;.24)$ | $E(\Delta xy;.24) + E(\Delta z;.05)$ | 恢复历史 3D 位置核 | 0 至 1 |
| 机身姿态 | $.6\exp(-(1-r)/.045)$ | 倾角核权重 1、尺度 .15，偏航核权重 .6、尺度 .20 | 恢复历史四元数核 | 0 至 .60 |
| 关节与夹爪 | $.5\exp(-\sum q_n^2/(24\cdot.32^2))$，屏蔽轮位置 | 18 个位置关节取均值，另加 .35 夹爪 Cauchy 跟踪 | 恢复历史 24D 分母及双指归一 | 0 至 .500 |
| TCP | $1.2E(\Delta p_{TCP};.09)$ | 同尺度指数核 | 保留，采用当前 TCP 标定 | 0 至 1.20 |
| 机身线速度与偏航速度 | $.7E(\Delta v_{xyz};.20)$ | 平面速度核 .7 加偏航速度核 .5 | 恢复历史三维速度项 | 0 至 .70 |
| 轮速 | $.35\exp(-\operatorname{mean}(\Delta\dot q_w^2)/9)$ | 同公式 | 延用历史轮速 | 0 至 .35 |
| 轮心与侧滑 | 无额外项 | $\operatorname{mean}E(\Delta p_w;.04)$，$-.5\operatorname{mean}(c_w(v_{lat}/.15)^2)$ | 延用当前轮足约束，轮心跟踪也受掉持降权 | 轮心 0 至 1，侧滑 −5.480 至 0 |
| 接近 | $.65E(p_{TCP}-p_{ball};.07)$，抓起前且早于释放参考 | 对中 $2E(\Delta p;.045)$，局部相对目标权重 1，球轨迹权重 1.6 | 恢复历史抓前接近，引导当前真实目标球 | 0 至 .639 |
| 连续抬高 | $2·grip·\operatorname{clip}(h/.10,0,1)$ | 接触最多 +3，按参考附着或闭爪门控 | 恢复高度比例，适配出生球心 | 0 至 2 |
| 抓起事件 | +4，旧真实双指并抬高后打点 | +3 | +4，现有真实资格和 35 mm 门槛，每球一次 | 0 至 4 |
| 持球 / 缺失 | 按规划 $+1.2·held-.55·missing$，缺失跟踪权重 .65 | 无显式带载项，另有随等待累加的惩罚 | 相同权重，从当前球安全抬升阶段启用，在释放后关闭 | 0 至 1.2 / −.55 至 0 |
| 带载运输 | $1.8·\operatorname{clip}(\Delta s/(.30\Delta t),-1,1)$，两端均持球，旧前段沿底盘参考方向 | 无专门进度项 | 相同尺度，用实际球到当前投放目标的平面距离差，须两端均稳定持球 | −1.8 至 +1.8 |
| 越沿 | +8，一次，持球且球底越沿、球体投影在开口内 | 无独立越沿奖 | 恢复同一几何条件，按球记录 | 0 至 8 |
| 稳定与投放 | 框底稳定时每步 +2，稳定计数阈值处 +15，要求已越沿且机器人未碰框 | 放置事件 +10 | 恢复历史条件及权重，使用实际合法释放与框底计数 | 0 至 2 / 0 至 15 |
| 碰框与跌倒 | 实际碰框每步 −2，终止 −7，掉球独立覆盖 | 跌倒 −7，碰框无独立项 | 恢复机器人子树与篮框接触传感，−2 与 −7 | −2 至 0 / 0 |
| 掉球 | 终止步总奖励 −15 | 过阈值终止，无单独 −15 | 恢复覆盖式 −15，含辅助开爪丢球事件 | −15 至 0 |
| 动作 | $-.03\operatorname{mean}(a^2)-.25\operatorname{mean}((a-a_{prev})^2)$ | 相同 | 同一实际归一化执行命令 | −.0118 至 0 |

A 固定轨迹核验 27,512 个真实步，单步总奖 −15 至 21.658，均值 6.291。16 次抓起、2 次越沿、1 个严格投放奖励、4 次掉球。两次物理落框中有一次因历史的碰框排除规则未领 +15。B 固定轨迹核验 40,650 步，5 次真实换球、9 次越沿、8 个严格投放奖励。A/B 所有掉球步均为 −15 且运输奖励为零，每球越沿和投放奖励最多一次。B 的换球步对应下一个物理观测中的任务编号加一。按实际阶段分箱覆盖接近、闭爪、抬升、运输、释放和投放。A 的稳定举升、持球和运输项单步均值分别为 1.165、.696 和 .162，跟踪仍占多数累计权重。侧滑负峰有短时尖峰，每步平均 −.043。保留轮足权重供审核。真实推进到合法落框的样本少于持球样本，这是观察到的覆盖差异。[逐阶段各项范围与换球记录](results/m1_dynamics_prior_ppo/reward_phase_checks.json) · [奖励实现](../src/supermimic/sugarv2/dynamic_ppo_reward.py)

## 4. 验证、复现与审核项

- 相关回归 **55 passed、6 skipped**。新增测试覆盖接触加载/卸载、摆动轮零力、摩擦约束、不可行状态、零初始化、raw 高斯概率和真 GAE 跨球/跨 reset。
- A 表 CUDA、B 表 CUDA 各执行一个 `4×8` rollout 和各两个优化器 step。A 表 checkpoint 另在 CPU 恢复一个同规格 rollout，累计 64 步和各四次优化器更新。CUDA 采样一致性核对最大 logp 误差 $3.82×10^{-6}$，CPU 恢复时为零。三次实际 2、3、4 球物理换球 dry-run 均通过，切目标瞬间 qpos/qvel 不变。B 的初始 checkpoint 通过 headless replay。规模验证限于 smoke，尚无 1024 lane 吞吐或训练质量结论。[Smoke 数据](results/m1_dynamics_prior_ppo/ppo_smoke.json)
- 支撑优化容许动态残差，转向与接地切换附近仍有较高的力矩差分。B 的增益只由配对物理回放建立，尚无正式 PPO 训练证据。整个 B 活动库需先完成离线标注。在线接入和压缩在已审核参考上验证，长期持续生成与替换未在本轮启动。
- 审核重点是严格碰框投放奖、保留的侧滑尺度、B 标注计算成本和正式 PPO 的实测吞吐。训练默认 A 作为可复现基线，配置可直接选择 B。在审核完成前，实验产物止于物理回放和有界更新。

### 本地命令

在 `/home/yifeiy/ws_supermimic_sugarv2` 使用 `go2_unilab` 环境。B 表需要 OSQP，锁定文件包含可选依赖 `m1-dynamics`，本轮使用 MuJoCo 3.11.0、OSQP 1.1.3。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install 'osqp==1.1.3'
base=logs/m1_multiball/teacher_full_residual_dynamic_bank_240min
cfg=configs/m1_dynamics_prior_ppo.yaml
run=logs/m1_multiball/dynamics_prior_ppo.GSQNBsPG

python scripts/audit_m1_teacher_history.py --assisted-only \
  --teacher logs/m1_assisted_ball_teacher_student_20261130/teacher/teacher_best.pt \
  --output /tmp/history_295_assisted.json
python scripts/audit_m1_teacher_history.py --assisted-only \
  --teacher logs/m1_unilab_teacher_assisted_forty_minutes/training/teacher_best.pt \
  --output /tmp/history_1049_assisted.json

fixed=(--bank logs/m1_multiball/eval_1 --bank logs/m1_multiball/eval_2 \
       --bank logs/m1_multiball/eval_3 --bank logs/m1_multiball/eval_4)
random=()
for n in 1 2 3 4; do
  random+=(--bank "$base/eval_final.4Mudn8Jl/random_$n")
done
python -m supermimic.sugarv2.dynamic_train evaluate \
  --checkpoint "$base/teacher.pt" --learning-config "$cfg" --table-baseline table_a \
  "${fixed[@]}" --assist-hold --steps 11100 --output /tmp/m1_table_a_fixed.json
python -m supermimic.sugarv2.dynamic_train evaluate \
  --checkpoint "$base/teacher.pt" --learning-config "$cfg" --table-baseline table_b \
  "${random[@]}" --assist-hold --steps 11100 --output /tmp/m1_table_b_random.json

python -m supermimic.sugarv2.dynamic_train replay \
  --checkpoint "$base/teacher.pt" --learning-config "$cfg" --table-baseline table_b \
  --bank logs/m1_multiball/eval_1 --reference e7eaee7d9066-31e0539b3332-1-00000000000163e0 \
  --assist-hold --viewer --output /tmp/m1_play_b.npz

python -m pytest -q tests/test_m1_dynamics_prior_ppo.py tests/test_m1_dynamic_multiball.py \
  tests/test_m1_supermimic_alignment.py tests/test_m1_hierarchical_ball.py
python -m supermimic.sugarv2.dynamic_ppo --bank-from-checkpoint "$base/teacher.pt" \
  --learning-config "$cfg" --smoke --device cuda:0 --output /tmp/m1_ppo_smoke
python -m supermimic.sugarv2.dynamic_ppo --resume /tmp/m1_ppo_smoke/teacher.pt \
  --smoke --device cpu --output /tmp/m1_ppo_resume
```

回放命令中的 `table_b` 可换为 `table_a`。固定集和随机集两张表均按上面对应命令执行。对全库预计算 B 时，编译场景可使用仓库内这次 A 表回放生成的 `a_assisted_fixed.xml`。新环境可先执行固定集 A 回放生成等价场景。留出参考可另外用 `--index` 指定。

```bash
python scripts/annotate_m1_dynamics.py --source table_b \
  --bank-from-checkpoint "$base/teacher.pt" --scene "$run/a_assisted_fixed.xml" \
  --output logs/m1_dual_head_prior_cache
```

正式训练命令保留预算变量，待用户审核给出迭代数。此命令本轮未执行。

```bash
python -m supermimic.sugarv2.dynamic_ppo --bank-from-checkpoint "$base/teacher.pt" \
  --learning-config "$cfg" --table table_a --iterations "${M1_PPO_REVIEWED_ITERATIONS:?}" \
  --bank-capacity 1000 --online-workers 1 --worker-cpus 19 \
  --cpu-ids 0 2 4 6 8 10 12 13 14 15 16 17 --device cuda:0 \
  --output logs/m1_multiball/teacher_dynamics_prior_ppo
```

### 文件与产物

| 文件 | 内容 |
|---|---|
| `contact_dynamics.py`、`dynamic_tables.py`、`dynamic_priors.py`、`annotate_m1_dynamics.py` | B 离线 QP、审计字段、A/B 缓存与回退 |
| `dynamic_reference.py`、`dynamic_actions.py` 现有接口、`dynamic_execution.py`、`dynamic_control.py`、`dynamic_curriculum.py` | C1 合成、23D 执行、动态库准入和同步压缩 |
| `dynamic_ppo.py`、`dynamic_ppo_reward.py`、`m1_dynamics_prior_ppo.yaml` | PPO learner、历史奖励与默认辅助 |
| `dynamic_train.py`、`dynamic_learning.py`、`dynamic_unilab.py`、`dynamic_policy_trace.py`、`interaction_reference.py` | 共用采样与评估入口、真实接触/碰框传感和记录 |
| `audit_m1_teacher_history.py`、`test_m1_dynamics_prior_ppo.py`、`pyproject.toml`、`uv.lock` | 历史复现参数、测试与可选求解器依赖 |

逐场结果与摘要位于 `docs/results/m1_dynamics_prior_ppo/`。完整物理轨迹、原始运行日志、标注缓存和 smoke checkpoints 留在本机实验目录。代码与结果提交位于 `feat/sugarv2-m1-student`。

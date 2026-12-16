# CoMotive M1 参考运动跟踪与动力学交替训练

本轮增加真实 MuJoCo 跟踪 PPO、基于失败片段的 RSI 和实际状态逆动力学监督。Teacher 决定完整 23D 名义运动，Dynamics 预测 18D 等效前馈。两者通过 `compose_motion()` 合成 Motor23，闭环跑在现有抓后 CONNECT 协议下。评估从完整出生开始。训练的 RSI 片段结果单独记账。网络结构、参考窗口、物理单位、任务输入和执行限幅沿用上一轮。[架构合同](m1_command_latent_teacher.md) · [历史 PPO 诊断](m1_ppo_training_diagnostics.md)

## 每个交替块的执行顺序

1. 在 CPU MuJoCo 固定当轮 Actor、Critic、Dynamics 和 Gaussian std，采集物理转移。存储动作采样时的均值、原始 Gaussian action、log probability、Actor 条件以及独立 Critic 输入。在控制前抽样记录动力学所需的 qpos/qvel、参考帧、gate、支撑、CONNECT、预测补偿和动作。
2. 依据物理事件更新失败统计，保留有效物理快照。Teacher 使用该批真实数据更新 Actor 和 Critic。每次 Actor optimizer step 后检查整批精确 KL，梯度过程只更新 Teacher 参数。
3. 用本轮抽取的实际物理状态计算逆动力学标签。将有效样本加入分阶段 replay，冻结 Teacher，用历史和在线标签监督更新 Dynamics。
4. 同状态同 Motion23 比较改动前后的补偿、Motor23 和独立验证损失。到配对评估轮次时，固定 Teacher 和开发场景比较闭环。如果 guard 拒绝更新，恢复 Dynamics 权重和 AdamW 状态并允许一次半步长重试。
5. 发布接收后的 Dynamics 版本和困难采样概率，开始下一次真实采样。每轮检查冻结模型的张量逐元素相等。PPO 使用原 rollout 一次，监督 replay 可跨轮复用。

旧 Residual Controller 用于产生训练布局 RSI 快照。可选在线辅助监督查询其当前物理状态上的 motion。查询时以零前馈调用原执行映射，从 `exec41[:23]` 取得已经处理名义运动、C1 和 RL residual 的 Motion23。旧策略只在 Teacher rollout 中跟踪误差较小、稳定、无碰篮且下一步未终止的状态上提供标签。对固定动作为目标做执行范围归一化后的 SmoothL1。PPO 日志独立记录 Encoder/Decoder 两种梯度范数、加权比例和余弦相似度。实际动作始终由新 Teacher 和当前 Dynamics 生成。辅助权重默认为 0，实测对照为 0.25。[入口](../scripts/m1_alternating_training.py) · [真实采集与奖励](../src/supermimic/sugarv2/tracking_rollout.py) · [采用的交替训练参考](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/runners/supermimic_runner.py)

## 奖励、任务切换与提前终止

复用 `PhysicalTeacherReward` 的底盘、腿臂、TCP、轮速、轮心、侧滑、抓取、运输、释放、落框和正则项。在本入口额外添加腿部速度、臂部速度、机身世界系角速度三项。初始权重为 0.15/0.15/0.10，高斯尺度为 1.5/1.2/0.60 rad/s。参考未填充帧的腿/臂速度 RMS 为 0.342/0.312 rad/s，角速度 RMS 为 0.094 rad/s。旧 Controller 的干净、轻扰动、标准扰动三组档案抽样中，实际相对参考的腿/臂速度 RMS 为 0.115–0.125/0.123–0.131 rad/s，角速度为 0.076–0.082 rad/s。尺度给普通跟踪速度误差留余量，可独立置零作对照。后状态使用该转移由物理 gate 返回的参考帧及旧任务 gate。等待及参考时钟冻结时，速度目标为零。跨球切换转移保留旧球的实际接触、持球、释放和落框，并在下一步开始新目标。Task 仍为实际机身坐标的 `[x, y, z, mode]`。时间上限截断单独计算重置前 value bootstrap，真实终止保留失败奖励并切断 GAE。

恢复性判定用现有 MuJoCo 关节限位、安装位置和 TCP 做 24,000 个 FK 采样，在 4 cm 体素表存至近似工作区距离。近似可达空间包含姿态和碰撞可行性有待物理验证的候选点。以当前机身平移速度及 yaw 角速度，积分 0、0.375、0.75 秒的底盘运动。只有接近或运输时参考 TCP 已距目标 0.45 m 以内，实际底盘同时偏离参考超过 0.35 m 和 0.75 rad，且预测目标持续在工作区外 0.25 m 以上，才开始考虑终止。还要求目标方向不在恢复，连续 20 步内平面距离恶化超过 0.06 m。转向、接触抓取、投放、等待和换球期间保留纠偏机会。普通碰篮继续走原碰撞奖励。原因记录为 `fall`、`drop`、`task_timeout`、`unrecoverable_tracking`、`episode_timeout`、`success`。新终止的额外代价为 −7。

从干净、轻度和标准扰动训练档案分层抽取 47 场，重放实际运动和物理 gate。24 条完整成功轨迹均未误终止。23 条历史失败也均未提前终止，平均节省 0 步。这批失败主要集中在投放及抬升超时，当前恢复性判定刻意保留相应局部操作。单元测试验证持续远离能触发终止，向目标纠偏及冻结状态能继续。完整历史数据上的误终止率和控制步节省都待扩大验证。[历史回放结果](results/m1_alternating_training/archive_audit.json) · [恢复性判定](../src/supermimic/sugarv2/tracking_rsi.py)

## 困难采样与接触快照

每条参考拆为 50 帧一段。每个 episode 首次进入某段才计一次访问，失败按实际参考帧回填。使用 `(failures + 4×0.03)/(visits + 4)` 平滑，困难权重为 `f[i] + 0.8 f[i+1] + 0.64 f[i+2]`。只向同一条参考的过去两段回溯。有快照的段才参与采样，同球数布局共享该组配额。完整出生、均匀 RSI 和困难 RSI 的请求比例为 30/30/40，尚无失败时困难分布为均匀分布。每个交替块结束后更新采样概率。访问、失败、布局、参考帧区间和快照阶段作为采样元数据独立保存。

用旧 Residual Controller 与原冻结 Dynamics 从 16 个训练布局采集。16 场均物理完成后保留共 1,958 个快照，其中 1,027 个 CONNECT 活跃。快照包含多球 qpos/qvel、当前参考及目标 gate、约束锚点、上一实际 Motor23、十帧历史和奖励状态。恢复测试覆盖抓取、抬升、运输、投放和撤离，运输及投放恢复了激活的 CONNECT。所核对张量与原快照逐元素相等。在线快照准入受身体高度、参考跟踪误差、任务有效状态和可恢复性约束。每段最多三条，保留旧策略锚点，在线记录按阶段刷新或替换。完整出生与两类 RSI 的任务指标分别记录。已持球的片段只有实际产生新的抓取事件才计入首球抓取。[快照及终止回放](results/m1_alternating_training/archive_audit.json) · [RSI 与提前终止来源](https://arxiv.org/abs/1804.02717) · [困难片段采样来源](https://arxiv.org/html/2508.08241v4)

## 实际状态动力学和监督混合

标注使用独立 `MjData`，从每条抽样转移的控制前 qpos/qvel 重新计算质量矩阵、偏置、被动力和实际轮地接触点。参考加速度使用 B 表的平滑速度差分，参考角加速度映射到实际机身坐标。等待时将期望速度和加速度置零，接触或任务切换邻域不入监督池。轮地接触点按当前 MuJoCo 接触聚合，QP 使用原浮动基座权重、摩擦棱锥、法向力和执行器约束。对独立样本清空上次接触力和求解器 warm start。自由球体的质量块不在机器人动力学子块，有明确持球状态时通过实际球心及工具雅可比传入一次负载。监督目标为腿臂的 `tau_ID + Kd·qd_ref`，在有效参考锚点按原 B 表等效偏移 ±0.22 rad 及执行约束投影。实际 Motion23 用于复核该补偿的执行边界。没有使用总电机力矩、解码器反馈误差或 C1 作为动力学标签。

过滤失效终态、姿态或偏差超标、接触不支持或切换、持球歧义、QP 不可行、基座合成残差大于 0.22 倍机器人重力、等效位置需求大幅越界以及非有限值。参考态共用核与历史 B 表缓存对照中，逆动力学、接触力、基座残差、等效位置偏移和 `tau_total_pre` 的逐项最大差均为 0。物理档案没有保存完整 qpos/qvel，回放对照重建机器人关节、机身和当前球，作为离线近似。在线 pilot 则直接截取完整状态。对干净/轻扰动/标准扰动分别接受 424/395/414 个档案标签。相对 B 表的腿部等效目标差 RMS 为 16.09/12.25/15.91 mrad，臂为 3.86/3.60/3.54 mrad。相对冻结 Dynamics 的对应 RMS 为 15.76/11.98/15.75 与 3.92/3.65/3.62 mrad。实际接触位置、参考命令帧与控制帧之间的差异、姿态偏移和载荷状态都可能造成这部分偏差。这些差异表明单帧 51D 输入学习的是状态分布上的有效补偿，多个参考加速度和接触条件可对应相同本体状态。[档案逐关节比较](results/m1_alternating_training/archive_audit.json) · [QP 共用核](../src/supermimic/sugarv2/contact_dynamics.py)

历史训练/验证标签通过本地 NPY mmap 读取。在线 replay 按阶段分桶限容，用保留的训练布局作为在线验证，采样每个监督块内无放回。每块 4 个 batch × 2048，在线占比目标为 50%，数量不足时历史标签补齐。沿用等效位置归一化与腿臂等权 SmoothL1，AdamW 起始 2e-5。单次更新校验历史验证、在线验证、固定探针上的补偿和执行 RMS。逐块历史误差上限为上轮的 1.06 倍，另设预训练权重固定验证误差的 1.15 倍上限。在线误差容忍 2%。补偿差 RMS 上限 3 mrad，单通道最大差上限 15 mrad。配对闭环检查跌倒、掉球、首球抬升、完成及 TCP/XY 误差，并记录腿、臂误差。超限恢复优化器及权重，最多再试一次。[监督回放与更新](../src/supermimic/sugarv2/tracking_dynamics.py)

## Teacher PPO 与动作探索

Actor LR 初始 3e-6，Critic LR 3e-4，默认每轮八个 minibatch。采样前从当前真实出生与 RSI 状态抽取最多 512 个，试验同一组 Gaussian 噪声在不同 raw std 下通过 tanh、非对称动作尺度、Dynamics 和执行器限幅后的 Motor23 探索 RMS。用最接近腿 8.5 mrad、轮 0.165 rad/s、臂 9 mrad、夹爪 0.7 mm 的 23 个尺度，运行内保持固定。校准时 J6 约 10.3 mrad、夹爪约 0.68 mm。后续学习若改变 tanh 饱和程度，实际探索仍以 rollout 统计为准。

新路径保留标准 PPO surrogate，只在两个 advantage 符号各自应当裁剪的一侧进行裁剪。异常未截断概率比可触发非有限检查。固定 std 的精确条件 KL 始终相对于该 rollout 的旧策略均值计算。记录整批均值、高分位数、动作通道、未截断 log ratio 和 Clip Fraction。整批均值达到 0.01 时停止额外 Actor 更新，均值超过 0.02 或 P99 超过 0.10 时恢复权重和 AdamW 参数、矩及步数计数。最多重试两次。独立 Critic 仍用各 minibatch 更新。CPU/CUDA 初始 logp 差保持原 0.002 校验。测试强制第一步越界，证实 AdamW 已有 moments 和参数都能恢复。[Teacher PPO](../src/supermimic/sugarv2/tracking_ppo.py) · [上一轮首步 KL 复现](m1_ppo_training_diagnostics.md)

## 实验结果与边界

| 真实物理实验 | 控制步 | 精确 KL 最大均值 / P99 | 接纳 Actor 更新 | 有效动力学标签 | 接纳 Dynamics 块 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 环境联合 smoke | 32,768 | 0.00344 / 0.02861 | 32/32 | 3,790/4,096 | 4/4 |
| 1024 环境性能验证 | 262,144 | 0.00184 / 0.01785 | 32/32 | 3,786/4,096 | 4/4 |
| 1024 环境交替 Pilot，累计历史上限 | 1,048,576 | 0.00184 / 0.01785 | 128/128 | 15,058/16,384 | 10/16 |
| 同种子固定 Dynamics Pilot | 1,048,576 | 0.00184 / 0.01776 | 128/128 | — | — |
| 在线辅助监督对照 | 262,144 | 0.00185 / 0.01806 | 32/32 | 3,796/4,096 | 4/4 |

两组 Pilot 使用同一随机初始化、相同 16 个训练布局、初始 std 和采样种子。交替 Pilot 全程 Clip Fraction 为 0–1.04%，CPU/CUDA 初始最大 logp 差为 3.05e-5，Critic explained variance 从 0.001 升至 0.460。每个交替块完成冻结张量的逐元素检查。带累计上限组的实际完整出生/均匀 RSI/困难 RSI 为 705/694/921 次，在线及旧策略快照合计 2,873 条。最终 1,624 个可采样 Bin 中，361 个失败或其前两秒的 Bin 获得 82.1% 的困难采样概率。训练完整出生有 332 次任务终止，均为任务超时。RSI 有 128 次片段终点成功。实际失败前中位有效时长为 575 步，恢复性判定在该组没有触发。困难分布已集中到超时边界，随后运动阶段的开拓仍待验证。[逐块统计](results/m1_alternating_training/blocks.csv) · [分段访问与权重](results/m1_alternating_training/difficulty_bins.csv)

![各参考的失败时间轴及困难重置概率](results/m1_alternating_training/difficulty_timeline.png)

首个 105 万步交替试验使用逐块历史误差阈值。历史验证损失从 0.001349 升到 0.001903，增加 41.0%，说明多次小更新累积会削弱历史拟合。加入相对预训练基线的 15% 累计上限后，最终损失为 0.001552。16 块中 10 块被接纳，14 次候选更新被拒绝（含重试）。接纳更新的探针等效位置最大变化为 7.36 mrad。在线验证抽样会随 rollout 更新。在同一块的固定在线验证样本上，接纳更新的在线损失相对改善中位数为 0.21%。第 8 块的候选更新在离线检查被拒绝，第 16 块通过配对开发探针。四场配对探针在该短时段的 TCP RMS 均约 0.7134 m，均没有跌倒、掉球或首球抬升。这支持短时执行相容性，尚无动作技能收益证据。[标签过滤、guard 和配对数值](results/m1_alternating_training/run_summary.json)

![PPO 精确 KL 和历史验证损失累积](results/m1_alternating_training/training_diagnostics.png)

辅助监督对照接纳 1,022 条旧策略动作标签。权重 0.25 时，加权监督梯度占 PPO 梯度约 0.032%–0.054%，梯度方向余弦随模块和批次在 −0.200 至 0.120 间变化。短跑保持 PPO KL 约束，辅助项对技能形成的效果仍未验证。[辅助监督梯度](results/m1_alternating_training/run_summary.json)

### 完整出生评估

| 策略和前馈 | 固定 20 场完成 | 随机 40 场完成 | 独立保留 100 场完成 |
| --- | ---: | ---: | ---: |
| 旧 Residual Controller + B 表，历史成绩 | 19/20 | 39/40 | — |
| 旧 Residual Controller + 原冻结 Dynamics，历史成绩 | 20/20 | 39/40 | — |
| 新 Teacher + 固定 Dynamics，105 万步 | 0/20 | 0/40 | 0/100 |
| 新 Teacher + 交替 Dynamics，105 万步 | 0/20 | 0/40 | 0/100 |

两个 Pilot 各 160 场均在抓取门控处超时，没有首球接触、首球抬升、跌倒或掉球。固定 20 场的 TCP RMSE 中位数在随机初始化、固定 Dynamics Pilot、交替 Pilot 分别为 1.3037、1.3037、1.3040 m，结束时长中位数都为 766.5 步。没有观察到完整出生任务技能或有效跟踪范围扩大。受控 KL、在线标签接纳和 RSI 末段完成不能替代从出生学习完整技能的证据。保留集只对确定的两组最终权重执行评估。[本轮评估摘要](results/m1_alternating_training/evaluation.json) · [旧 Controller 成绩](results/m1_command_latent/final_summary.json)

### 端到端效率

1024 环境 × 64 步性能阶段的物理采集、PPO、1024 条候选的单进程 QP、Dynamics 检查及更新的中位耗时分别为 5.55/0.295/0.732/0.305 s。采集内部 MuJoCo 中位 2.32 s，重置处理约 0.064 s。包含末轮配对闭环的综合吞吐约 7,471 控制步/s，采集阶段约 11,816 控制步/s。该阶段进程峰值 RSS 约 9.45 GiB（包含 mmap），PyTorch 峰值分配显存约 726 MiB。交替 Pilot 与固定对照有并发时段，绝对时间比较以单独的性能阶段为准。QP 尚未成为主要开销，配对闭环与冷缓存读取会拉长个别块。[效率与资源摘要](results/m1_alternating_training/run_summary.json)

## 后续训练依据

当前结果支持继续使用精确 KL 检查和累计历史 guard。仍需在完整出生上建立接近、对位、接触和抬升的技能，才能评估交替动力学是否带来任务收益。可以在训练布局上比较能提供早期运动梯度的辅助更新强度或初始化，继续使用完整出生场景作为技能验收。优先缩小新旧动力学标签冲突，包括按支撑形态及误差分组，以及用轻扰动、正常与持球状态的固定探针限制补偿漂移。提前终止下一轮应增加真实远离目标的物理失败样本，复核可恢复案例和节省步数后再调整判据。

32 项定向及旧物理控制路径测试通过。额外运行的旧 motion-prior 集成测试有 6 项环境依赖失败，其中 5 项在基线复现为缺少 `mjlab`，另一项报外部 AMP 源码缺少 `tools.motion_generation.m1_task_motion_schema`。原 Controller 和原 Dynamics 文件散列复核一致。实验本地目录为 `logs/m1_multiball/alternating_training.InsFRx57/`。训练在约定的短程 Pilot 内结束。


## 三小时配置与保存恢复

正式训练准备已提高 PPO 学习强度，启用经梯度定标的在线辅助监督，并将 Dynamics 目标训练混合改为历史/在线 75/25。Actor 与 Dynamics 的临时学习率回退分别在 rollout 和监督块边界恢复基础值。入口已支持全部 800 个布局、180 分钟墙钟预算、周期配对 checkpoint、完整恢复和周期完整出生评估。Recoverability 保留可选入口，正式初始配置关闭。下文可在当前入口验证历史 Pilot 的主要数值设置。在线辅助损失与学习率回退采用当前实现。正式启动、续跑及监控使用准备报告中的命令。[正式训练准备](m1_training_readiness.md) · [历史权重清理](m1_checkpoint_cleanup.md)

## 复现命令

使用 `go2_unilab`。运行目录写入本地 `logs/`，含训练权重、RSI 快照、探针及 JSONL。首次监督回放会将历史标签展开为本地 mmap 缓存。同一运行目录下的对照复用该缓存。保存的 Teacher 与 Dynamics 应成对传入评估入口。

```bash
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
controller=logs/m1_multiball/ppo_b120.QMkruPLP/train/teacher_1300.pt
dyn=logs/m1_multiball/learned_dynamics.c0ZwdiEw
demos=logs/m1_multiball/student_bc.VE5O70DU/demos
disturbed=logs/m1_multiball/student_disturbance.10nHtjvN
run=$(mktemp -d logs/m1_multiball/alternating_training.XXXXXXXX)
base=(--controller "$controller" --dynamics "$dyn/fit/frame/best.pt")
cli=(python scripts/m1_alternating_training.py)
"${cli[@]}" seed "${base[@]}" --clean "$demos" --per-count 4 --output "$run/seed"
python scripts/audit_m1_alternating_training.py "${base[@]}" --snapshots "$run/seed/chunk_0000.pt" \
  --archives "$demos" "$disturbed/light_train" "$disturbed/standard_train" --output "$run/audit"
train=("${base[@]}" --clean "$demos" --labels "$dyn/labels" --snapshots "$run/seed"
       --pilot --per-count 4 --epochs 1 --actor-lr 3e-6 --online-fraction .5 --aux-weight 0)
"${cli[@]}" train "${train[@]}" --envs 128 --blocks 4 --disable-early-termination --output "$run/smoke"
"${cli[@]}" train "${train[@]}" --envs 1024 --blocks 4 --early-termination --output "$run/throughput"
"${cli[@]}" train "${train[@]}" --envs 1024 --blocks 16 --early-termination --paired-every 8 --output "$run/guarded"
"${cli[@]}" train "${train[@]}" --envs 1024 --blocks 16 --early-termination --fixed-dynamics --output "$run/guarded_fixed"
"${cli[@]}" train "${train[@]}" --envs 1024 --blocks 4 --early-termination --aux-weight .25 --aux-samples 256 \
  --output "$run/auxiliary"
```

固定、随机与独立保留评估使用相同的物理成功条件。开发过程中使用训练外的四个验证布局作配对短探针。定稿后对独立保留集评估两个 Pilot 权重。

```bash
fixed=()
random=()
random_root=logs/m1_multiball/teacher_full_residual_dynamic_bank_240min/eval_final.4Mudn8Jl
for count in 1 2 3 4; do
  fixed+=(--bank "logs/m1_multiball/eval_$count")
  random+=(--bank "$random_root/random_$count")
done
for policy in guarded guarded_fixed; do
  paired=(--controller "$controller" --dynamics "$run/$policy/dynamics.pt" --weights "$run/$policy/teacher.pt")
  python scripts/m1_command_latent.py evaluate "${paired[@]}" "${fixed[@]}" --output "$run/${policy}_eval_fixed"
  python scripts/m1_command_latent.py evaluate "${paired[@]}" "${random[@]}" --output "$run/${policy}_eval_random"
  python scripts/m1_command_latent.py evaluate "${paired[@]}" --demo-test "$demos" \
    --output "$run/${policy}_eval_holdout"
done
python -m pytest -q tests/test_m1_alternating_training.py tests/test_m1_command_latent.py \
  tests/test_m1_learned_dynamics.py tests/test_m1_dynamics_prior_ppo.py \
  tests/test_m1_dynamic_multiball.py tests/test_m1_student_bc.py tests/test_m1_dual_head_execution.py
```

## 正式训练测评

150 分钟正式联合训练完成 85,983,232 个真实控制步。`best` 和 `final` 各从完整出生测评 160 场，所有回合均在抓取门控超时，首球双指接触、抬升和完整成功均为 0。[正式训练测评及逐场结果](m1_formal_training_evaluation.md)

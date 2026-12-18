# Go2 Spatial Contact Tracker 训练健康修复

## 阶段记录（2026-12-18 上午暂停时）

基线训练提交 `49931389c80f51e7577bdc8f13de0d75e8b00f6d`，失败分析提交 `a28df7224df82dba14fa1d181f9ca27ff621526b`。候选修复 `5593b975e4121c72058acb429ec47d3fe4b53f3c` 已逐项审查并与本地容量、恢复修改整合。以下保留暂停时的阶段记录，后续完整控制变量结果及最终结论在本报告的继续验证部分。

### 已实现的工程调整

- `contact_tracker/health.py`、`ppo.py` 使用任务局部 optimizer hook，在原生 RSL-RL 5.5.1 每次 Adam step 前限制实际 LR，检查固定 rollout probe 上的 KL 均值、分位数、最大值和 Critic 数值，并记录原生 minibatch ratio、梯度等诊断。异常时恢复 Actor、Critic、Adam 和 LR，丢弃 rollout storage。
- `ppo_climbing.py` 区分 attempted/accepted update，拒绝更新时停止、保存健康策略并跳过课程晋级。保存的物理状态是旧策略完成本次 rollout 后的状态。新增碰撞崩溃及无物理进展停止条件。
- `contact_tracker/task.py` 普通站立 Reset 使用真实足端 FK 几何判断接触历史，两后端初始接触力统一为零，第一物理步后使用真实传感器。PSPI 与 live checkpoint 恢复记录的接触状态和力。增加真实地面运动及节点捕获诊断。
- `unilab/env.py` 保留本地已验证的容量修改，`pspi.py` 返回实际捕获行，保留原有节点及课程任务判据。
- 目前默认地面目标、奖励、网络、动作和课程合同保持原配置。另提供固定名义站立距离条件下的单足初始指令诊断开关，默认关闭。

### 初步验证

- 两个专项测试文件的 CPU 测试为 36 passed、8 GPU cases skipped。八坡 CPU partial Reset 和实际 native PPO rollback/Resume 回归通过。先期 GPU partial Reset 已通过，八坡 GPU 扩展回归待运行。
- MJWarp 128 环境 5 updates 与 4096 环境 5 updates smoke 已执行。4096 主线 C 从短测继续恢复至 U32，U1–U31 全部完成40 minibatches，最大实际 LR 为 1e-4，完整更新 probe KL 均值最高约0.00585。尚未跨越历史 U62/U101 故障区间，也尚未观察到真实地面节点访问。
- U32 checkpoint 已保存，但日志写入时真实 episode age 的 NumPy float32 触发 JSON 序列化异常；已改为 Python float。U32 缺失单轮指标，不能据此补造。恢复点 `logs/go2_spatial_guarded_pilot/checkpoint.pt` 对应 U32。

### 地面专项证据

`results/go2_mani_contact_tracker/spatial_health_repair/first_step_summary.json` 保存八坡各65个起始距离的几何分析和真实物理对照摘要，完整逐步轨迹保存为同目录 `first_step_trace.json.gz`（原本地文件 `/tmp/go2-first-step-with-alignment.json.gz` 保留）。复现脚本为 `scripts/audit_go2_first_step.py`。

名义站立位置初始目标为 G3（已有三足各8.5cm转移），65个起点有60个至少一足误差超过5.5cm。固定当前基座 IK 均可达，但指令难度随随机站立距离变化。通过原规则控制器生成关节位置目标，并用实际 RL position PD 执行同类轨迹，得到以下20秒折扣回报。

| 行为 | 原指令收益 | 真实访问 |
|---|---:|---:|
| 静止 | 9.859 | 0 |
| 小幅身体调整 | 9.942 | 0 |
| 抬脚后冻结 | 7.993 | 0 |
| 摆腿结束 | 10.066 | 1 |
| 完成首次转移 | 10.599 | 1 |
| 完成初始空间目标 | 11.352 | 3 |

第一次真实落脚在0.94秒发生并获得0.8事件奖励。在0.82秒之前，运动前缀回报较静止低约0.0697，说明存在卸载/摆腿初期奖励屏障。完整转移仍然有收益。单足先导指令初步对照中，静止13.831、抬脚冻结12.088、完成首次转移11.197；目标成功后切换至更难指令导致后续稠密奖励下降。此结果支持进一步独立验证目标切换后的收益设计，尚不能证明仅修改初始指令就能学会步态。

历史 checkpoint 的网络统计记录在同一结果目录。U168 末层 RMS 约28.25，相比初始化约0.0131剧烈增大，均值头饱和、Log Std 大幅越界。没有 U62 前后直接权重，因此精确触发机制仍需 A/B/C 控制变量实验。

### 上午暂停时的恢复任务（已执行）

用户要求等 M1 完成后独占 GPU。Go2 GPU 实验当前暂停。CPU D0/D1/D2 的独立短程诊断已启动，目录为 `logs/go2_spatial_cpu_D0`、`logs/go2_spatial_cpu_D1`、`logs/go2_spatial_cpu_D2`，诊断配置在 `/tmp/go2-health-D0.yaml` 等。恢复时首先检查实际进程和 GPU，勿抢占其他训练。

主线 C 的恢复命令（其余118次更新，直到总150次或健康停止条件触发）：

```bash
conda activate go2_unilab
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m supermimic.push_elevator.contact_tracker.cli train \
  --backend mjwarp --envs 4096 --updates 118 --minutes 60 \
  --resume logs/go2_spatial_guarded_pilot/checkpoint.pt \
  --checkpoint-interval-minutes 1 --log-dir logs/go2_spatial_guarded_pilot
```

其后完成八坡 GPU Reset 测试、A（仅 Reset 修复）及 B（仅 LR 上限修复），结合 CPU D0/D1/D2 决定地面专项最小修正和短程 GPU 验证。当前只具备初步工程修复证据，Level 2 与 Level 3 均未验收。保留全部历史日志和 checkpoint，待实验完成后更新主报告与提交推送。

## 继续验证与逐项归因

工程修改快照 `d52e2703c21860b8d67e6df8918deafaf4513589`。早期 C、A 和 CPU 诊断在工作区尚未提交时启动，checkpoint 中记录的 HEAD 为 `a28df72`；本节明确区分训练当时使用的实验开关，未将旧 HEAD 当作实际修改后的源码。B 及后续训练应记录实际提交。原工作区容量和恢复点修改已纳入该提交，原始差异保留在 `/tmp/go2_health_existing.patch`。

### 原生 RSL-RL 审计

本机使用 `go2_unilab` 中安装的 RSL-RL 5.5.1。源码目录为 `/home/yifeiy/miniconda3/envs/go2_unilab/lib/python3.12/site-packages/rsl_rl/`。

| 检查对象 | 实际实现与证据 |
|---|---|
| `algorithms/ppo.py::act/process_env_step`、`storage/rollout_storage.py::add_transition`（173–199） | 保存原始 Gaussian action、old log probability、old distribution、value 和 observation。各张量经 `copy_` 写入 storage。`ClimbingVector._observations` 对 UniLab 重用的观测缓冲区 clone。回归测试逐条验证原始 action 的概率与保存值一致，包含 PD 目标限幅样本。 |
| `algorithms/ppo.py::compute_returns`（约175–202） | GAE 由 reward、done、next value 递推；rollout 非终止末步 bootstrap，任务20秒 finite horizon 自身终止且含 timeout penalty，碰撞同样不 bootstrap。回归测试核对实际 rollout 的 GAE 和 normalized advantage。 |
| `algorithms/ppo.py::update`（约235–312） | minibatch 内重新计算同一 action 的 log probability，ratio 为 `exp(new_logp - old_logp)`。surrogate clipping、value clipping、entropy、Actor/Critic 分别梯度 clip，随后共享 Adam step。原生核心保持；健康 hook 在 Adam step 前限制 LR。 |
| `modules/distribution.py::HeteroscedasticGaussianDistribution.update`（287–295） | 以 log 标准差参数化，裁剪后指数化一次。物理尺度由 `ContactActor` 的 1.30 倍动作映射换算，PPO 概率使用归一化动作。Actor 的 `distribution_parameters` 对固定 probe 直接返回同等 mean/std，测试验证不消耗 RNG，也不污染 native distribution cache。 |
| `models/mlp_model.py`、`dual_head_ppo.py::observation_scale` | 当前 Actor/Critic 使用固定观测缩放，未启用随 rollout 改变的经验归一化。未发现旧概率由新的经验统计量覆盖的机制。 |
| `storage/rollout_storage.py::mini_batch_generator`（225–231） | 原生随机排列覆盖所有可整除样本。4096×32、16384 minibatch 时每 epoch 八批，五 epoch 40 次；健康更新全数接受。 |
| `algorithms/ppo.py::load`（386–405） | 原生恢复 optimizer 后从 param group 同步内部 learning_rate。整轮保护拒绝时恢复两模型及 Adam state。实际注入有限灾难更新的回归验证 accepted update 不增长、不晋级、下次 Resume 可按正确计数训练。 |

以上审计和实际概率/状态回归没有发现题述 ratio 广播、原始 action 与限幅目标混用、旧张量被覆盖、std 重复指数化或终止 bootstrap 的具体错误。

原生自适应 KL 发生在每个 minibatch 内（`algorithms/ppo.py` 约240–266行），`KL < desired_kl/2` 时学习率乘1.5，上限 1e-2；`KL > 2*desired_kl` 时除1.5，下限1e-5，随后在同一 minibatch 使用该学习率执行 Adam step。旧训练实际峰值5.7665e-3，约初始值57.7倍。学习率下降发生在下一次重新计算 KL 时，已经执行的过大参数更新无法由下降抵消。新的 `health.py::guarded_update` 在 optimizer pre-hook 记录 scheduler 请求和真实 LR，post-hook 检查固定 rollout probe，分解均值项及方差项；平均 KL 0.5、单行 KL 10、Critic 绝对预测1000为诊断异常保护阈值，原生 0.01 desired KL 保持。

### Reset 实际对照及主线 C

统一名义站立 x=-0.725m，使用同一 U0 Actor，执行确定性 PD 命令并记录 0、20、40、60、80、100ms 的全部观测 block、真实力、mean、std、命令及状态。修复前两个后端 Reset 的 proprio 最大绝对差为1.0，privileged block 为3.1058，MuJoCo 初始总地面力1185.34N，MJWarp 0N；五帧 contact bit 分别为1111与0000。修复后两个后端全部观测 block 的初始差值均为0，初始力均0N，五帧1111；20ms 两端总真实地面力均约148.98N，后续至100ms 接近149N。详见 `reset_before.json` 和 `reset_after.json`。PSPI snapshot 的 force/history 及 selected-row reset 已在 CPU 和 GPU 测试。

C 使用 LR 上限和 Reset 修复，因30分钟无真实地面进展条件在 U148 正常停止。累计19,398,656个控制步，1805.34秒。U32 指标因前述 JSON 错误缺失，其余147个更新均记录40次接受 minibatch，合计5880次。真实更新 U62 Probe KL 为0.004306，U63 记录3686个20秒正常结束的20°回合，无碰撞。U101 Probe KL 为0.013851。全程正式课程保持20°，预览30°占约10%实际样本。

| C 指标 | 实测 |
|---|---:|
| 实际 LR 最大值 | 1e-4 |
| 完整更新 Probe KL 中位/最大 | 0.004843 / 0.059567 |
| 逐步检查 Probe KL 均值最大/行最大 | 0.066978 / 0.105855 |
| native minibatch KL 均值中位/最大 | 0.004789 / 0.019246 |
| Mean 与 Log Std 裁剪饱和比例最大 | 0 / 0 |
| 物理 std 中位数随更新的范围 | 0.02384–0.04000 rad |
| 20°+30°已记录正常回合 | 12,288，全部20秒超时 |
| 自碰撞、跌倒、buffer overflow | 0 / 0 / 0 |
| 真实地面节点、PSPI 快照、首前足坡面承载 | 0 / 0 / 0 |
| rollout / optimize 时间中位 | 10.289s / 1.052s |
| 吞吐中位 | 11,550 control steps/s |
| PyTorch peak allocated / reserved 最大 | 1.084GB / 1.439GB |

U50、U100 两次独立课程评估均为0/64。最终 U148 使用32个正常起点分别重放确定性和采样策略，两组都0/32真实访问，0碰撞，全20秒超时，前移峰值中位均0。C 已确认跨过历史两个故障区间，恢复训练健康；目前地面学习仍失败。完整统计见 `GPU_C.json` 和 `C_final_*.json`。

### 真实运动和任务语义

旧 U999 是历史最终接触目标策略，使用其实际源码 `e0be01b` 及权重，从同样0.60–0.85m范围的32个正常站立起点做确定性接近。在接近末端 ground node 前，真实前移峰值均值0.369m，1133个控制帧中仅175帧四足同时承载，181帧匹配某个序列足印，只有11个回合在运动、承载、base lag 和位置容差共同满足时访问 G1，其他21个回合一个节点也未访问。没有访问更后节点。它已经可以在历史任务中自主接近墙面，说明固定准静态足印及四足同时判据对已知有效动态运动覆盖有限。当前 selector 以 base x 选令，允许索引跳过；并无执行单腿时序的硬约束，实际目标的空间差异仍可能不适合对角动态步态。详见 `legacy_ground_gait.json`。此离线打分不导入任何旧轨迹作为新训练 Reset。

CPU D0/D1/D2 各32环境、150更新、153,600控制步，共同的40次 minibatch/update，均无真实抬足、节点和池。单独降低 Ground Hold 1.4→0.2（搭墙 Hold 不变），真实首次转移收益6.954、静止6.234，最早的奖励损失减小；同样的 CPU 训练仍零访问。D2 将真实落脚事件0.8调到5.0，静止13.831、首次转移14.855，修复了目标切换后的回报次序，却依旧未触发首次探索。这证实局部奖励屏障和目标切换的稀疏收益问题确实存在，单独两种调整在已测预算中均不足以产生摆腿。

旧任务的有符号接近进展权重12用于 D0 地面阶段对照（只奖励到合理近墙区域的实际 gap 减少，固定区域之外不再累积，重置时对齐原点）。32环境150更新后记录92次旧判据认可的访问和295个池条目。最终采样 replay 的15个首次访问中12个此前完全无腾空，余下也没有连续腾空前移；确定性前移中位3.93cm，最大抬足仅0.42mm。已确认旧真访问判据可由机身前倾及足端滑动触发。仅有真实距离和载荷变化不足以证明接触转移。日后这些数据不得当作成功摆腿样本。

新增可配置 `minimum_airborne_transfer_m` 诊断修正：0.02m时须有地面力<0.1N、球心高于半径1mm的连续控制帧记录，真实腾空前移至少2cm并重新承载，才允许新的 ground node visit。保留原四足位置、承载、base lag、安全和实际运动门槛；已经访问的当前有效节点保持可采集，因而不要求恰好在每8步采集时发生新落脚。真实 PD 对照 E/F 仍分别访问1/3个节点、捕获118/26个快照，默认静止与抬脚冻结仍0。跨 live Resume 保存 swing 中间状态，PSPI 从已访问物理节点恢复时重新统计下一次转移。已通过对应的反例及恢复回归。

进一步测试仅在当前固定命令下，对连续真实腾空期间水平目标误差的新低提供一个有限的进展收益。保持最佳距离账本，已承载滑动可更新最佳距离但收益为0，原路往返不重复领取，切换目标从实际足位重新计量。真实 PD E/F 的额外折扣收益分别0.185/0.483，静止0；签名回报的另一设计会惩罚正常支撑调整，已放弃该设计。此项及接近进展、Ground Hold 权重、单足先导选令当前均为诊断可配置选项，正式主线配方的选择待真实训练结果。详细折扣回报及事件计数见 `reward_physical_comparisons.json`。

### A 组控制变量结果

A 采用相同 seed 2026、4096环境、原始任务与相同起始 Actor/Critic 权重，保持 Reset 修复，将真实 LR ceiling 恢复为原生允许的1e-2。原六小时训练、C 与 A 的初始权重 SHA256 完全相同（见 `initial_weight_hashes.json`）。A 于 U1 已出现真实 LR 0.002563，U5 达到0.005767。U26 更新内部 KL 均值峰值0.345732，行峰值0.524597，完整更新后 KL 仅0.005775；因此此前仅观察 update 后的 probe 会漏掉这一变化。

第53次尝试更新第一步 Adam 使用 LR 0.0057665（57.7倍初始值），立即触发异常保护。固定 probe KL 均值1.226529、P90 1.617690、P99 1.991312、最大2.330099；均值变化贡献1.219743（约99.45%），方差贡献0.006786。此时 Critic probe 最大绝对预测6.899，rollout returns 为6.546–6.834、标准差0.0532，更新前 mean 与 log std 饱和比例均0、无 NaN/Inf。高学习率导致均值头突然移动的因果证据较强；观察到的旧 U62 崩溃后 trunk 爆炸和 std 下限饱和可能是后续扩大的失稳，现有历史权重不能恢复全部瞬时路径。

保护拒绝这次更新，保存 accepted U52、attempted 53 的健康 checkpoint，拒绝的 optimizer steps 为1、accepted minibatches为0。未采集异常策略的下一轮数据。A 累计688.18秒，拒绝前未产生真实地面访问。A 的逐步 LR、KL 和拒绝详情见 `GPU_A.json`。保护阈值成功拦截危险有限更新，未等待旧失败达到百万量级 KL。

### CPU 探索幅度与有效转移证据

历史 Independent Mani 初始物理 std 为0.075rad。本次同一 U0 Actor、同种子、32个正常站立回合的固定噪声物理对照：0.04rad 峰值抬足中位1.47mm、最大3.56mm，0.075rad 中位11.57mm、最大17.98mm。后者有2个旧节点访问，一例没有连续腾空前移，另一例最长有效前移累计约1.4cm，低于本次真实腾空转移判据。两组都0碰撞，未改变探索结构或物理动作缩放。这说明0.04rad在初始 standing 状态对真实摆腿探索的覆盖非常有限，增大噪声本身也可能带来滑移。详见 `random_std_*.json`。

下表列出32世界、150 updates 的 CPU 控制变量筛选。真实 ground visit 在旧判据组保留旧统计名称，在开启腾空判据组要求实际卸载、腾空前移及落脚。

| 诊断配置 | 初始 std rad | 真实/旧判据访问 | 池有效条目 | 观察结果 |
|---|---:|---:|---:|---|
| D0（原随机距离、原选令） | 0.04 | 0 | 0 | 无有效抬足 |
| D1（固定名义距离） | 0.04 | 0 | 0 | 无有效抬足 |
| D2（单足先导命令） | 0.04 | 0 | 0 | 无有效抬足 |
| D0 仅降低 ground hold | 0.04 | 0 | 0 | 减少局部屏障但无探索 |
| D2 事件奖励5.0 | 0.04 | 0 | 0 | 回报顺序改善但无探索 |
| D0 历史 base progress 12，旧判据 | 0.04 | 92（旧） | 295 | 含前倾/拖脚的假访问 |
| D0 base progress 12 + 腾空判据 | 0.04 | 0 | 0 | 前移但无完成转移 |
| 上项增加腾空 progress 12 | 0.04 | 0 | 0 | 无有效抬足 |
| 原 D0 奖励 + 腾空判据 | 0.075 | 0 | 0 | 单独提高噪声未解决起步 |
| D0 base progress + 腾空判据 | 0.075 | 56 | 490 | 真实采样转移，独立均值策略仍弱 |
| 上项增加腾空 progress 12 | 0.075 | 61 | 683 | 真实采样转移；部分独立回放触坡 |
| D2 事件5.0 + 腾空判据 | 0.075 | 0 | 0 | 单足先导目标配方仍失败 |

这组对照支持接近方向的运动激励与初始探索幅度存在交互。D0 base progress 加0.075rad 已发现真实落脚；同时增加腾空进展奖金的 CPU U82，32个独立确定性回合仍无节点访问，采样回合2个真实访问，记录到每脚连续腾空前移约2.9cm和4.7cm。U150 采样回放前移峰值中位0.319m，13/32激活最终目标，3/32获得首次坡面承载，16/32发生违规碰撞（小腿），无双足稳定。去掉腾空进展奖金的 U150 采样回放前移中位0.292m，12/32激活最终目标，0/32首次坡面承载，27/32碰撞（头部）。两组均值策略尚未学会动态步态。CPU 小规模数据用于选择必要的 GPU 验证，不能推定在4096环境中同等学习速度或成功率。

最后一个有依据的单因素 CPU 对照，在0.075rad、base progress 12、真实腾空判据条件下将 ground hold 1.4降为0.2，保持搭墙阶段权重1.4及所有安全条件。150次更新实际记录94次真实地面访问和463个池条目，独立 U150 采样策略32/32 激活最终目标、3次真实地面访问、1次首前足承载、0次碰撞；前移峰值中位0.429m；确定性策略前移中位0.055m、0次真实访问。相比保留较强 ground hold 的采样回放（27/32碰撞），这一单因素结果更值得在 GPU 大样本条件验证。腾空进展正奖励暂不加入拟验证配置，避免同时保留两个新增运动奖励。

所选组合的真实 PD 折扣回报依次为 A 静止6.251、B 身体调节5.973、C 抬足冻结5.147、D 摆动结束6.966、E 首次完整转移7.217、F 完成原初始空间目标7.675。D/E/F 保持实际访问1/1/3，E/F 快照118/26。初次身体转移仍存在短期收益下降，较完整的落脚行为已有明确收益优势。该组合的逐步物理回报、力和命令数据保存为 `selected_ground_trace.json.gz`。GPU 诊断使用这一地面配方，仍从随机权重训练。

A 被拒绝的第53次尝试，在 Adam 执行前的实际 native minibatch KL 为4.96e-15，ratio P01/P50/P99 为0.999998/1.000000/1.000002，clip fraction为0。Actor/Critic 裁剪前梯度范数分别1.094/1.079、裁剪后均约1.0。此时原生 KL 调度看到旧策略与当前策略几乎完全相同，仍使用过大的实际 Adam LR；第一步之后才出现均值 KL 1.2265。PPO clipping 和梯度裁剪本身不保证 Adam 步长下的策略距离受控。该结果与旧 U62 的“rollout 正常、更新后崩坏”机制一致，具有直接的本机控制变量证据。

后续工程提交 `c3eac65c8686c8f7ed0125afe0fa3ca096db98ca` 补充了每个 control step 的 action/observation/reward 有限性与物理 overflow 检查，以及保守的真实腾空判定（须同时无地面和坡面有效力）。CPU 已训练权重使用这一更严格判据重新做独立32回合采样回放，所选降低 ground hold 配方仍有3次真实访问、32/32近墙激活、0碰撞；三次访问的当时坡面力均为零。此修改没有改变 Actor 观察和动作合同。此前诸组运行时的旧 ground gate 是否启用，由各自 `resolved.json` 中配置决定。

### B 组控制变量结果及工程验收

B 使用旧 MJWarp 普通 Reset 接触史、1e-4真实 LR 上限、相同初始权重。达到 U110 以后对两次历史灾难区间的鉴别目的已满足，发送正常停止信号，在 U112 安全保存。训练1329.85秒，14,680,064控制步，4480次接受 minibatch；真实 LR 最大1e-4，完整更新 KL 中位0.004366、最大0.013316，逐步 KL 均值峰值0.045525、行峰值0.071032。12,288个正常结束回合无碰撞，无真实地面访问。U62 和 U101 附近均没有旧型崩溃。20分钟无进展保护已警告。B 与 C 都在上限约束下跨越历史故障区间；原生高 LR 的 A 则在 Reset 已修复的情况下触发危险优化。结合 A 的均值 KL 分解、正常 returns 与起始权重同一性，高 LR 是本次已证实的主要触发因素。旧 Reset 接触史是独立确定的代码语义错误，在 capped LR 的 B 中没有单独造成灾难；B、C 均无地面学习，Reset 修复也不足以解决这一瓶颈。C U148 的同观测接触史反事实中，将五帧 contact bit 清零使最大物理均值命令变化0.0124rad、std最大变化0.00942rad，Critic 预测由9.125变为2.914；说明学习后的状态编码敏感于该错误。不同策略和训练阶段的作用尚不能由这一反事实精确归因。

![A/B/C 学习率、固定 Probe 峰值及前移对照](../results/go2_mani_contact_tracker/spatial_health_repair/optimizer_controls.png)

最新实际运行的专项 CPU/GPU 回归 `pytest -q tests/test_push_elevator_training_health.py tests/test_push_elevator_contact_tracker.py` 共52 passed，包含八坡跨后端初始接触、partial reset、PSPI/live 状态恢复、原生概率和实际 scheduler 请求超限、拒绝恢复、真实腾空判据排除拖脚与坡面承载、恢复日志截断等。相邻历史测试在 CPU 环境59 passed、16 skipped（GPU cases）；两次原始 smoke 和所选新地面配方的128/4096环境×5更新 short smoke 均通过。新配方4096×5完成55.45秒，40次minibatch/update，实际 LR≤1e-4，已记录20次真实地面访问。恢复 U5 继续训练时新的 swing 逻辑状态正常恢复。

![CPU 地面专项真实访问与前移曲线，虚线为会误计拖脚的旧判据](../results/go2_mani_contact_tracker/spatial_health_repair/cpu_ground_screening.png)

## 4096 环境地面专项 D

D 从相同 seed 2026 的随机权重开始，除初始 log std head bias（0.075rad）以外，Actor 的所有初始张量与 C 完全一致，Critic 初始张量也完全一致。运行源码提交 `c3eac65c8686c8f7ed0125afe0fa3ca096db98ca`，运行配置包含地面接近进展12、ground hold 0.2、真实腾空转移门槛0.02m，`final_activation` 仍为5（该值的漏洞在最终回放中确认，见后文）。未使用离线 Reset、BC、Residual RL 或旧策略权重。

完成150次接受更新，1770.85秒、19,660,800个控制步、6000次 minibatch，无拒绝、无 buffer overflow，实际 LR 最大1e-4。完整更新 probe KL 中位0.008982、最大0.020352，更新内部均值峰值0.042163、单行峰值0.756960，远低于保护限值。Mean 饱和及 log std 下限饱和均为0；log std 上限饱和比例最大约33.8%，表明部分状态仍倾向较大探索噪声，需要在后续稳定性研究中关注。物理 std 中位数范围0.05373–0.07500rad。returns 全局最小-4.559、最大24.814，Critic value 全局-4.876–25.852，normalized advantage std约1；Actor/Critic裁剪前梯度峰值22.13/129.82、裁剪后均不超过约1.0，无异常数值失稳。minibatch clip fraction 中位0.1243。吞吐中位11897控制步/s，optimize中位0.987s，PyTorch peak allocated 1.088GB、reserved 1.443GB；固定事务快照主机调用时长中位1.46ms（包含 CUDA 提交，不当作单独同步 GPU 拷贝耗时）。实际 `nvidia-smi` 观测总使用量约3–4GB，包含仿真和其他常驻显示进程。数据见 `GPU_D_ground.json`。

首次真实 ground node 在 U2 访问。末轮累计14639个真实 ground visits、2603个有限状态池条目；20°各地面节点最早在 U2–U4 形成，例 `ground_3` 首次访问 U4、首次采集 U8、累计3271次访问。near_wall 首次采集 U16，dual 首次采集 U56。最终地面、近壁、单足和双足状态确实来自当前策略物理轨迹。末10轮实际 20°正常起点占45.0%，30°预览正常起点5.0%；20°近壁池占9.14%、双足池12.70%，没有出现长回合训练资源独占。双足池虽满128条但稳定成功始终零，近期 advance 也是0；PSPI 已能提供困难状态访问机会，当前策略尚未具备保持这些状态的能力。

### 分阶段真实任务指标

| 20°正常站立起点 | 结束回合 | 最终目标激活 | 首前足承载 | 双前足承载 | 连续2秒 / 5秒 | 违规碰撞 |
|---|---:|---:|---:|---:|---:|---:|
| U1–50 | 11093 | 6287 | 0 | 0 | 0 / 0 | 11093 |
| U51–100 | 5121 | 4498 | 1571 | 924 | 0 / 0 | 1625 |
| U101–150 | 10283 | 10283 | 10269 | 6233 | 0 / 0 | 10141 |
| 最后10个更新 | 1754 | 1754 | 1754 | 1473 | 0 / 0 | 1754 |
| 全部 | 26497 | 21068 | 11840 | 7157 | 0 / 0 | 22859 |

30°预览正常起点2893个完整结束回合，第一次前足1225、双前足473、连续2/5秒0。仍处在正式20°课程，三次64回合确定性晋级评估的真实成功均0/64；U150最终接触平均误差恶化至8.027m。因此没有满足晋级要求。各组 episode 开始来源及真实 sample share 独立记录，累计首前足/双前足数据不可直接解释为正常起点稳定成功。

### 真实闭环行为与新的失败机制

U17 采样策略在32个独立 MuJoCo 正常回合中真实 ground visits 9/32，全部碰撞。通过最后一步命令和真实 pre-action state 重积分，碰撞均为 `robot/Head_upper_collision + terrain`；接触点接近水平地面 z=0，典型根高0.197–0.205m、鼻部朝下 pitch 30.2–31.9°。这表明早期学会的前进动作存在明显低头冲撞，属于地面上真实机器人碰撞，非雷达代理误触或坡面接触误报。U27确定性策略32/32发生>2cm抬足，腾空前移中位累计6.59cm，虽未通过完整节点位置/承载匹配，已出现真实自主摆腿。U43采样32/32达到近壁、4个真实访问、0碰撞，确定性策略仍主要小幅前倾。U77采样15/32真实访问、2个首次前足承载、4个碰撞；同一 Actor 均值不变，将 std 固定回0.04rad时变为0/32真实访问，前移中位0.261m，明显依赖探索。U117确定性策略32/32首次及双前足短暂承载，真实 ground visit 1/32，腾空前移累计中位5.42m（存在严重横向跑离）；全部最终碰撞。后期已经形成可从均值输出发生的运动，方向与停止行为仍明显不合理。

最终 U150 两后端真实独立回放，使用相同 Actor、32个正常起点与相同名义距离分布：

| 后端/策略 | 首前足 | 双前足 | 真实地面访问回合 | 稳定2/5秒 | 碰撞 | 前移峰值中位 | 横向位移峰值中位 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MuJoCo mean | 32/32 | 0/32 | 2/32 | 0 / 0 | 32/32 | 1.754m | 8.021m |
| MuJoCo sampled | 32/32 | 19/32 | 8/32 | 0 / 0 | 32/32 | 1.366m | 6.786m |
| MJWarp mean | 32/32 | 0/32 | 2/32 | 0 / 0 | 32/32 | 1.784m | 8.022m |
| MJWarp sampled | 32/32 | 18/32 | 8/32 | 0 / 0 | 32/32 | 1.298m | 6.215m |

四组皆32/32真实近壁激活，且全数在之后横向偏离目标0.5m以上。激活时 x 约-0.416至-0.386m、横向目标中心偏差最大0.121m，所以观察到的激活本身发生在合理近壁区域，而主要逃逸发生在切换后的策略动作。两种后端确定性结果高度相近，说明该现象具有物理行为/奖励原因，不能仅归因于 MuJoCo 接触滑移。MuJoCo最终碰撞重积分显示，mean 组24次 `FL_calf_collision + RL_foot_collision`、6次 `RL_calflower1_collision + terrain`，另有2次前后腿自碰；sampled 组以小腿触地及前后足自碰为主，另有4次头部触地。实际视频为 `GPU_D_final_mean.mp4` 与 `GPU_D_final_sampled.mp4`，保留原来的所有违规碰撞体。

PSPI `ground_3` 独立 MJWarp 回放 mean/sample 均32/32首前足，双足分别0/15，最终均32/32碰撞；`dual` 起点 mean/sample 真实双足分别29/23，连续1、2、5秒均0，最终均32/32碰撞。状态池为策略提供了实际可访问构型，恢复语义正确并不能替代策略学习稳定支撑。

## 已证实的剩余奖励漏洞及最小修正

D 最终 MuJoCo mean/sample 的完整折扣回报中位8.485/8.743，均高于同一地面配方静止约6.251的物理对照。正常接近产生地面 progress 奖励（中位3.810/3.901），随后仅因空间指令切换获得即时 `final_activation` 奖金（折扣中位4.150/4.355）。真正成功奖金为0，稳定奖励为0；横向离开0.5m以后 Hold 仍贡献折扣中位约0.600/0.612，随后发生违规碰撞，安全扣分的折扣中位仅约-0.978/-1.072。逐帧 reward 组件和的误差低于2e-5。由此可以确认，现有任务对“接近、激活、短暂触坡、随后离开并碰撞”的完整回报排序仍存在问题。无需假设纯粹因果来自唯一 reward 项，已观察到5.0激活奖金是可直接孤立测量的大额奖励。对固定失败轨迹仅移去该奖金，完整折扣回报中位降为4.386/4.600，低于静止6.251；先前 E/F 的真实地面转移奖励与这一事件无关。当前默认将 `final_activation` 权重改为0，保留真实命令切换、地面接近、接触位置/承载、稳定、成功、安全及 PSPI 规则。该最小修正还需在新的完整训练中验证能否减少横向退出和碰撞。D 的150次训练实际使用旧值5，不能用其结果宣称最终配置已解决保持问题。

## 核心修改、复现命令和验收

代码提交 `6f8d4510d1b7c6f0415e05c71318c52dda867cb4` 固化了真实地面探索的默认配置与激活奖金修正。D 先前实际训练配置由 `GPU_D_ground.json` 的 `run_config` 保存，最后修正的单因素 GPU 诊断使用此代码提交。三次工程提交都在 `feat/push-elevator`，没有创建额外开发分支。

| 文件与函数（上述代码提交） | 原始问题 | 修改与验证 |
|---|---|---|
| `src/supermimic/push_elevator/contact_tracker/health.py:14` `cap_learning_rate`; `:37` `guarded_update` | 原生每批KL调 LR 可接受大 Adam step，整轮后 probe 只记录 | 逐步 LR 上限、固定状态 KL 分解、有限性/预测/梯度保护、模型及Adam整轮事务回滚；native 请求限幅与有限灾难注入回归、实际 A 拦截 |
| `contact_tracker/ppo.py:211` `update`; `:505` `train` | PPO 健康指标不充分、旧崩坏可持续采样 | rollout 完整概率、GAE、真实std和关节统计、步级有限性/overflow、实际 minibatch 覆盖、独立健康停止及拒绝不晋级；CPU/GPU smoke与A/B/C/D实测 |
| `contact_tracker/task.py:627` `refresh_contacts_on_reset`; `reset/write_snapshot` | MJWarp 未求解传感器零被写成无接触历史 | 普通 Reset 几何 contact bit、真实力初始化为0；恢复 PSPI/live 快照原值、保持其他行不变；八坡双后端、5帧/首动作及 selected-row 回归 |
| `contact_tracker/task.py:372` `track_ground_transfer`; `:389` `advance_sequence` | 旧门槛可将机身前倾或拖脚计为真落脚 | 真实地面及坡面卸载、腾空前移、重新承载，保留原位置及安全判据；真实PD首步回放、注入反例、CPU/GPU中间swing状态恢复 |
| `contact_tracker/task.py:697` `fallen`; `:966` `climbing_metrics` | 地面探索、奖励及真回合年龄缺少针对性统计 | 地面接近与Hold、可独立实验的腾空目标进展、真实访问/采集各门槛、奖励分量和结束回合年龄；全折扣回报比较及D真实物理训练 |
| `contact_tracker/pspi.py:139` `capture` | 不能独立统计实际捕获 | 返回被真实写入的行掩码，保留池数据合同；实际节点及分配统计 |
| `src/supermimic/push_elevator/ppo_climbing.py:349` `rewind_metrics`; `:513` `train_in_directory` | 恢复点可能保留较新的指标，异常更新计数及保存不明确 | 归档截断或比checkpoint新的记录；保存accepted、attempted计数与拒绝信息，保留旧策略post-rollout物理状态；实际回滚/续训及残缺记录回归 |
| `src/supermimic/push_elevator/unilab/env.py::make_env` | 已有本地容量修复未完全提交 | 保留64 contact、256 constraint容量配置，实际训练无overflow |
| `configs/push_elevator/ppo_contact_tracker.yaml` | 上限缺失、初始探索过窄及鼓励静止、激活事件过大 | LR≤1e-4，普通几何Reset，真实腾空门槛0.02m，初始物理std0.075，地面Hold0.2、接近进展12，激活即时奖金0；原稳定与成功标准保留 |
| `scripts/audit_go2_first_step.py`、`scripts/audit_go2_spatial_run.py`、`scripts/play_go2_contact_tracker.sh` | 缺少起点、闭环碰撞与真实奖励对照 | 八坡起点、规则PD与RL同控制权限对拍、网络/Reset/控制变量/回放诊断，保留既有本地play脚本 |

### 测试与运行命令

本轮最终默认配置专项 CPU/GPU 实测54 passed（含真实原生PPO有限异常注入和 GPU 回滚/恢复、物理溢出即时停止的定向回归）。最终 CPU-only 专项为41 passed、13 skipped（CUDA cases）；相邻历史测试最终 CPU 59 passed、16 skipped；开启 CUDA 后75 passed。GPU 128与4096五步短测、A/B/C 受控工程验证、D 150次短训和最终单因素诊断都使用实际仿真。未开启新的多小时正式训练。

```bash
cd /home/yifeiy/ws_supermimic_push_elevator
conda activate go2_unilab
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pytest -q tests/test_push_elevator_training_health.py tests/test_push_elevator_contact_tracker.py
pytest -q tests/test_push_elevator_{contact_planning,configuration,ppo_climbing,dual_head_ppo,historical_loco,independent_mani,unilab}.py
```

只做新的短程研究时，建议使用当前默认配置，从随机权重启动，保持标准课程晋级和健康停止条件。当前尚没有证据支持开启长程正式训练。

```bash
python -m supermimic.push_elevator.contact_tracker.cli train \
  --backend mjwarp --envs 4096 --minutes 30 --updates 150 \
  --checkpoint-interval-minutes 2 --log-dir logs/go2_spatial_next_pilot
```

恢复同一次训练需要原始reward、PPO、地形数据及环境数量一致；若改变配置应重新建诊断运行，已有健康checkpoint的物理/优化器合同不能被静默覆盖。

```bash
python -m supermimic.push_elevator.contact_tracker.cli train \
  --backend mjwarp --envs 4096 --updates 50 \
  --resume logs/go2_spatial_next_pilot/checkpoint.pt \
  --checkpoint-interval-minutes 2 --log-dir logs/go2_spatial_next_pilot
```

D 的实际权重用于展示已学到的运动及本轮发现的失败行为，不能当作已通过搭墙验收的控制器。

```bash
python -m supermimic.push_elevator.contact_tracker.cli evaluate \
  logs/go2_spatial_ground_pilot/checkpoint_000150.pt --slope 20 \
  --backend mjwarp --envs 32
python -m supermimic.push_elevator.contact_tracker.cli evaluate \
  logs/go2_spatial_ground_pilot/checkpoint_000150.pt --slope 20 \
  --backend mujoco --envs 32 --sampled
python -m supermimic.push_elevator.contact_tracker.cli view \
  logs/go2_spatial_ground_pilot/checkpoint_000150.pt --slope 20
python -m supermimic.push_elevator.contact_tracker.cli view \
  logs/go2_spatial_ground_pilot/checkpoint_000150.pt --slope 20 --sampled
```

D150 的PSPI双前足起点适用于保持失败对照（该 level 有真实池条目）。

```bash
python -m supermimic.push_elevator.contact_tracker.cli view \
  logs/go2_spatial_ground_pilot/checkpoint_000150.pt --slope 20 --node dual
```

从保留的结构化结果提取原实验配置以复现物理奖励对拍（例如 C 基线；D、CPU 各组同理）。

```bash
python - <<'PY'
import json, yaml
from pathlib import Path
r = json.loads(Path('results/go2_mani_contact_tracker/spatial_health_repair/GPU_C.json').read_text())
Path('/tmp/go2_original_guarded.yaml').write_text(yaml.safe_dump(r['run_config'], sort_keys=False))
PY
python scripts/audit_go2_first_step.py --config /tmp/go2_original_guarded.yaml \
  --output /tmp/go2_first_step_again.json.gz
python scripts/audit_go2_spatial_run.py logs/go2_spatial_ground_pilot --guarded \
  --output /tmp/go2_ground_summary.json
```

完整训练日志与checkpoint均留在各自 `logs/go2_spatial_*` 原始目录，Git 仅提交聚合数据、必要回放视频及诊断代码。旧空间 checkpoint 保存原配置，可继续用于历史评估；旧最终目标 U999 的网络合同不同，使用历史提交 `e0be01b` 复现。

### 激活奖金清零的单因素验证 E

CPU 32环境150更新，仅改变所选地面配方的 `final_activation` 5→0，记录59次真实访问、753个有效池条目，且采样回放32/32无碰撞；独立前移中位0.239m、6/32近壁激活、0真实节点访问，均值前移中位0.056m。较有奖金的CPU 对照（94次训练访问、最终采样32/32激活）探索减弱，说明即时奖金确实提供了接近动机，不能将移去奖金等同于已经学会更好的运动。

最终默认配置在4096环境从随机权重运行30次更新并正常结束，共3,932,160控制步、325.62秒、1200次接受minibatch、实际LR≤1e-4、固定 Probe KL 均值内部峰值0.03834，无overflow或拒绝。真实地面访问4827、池1846、20°正常起点单轮平均前移0.142m。作为对照，D同前30次为5219个真实访问、池1833、前移0.147m，二者相近；E的训练早期仍有头部碰撞，且两个组均未得到首前足坡面承载。原有真实地面探索链路保留。

E U30 的实际32回合独立回放如下（本轮最后一项训练，后续无正式训练）。

| 后端/策略 | 真实地面访问回合 | 近壁激活 | 首前足/双前足 | 违规碰撞 | 前移中位 | 横移中位 |
|---|---:|---:|---:|---:|---:|---:|
| MuJoCo mean | 0/32 | 0/32 | 0 / 0 | 0/32 | 0.062m | 0.0005m |
| MuJoCo sampled | 14/32 | 27/32 | 0 / 0 | 0/32 | 0.404m | 0.042m |
| MJWarp mean | 0/32 | 0/32 | 0 / 0 | 0/32 | 0.062m | 0.0005m |
| MJWarp sampled | 15/32 | 28/32 | 0 / 0 | 0/32 | 0.397m | 0.038m |

D U27 的采样回放10/32真实访问、32/32头部碰撞，E U30 两后端采样均0碰撞且访问率更高。这是接近相同早期更新区间的物理对照，说明所选默认配方保留真实探索并在本次早期独立评估避免了明显的碰撞与逃逸。不能由不同更新点的表现断定单项奖金修复已解决后期逃逸，E 未完成150次对照，也未学会确定性地面步态或稳定搭墙。用户要求的短程物理验证边界在此结束。最终 E 权重仅作为新的地面探索诊断模型，D 权重用于展示训练后接近、瞬时搭墙及横向逃逸。

![D/E地面探索与接触进展](../results/go2_mani_contact_tracker/spatial_health_repair/ground_training_progress.png)

![D U150确定性真实回放连续画面，先到坡面后明显横向退出任务区域](../results/go2_mani_contact_tracker/spatial_health_repair/GPU_D_final_mean_storyboard.png)

### 验收结论及八项问题回答

1. **U62灾难性PPO更新是否避免。** 是。C 148、B 112与D 150的实际健康更新均跨过两次历史故障点，A实际触发危险更新时在同一次Adam step后拒绝并恢复，未采集坏策略的新rollout。E 30次短测保留全部保护。Level 1 工程正确性和 Level 2 优化健康按本次实测通过。
2. **过高学习率的因果贡献。** A/B/C与历史初始权重相同，A在Reset已修复时仍以原生高LR出现大幅均值KL，B保留旧Reset时在上限下保持健康。原生逐minibatch的LR膨胀是已确认的主要优化触发机制。历史 U62 的方差项精确值不可重建，不能将历史百万KL的全部来源都归给某一头。
3. **Reset Bug 的影响。** 两后端接触观测语义确实错误，已实际修复。学习后 C 策略的价值预测显著受该bit变化影响，需保留修复。B/C同样静止且健康，表明单独修复Reset不足以产生地面行为，也没有证据证明它在固定上限下必然导致原型崩溃。
4. **为何旧策略原地不动。** 同一起点下，0.04rad探索产生的有效腾空很少；旧固定世界足印给出多个同时转移的初始目标，Ground Hold在卸载时立即丢失，初期运动信号弱且完成节点事件稀少。单足简化又可能因立刻切换较难目标而使成功后累计回报降低。过去三项单因素修复均未打破零探索。实际高探索与方向性接近奖励协同，并减弱地面Hold，才出现大量真实转移。
5. **第一组接触目标。** 所有520个起点固定基座IK可达且动作裕量有效，真实PD第一组落脚验证通过。名义起点G3包含三足已变化的位置，随机距离产生显著目标偏差，且旧自主动态接近策略难匹配后续固定足印。几何可达与容易学习不同，现有序列仍具有需要后续研究的动态覆盖缺口。
6. **Ground Hold是否抑制摆腿。** 已通过实际卸载/摆动轨迹的完整奖励证实短期损失。降低地面Hold单独不能启动探索，于更大初始std和方向进展条件下促进有效访问与物理回放，搭墙Hold及真实承载判据保持原权重/阈值。
7. **修复后是否学会真实地面接触转移。** 有。D多次真实物理轨迹及独立采样/确定性回放都存在卸载、腾空、重新承载的证据，PSPI从零开始真实积累，E新配方早期仍能独立完成真实节点访问。Level 3 的地面探索与首次转移证据成立；自然可靠的确定性接近、在目标区域内维持双足搭墙的训练未完成，不能宣称稳健任务成功。D末轮确定性策略能发生真实移动与首前足承载，但严重横向逃逸。E30最终确定性仍主要小幅身体移动。
8. **是否具备长程课程训练条件。** 目前不具备。课程U50/U100/U150确定性验收均0，所有已记录稳定1/2/5秒均零。去掉即时激活奖金已改善失败完整回报排序，在短程早期物理对照中保留真实探索并消除该阶段独立采样碰撞，仍需专门验证更晚的接近与搭墙。优先围绕最终目标区域的有效承载及停止行为做单因素研究，尤其是已观测到的横向退出仍可继续获得rear ground Hold。具体因果需要在同一策略/真实轨迹上验证目标区域内外的保持回报并进行有限闭环对照，暂不增加墙面课程难度、网络复杂度或直接延长到多小时训练。

最终默认配置的安全验证：GPU实际注入回滚回归的事务快照主机耗时约1.93ms、回滚主机耗时0.63ms（8环境测试，异步GPU提交计时）。A真实拒绝更新的整轮优化/回滚路径耗时0.029s，前置rollout 10.238s。无须为正常训练增加频繁大checkpoint保存。最后 GPU E 的代表采样回放见 `GPU_E_final_sampled.mp4`，用于查看仍处于早期接近学习的策略。

```bash
python -m supermimic.push_elevator.contact_tracker.cli view \
  logs/go2_spatial_ground_no_activation/checkpoint_000030.pt --slope 20 --sampled
```

全部诊断训练已结束，最终默认配置仅经 E 的30次真实更新验证。本次没有再启动正式长程训练。

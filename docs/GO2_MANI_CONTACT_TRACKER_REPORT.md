# Go2 Mani Contact Tracker

2026-12-15，`feat/push-elevator`。90° 垂直墙的独立 Mani PPO 完成了 CPU 短测、接管诊断、4096 环境 GPU 短测和 6 小时正式训练。最终 Update 1877 学到了地面接近阶段的部分足端转移，完整自主搭墙和 2 秒稳定双足支撑仍未达成。实现提交为 `27d2b809`，GPU 重置修复为 `6fcb407`，本次训练使用的定时保存代码记录于 `c79b42b`。[上轮统一 Tracker 报告](GO2_UNIFIED_CONTACT_TRACKER_V1.md) · [90° 接触计划](GO2_CONTACT_PLANNING_V1.md)

## 接触指令和策略合同

- FL-first 和 FR-first 各沿用 23 个足端接触事件及最终 Hold。原计划首段只有机身姿态变化，进入 Mani 序列时直接使用其正常站立足印。末两段保留为 PPO 候选目标。单步选取队首未完成的事件。使用 MuJoCo 机器人子树质心和实际航向计算前向 0.45 m 的局部范围。超出该范围且有足够位移的地面目标可在原接触边上先完成一个同足、同表面的落点，随后继续原目标。后足点和墙点保留对应几何。下发后世界系目标固定。
- 指定足在正确表面距目标 ≤0.08 m 且连续有效接触 5 步后完成。墙面有效承载需 ≥2.5 N。目标组包含多足时，每只指定脚独立累计接触，全部完成才更新；已完成的脚进入支撑奖励。回合上限 40 s，目标过了名义时间仍有效。最终保持另需双前足壁面承载、双后足地面支撑、四脚目标误差 ≤0.08 m、持续无违规碰撞、滑速 <0.08 m/s、机身线速 <0.10 m/s、角速度 <0.45 rad/s。连续 5 s 完成任务，另统计 2 s。
- Actor 输入 277D，含五帧 210D 本体历史、64D 世界系接触指令转换到机身系后的观测和 3D 机身系线速度。64D 依次是下一点位置/法向各 12D，名义剩余时间、有效位、实测接触、期望接触各 4D，当前锚点位置/法向各 12D。下一点有效性独立于当前承载要求。法向仅旋转，剩余时间截在 [0,1]。Critic 为 301D，多出 24D 地面和墙面逐足力观测。两网络分别随机初始化，Actor 沿用 2048/1024/512/256 SiLU 和 tanh 均值。
- 关节动作是 `clip(q_default + 1.30 * action, q_min, q_max)`，限位沿用原 0.03 rad 安全裕量。使用原位置 PD 增益和执行器限矩。PPO 保留原始 Gaussian 采样与 log probability，环境执行时裁剪关节目标，历史记录实际执行目标对应的残差。每关节物理探索标准差初值 0.05 rad，范围 0.02–0.055 rad，经动作尺度换算后用于采样。正式训练由零开始，整个回合使用同一个 Actor。[训练配置](../configs/push_elevator/ppo_contact_tracker.yaml)

## 数据与 RSI

|起点|训练配比|有效快照|
|---|---:|---:|
|正常站立，FL/FR 首足各半|50%|2|
|临墙有效过渡 RSI|10%|87（FL 48，FR 39）|
|单前足有效承载 RSI|10%|24（FL 13，FR 11）|
|双前足稳定保持 RSI|30%|73|

过渡和单足 RSI 复用 FL 物理记录，并按归档参数单次重跑同一 FR 执行。重跑复现了前 22 段及第二只前足转移时的碰撞终止。各类 RSI 保留真实 qpos、qvel、五帧历史、上一位置目标、接触进度和物理支撑点；接管后物理接触每步由仿真重测。过渡快照要求后续 5 步纯位置 PD 验证通过，双足快照来自已有的 5 s 验证库，保留规划和实测支撑点。

将前馈与参考速度合并回已执行的等效位置目标。FL/FR 两条无碰撞轨迹最大残差为 1.141/1.207 rad，双足保持的历史目标最大残差 1.056 rad，选择统一的 1.30 rad。两条执行中分别有 19/25 个等效目标越过现有安全命令限位，含这些命令的 RSI 片段被滤除。纯 PD 对照与 PPO 共用同一动作解码。[数据和量程统计](../results/go2_mani_contact_tracker/data_summary.json)

## 奖励和对拍

Detach 对待转移足使用 (1-c_mathrm{old})，一旦有效到达新点便停止发放；Reach 持续使用 (exp(-d/0.20))。Hold 对支撑足使用 (c_mathrm{surface}(1+exp(-d/0.12)))，接对表面即有奖励。距离按球足半径沿目标法向换算到表面锚点。主动足与支撑足分别按角色取平均，以免多只支撑足稀释单足转移奖励。[参考论文](https://arxiv.org/html/2510.03599)

|奖励项|权重|
|---|---:|
|Detach / Reach / Hold|1.0 / 2.0 / 1.0|
|一次有效落脚 / 完整成功|0.6 / 5.0|
|物理关节目标变化 / 功率 / 软限位 / 滑移|−0.35 / −0.003 / −2.0 / −0.5|
|违规碰撞或跌倒 / 全回合超时|−3.0 / −2.0|

稠密项乘 0.02 s，落脚、成功和终止奖惩按事件步发放。使用真实物理记录的地面转移和首次触壁，分别与相同时长、固定转移前姿态和接触、运动功率为零的静止对照比较。地面转移累计奖励为 **5.626 vs 4.109**，首足触壁为 **5.464 vs 3.694**。两段真实转移均触发一次落脚奖励，静止对照均未完成。[奖励对拍与接管记录](../results/go2_mani_contact_tracker/diagnostics.json)

## 短测结果

- CPU MuJoCo 的 32 环境跑完 3 次 PPO 更新，之后从 Update 3 恢复到 Update 4。前三轮各接受 5 个 minibatch，最大尝试 KL 0.01265，最大 clip fraction 4.22%，无提前停止、回滚、溢出或关节目标裁剪。Actor 五层和 Critic 四层均发生参数更新。相关回归 63 项通过、9 项跳过。[CPU 短测和恢复](../results/go2_mani_contact_tracker/preflight/validation.json)
- 同一批 16 个双足 RSI 回合，执行保存目标的首步误差上限 (1.2\times10^{-7}) rad，16/16 首步维持四足支撑且持续稳定 5 s。随机 Actor 首步目标 MAE 为 0.338 rad，16/16 失去双前足同时承载，0/16 稳定保持 5 s。保存的命令可接管，随机初始化仍需靠 PPO 学会维持搭墙。[接管对照](../results/go2_mani_contact_tracker/diagnostics.json)
- CPU Update 3 闭环每种动作、每类起点各 4 回合。正常站立的确定性与采样动作均为 0/4 首足承载、0/4 自主搭墙，均在地面接近阶段超时。单足 RSI 两种动作均有 4/4 曾记录单足承载，随后均碰撞，双足承载均 0/4。双足保持 RSI 的 2 s 和 5 s 成功率均为 0/4。[完整闭环指标](../results/go2_mani_contact_tracker/preflight/checkpoint_evaluation.json) · [短测训练摘要](../results/go2_mani_contact_tracker/preflight/training_summary.json)

CPU Update 3 的三段回放由真实策略驱动 MuJoCo。正常站立视频取前 6 s，单足与双足 RSI 视频保留至碰撞终止。[正常站立](../results/go2_mani_contact_tracker/preflight/videos/autonomous.mp4) · [单足 RSI](../results/go2_mani_contact_tracker/preflight/videos/single_front_rsi.mp4) · [双足 RSI](../results/go2_mani_contact_tracker/preflight/videos/hold_rsi.mp4)

### 4096 环境 GPU 短测

首次运行在重置时失败。原执行器写入接口将 CUDA 行索引交给 NumPy。修复后按正常 PD 路径的执行器顺序排列关节目标，并在仿真设备上写入指定重置行。本次验证覆盖初始重置及 4,073 个 RSI 回合结束后的重置。

RTX 4070 SUPER 使用 MJWarp 完成 3 次更新，累计更新用时 37.24 s。每轮均接受 160/160 个 minibatch，最高尝试 KL 为 0.00610，无 KL 提前停止、回滚或接触缓冲区溢出。吞吐为 10,394–10,684 控制步样本/s，PyTorch 峰值分配约 0.50 GiB。Actor 五层和 Critic 四层都发生参数更新。Update 0、Update 3 和最后 checkpoint 均可读取。此次只验证训练链路。[GPU 短测逐轮记录](../results/go2_mani_contact_tracker/preflight/gpu_smoke.json)

```bash
conda activate go2_unilab
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
python -m supermimic.push_elevator.contact_tracker.cli train \
  --backend mjwarp --envs 4096 --updates 3 \
  --log-dir "$(mktemp -d logs/go2_mani_contact_tracker_gpu_smoke.XXXXXX)"
```

## 6 小时正式训练

4096 个 MJWarp 环境从随机权重训练，累计 **6 小时 6.34 秒、1,877 次 PPO 更新、246,022,144 个控制步样本**。Update 0 和每 30 分钟的 12 个 checkpoint 均保留，360 分钟节点与最后权重相同。1,138 轮接受全部 160 个 minibatch，739 轮触发 KL 提前停止，提前停止轮次接受的 minibatch 数中位数为 12。全程无硬回滚或接触缓冲区溢出。尝试 KL 的中位数为 0.0170，最大值 0.0374。吞吐中位数为 10,963 样本/s。最终平均物理探索标准差为 0.0390 rad。[运行配置、分段统计和 PPO 指标](../results/go2_mani_contact_tracker/training_6h/training_progress.json)

|训练起点|已结束回合|曾有前足壁面承载|曾有双前足壁面、双后足地面承载|稳定 2 s / 5 s|违规碰撞|超时|
|---|---:|---:|---:|---:|---:|---:|
|正常站立|121,413|273|0|0 / 0|15,444|105,954|
|近墙过渡 RSI|24,756|5,433|0|0 / 0|21,990|2,762|
|单前足承载 RSI|24,777|14,653|524|0 / 0|20,993|3,751|
|双前足保持 RSI|75,223|57,893|10|0 / 0|75,223|0|

正常起点有 59,497 个回合（49.0%）完成地面接近阶段。这一比例在 180–210 分钟达到 8,735/9,396（93.0%），最后半小时为 5,409/10,787（50.1%）。全程无正常起点回合完成近墙地面调整。训练中记录到的 273 次单前足承载为真实受力，其中没有一次推动序列进入首次墙面指令完成后的阶段。RSI 的承载计数允许延续起点带入的接触。单足 RSI 中有 524 个回合出现瞬时四足支撑，仍无回合完成第二前足目标。双足保持 RSI 全部因违规碰撞结束，均检出小腿碰撞。[分阶段训练汇总](../results/go2_mani_contact_tracker/training_6h/training_summary.json)

### 闭环评估

CPU MuJoCo 使用种子 2027，在 Update 0 和每小时 checkpoint 上执行两种动作与四类起点，共完成 1,088 个首回合。前六个 checkpoint 每条件 16 回合，最终 checkpoint 每条件 32 回合，另对最终正常起点做横向偏移绝对值至多 4 cm 的评估。名义正常起点的确定性回放复用 FL-first、FR-first 两个固定初态。下表每格按确定性 / 采样排列，名义条件每种动作的分母都是 32。[全部 CPU 评估](../results/go2_mani_contact_tracker/training_6h/evaluation_mujoco.json)

|Update 1877 起点|完成地面接近|曾有前足壁面承载|曾有双前足壁面、双后足地面承载|稳定 2 s / 5 s|碰撞|
|---|---:|---:|---:|---:|---:|
|正常站立|21 / 9|0 / 0|0 / 0|均 0|0 / 5|
|近墙过渡 RSI|—|23 / 22|0 / 0|均 0|25 / 29|
|单前足承载 RSI|—|32 / 32|0 / 0|均 0|30 / 23|
|双前足保持 RSI|—|30 / 31|0 / 0|均 0|32 / 32|

地面接近在 Update 0 为 0/16，180 分钟的采样策略为 13/16，最终采样策略为 9/32。最终确定性策略的 21 个 FL-first 回合全部在源计划索引 17 的 RR 目标超时。11 个 FR-first 回合全部在索引 9 的 FR 地面目标超时。横向偏移后的确定性和采样策略各有 21/32 和 10/32 走完接近阶段，自主搭墙仍均为 0/32。近墙过渡 RSI 的两种动作各有 10/32 完成地面调整，但首次触墙指令均未完成。[正常起点终止位置](../results/go2_mani_contact_tracker/training_6h/approach_terminal.json)

最终权重在训练所用的 MJWarp 上另做名义正常起点复测。确定性动作有 34/64 完成地面接近，采样动作有 15/64，两种动作的近墙调整完成与自主搭墙均为 0/64。确定性回合全部超时，采样回合 54/64 超时、10/64 违规碰撞。[MJWarp 正常起点复测](../results/go2_mani_contact_tracker/training_6h/evaluation_mjwarp.json)

### 同状态位置 PD 对照

在同一批 16 个双足 RSI 起点上，保存的纯位置 PD 目标使 16/16 首步维持四足支撑并稳定 5 秒。最终 Actor 首步目标相对保存值的平均绝对误差为 **0.398 rad**。它的首步四足支撑与 5 秒保持均为 0/16。[接管对照](../results/go2_mani_contact_tracker/training_6h/hold_takeover.json)

最终权重的确定性 MuJoCo 回放覆盖两条正常起点路线和三类 RSI。FL-first 到达墙前调整后超时，FR-first 在地面接近阶段超时。单足与双足支撑回放均因小腿碰撞结束。[FL-first](../results/go2_mani_contact_tracker/training_6h/videos/autonomous_fl.mp4) · [FR-first](../results/go2_mani_contact_tracker/training_6h/videos/autonomous.mp4) · [近墙过渡 RSI](../results/go2_mani_contact_tracker/training_6h/videos/transition_rsi.mp4) · [单足 RSI](../results/go2_mani_contact_tracker/training_6h/videos/single_front_rsi.mp4) · [双足 RSI](../results/go2_mani_contact_tracker/training_6h/videos/hold_rsi.mp4)

## 正式训练与评估命令

正式训练使用 4096 环境、32 步 rollout、5 epochs、4096 minibatch、初始学习率 1e-4、自适应 KL 目标 0.01。保留 0.02 KL 提前停止、0.05 KL 硬回滚，γ=0.99、GAE λ=0.95、clip=0.2、最大梯度范数 1.0。物理步长为 0.002 s，控制周期为 0.02 s。此运行在 Update 0、每 30 分钟及结束时保存。日志按起点记录接触、保持、实际阶段完成、目标误差、碰撞、跌倒、超时和 PPO 指标。

在 GPU 空闲后，从仓库根目录运行。检查点及训练原始日志保存在本地。重跑训练时使用一个新的日志目录。

```bash
conda activate go2_unilab
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cli=supermimic.push_elevator.contact_tracker.cli
run=logs/go2_mani_contact_tracker_6h
train_args=(--backend mjwarp --envs 4096 --minutes 360 --checkpoint-interval-minutes 30)

# Train，用新目录重跑 6 小时
python -m "$cli" train "${train_args[@]}" --log-dir "${run}_rerun"

# Resume，在中断后继续原有 6 小时预算
python -m "$cli" train "${train_args[@]}" --log-dir "$run" --resume "$run/checkpoint.pt"

# Evaluate，分别评估两种动作及四类起点
python -m "$cli" evaluate-run "$run" --envs 32 --skip-video --output "$run/evaluation/recheck"

# Play，mode 可换成 transition_rsi、single_front_rsi 或 hold_rsi
python -m "$cli" view "$run/checkpoint.pt" --mode autonomous
```

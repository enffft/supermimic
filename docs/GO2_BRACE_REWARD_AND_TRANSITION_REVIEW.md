# Go2 近墙奖励与搭墙过渡构型复盘

从 Mani RSI Update 658 出发，分析近墙速度跟踪和逐脚奖励，另用原 UniLab MuJoCo 场景检验规则式过渡。[上轮复盘](GO2_MANI_BRACE_APPROACH60_REVIEW.md)

- 60° 的同轨迹对照里，前脚更接近目标的探索从 11/40 条胜过确定性回放，提升到组合 E 的 35/40。单独改独立足端仅为 12/40，单独降低跟踪为 23/40。90° 的五组结果都是 5/13。
- 15°、30°、40° 两侧分别找到可以单前脚贴墙承载、其余三脚留地的构型。60° 的 FL-first 同样达到 2.30 秒。90° 找到双前脚保持构型，当前单前脚构型搜索没有找到有效解。
- 这些保持试验依赖通过原 PD 控制器施加的固定关节目标偏置。使用初始关节角直接作为目标时，18 个候选释放测试均未出现合格保持帧。由坡脚开始的 10 条连续规则轨迹全部在形成第一只有效支撑前终止。保持和连续过渡的证据均来自脚本试验。

## 1. 奖励实现

### P0 近墙速度跟踪

令 d 为机身距坡脚的有符号水平距离，沿现有进近方向投影。取 t = clamp((d−0.42)/0.08, 0, 1)，对已有 Mani 线速度和偏航跟踪同时乘以

```text
m(d) = m_near + (1 - m_near) * t² * (3 - 2t)
```

远于 0.50 m 时保持原权重，近于 0.42 m 时使用 m_near。可用 `--near-tracking-scale` 配成 0.15、0.25、0.5、0 或 1。历史 checkpoint 缺字段时按 1 处理。短训选 0.25 以和离线对照一致。奖励仍在原有头部降速和区内承载制动之后计算，guidance 与碰撞终止按原来的条件运行。机身接近权重为 60，附带记录其带符号均值，30、15 留作后续对照。[实现](../src/supermimic/push_elevator/mani_rsi.py)

### P1 逐脚历史最佳进步

令 rᵢ=exp(−eᵢ/σ)，eᵢ 是第 i 只脚的足底近似点到其有限支撑区域的距离。σ 默认 0.32 m。每脚的历史最佳值 bᵢ 在 reset 时按实际足端距离计算。有效步的奖励为

```text
progress = w / 2 * [max(0, r_FL - b_FL) + max(0, r_FR - b_FR)]
b_i = max(b_i, r_i)
```

仅有效步更新历史值，碰撞或其他违规时无增量。左右对称，回退后回到旧位置无重复收益。w=10 时，每脚至多贡献 5 个奖励单位乘其可改善范围。旧版取较远脚距离计算一个历史最佳值，默认 w=5。用 `--progress-mode`、`--progress-weight` 和 `--reach-sigma` 选择。另有 `--reach-mode independent-mean` 用于稠密 `wall/reach` 的距离部分，姿态乘数仍使用较远脚，所有 A–E 组的稠密项保持旧设置。[代码](../src/supermimic/push_elevator/wall_brace.py)

|原辅助项|单前脚阶段的反馈|
|---|---|
|climb/region|两脚的距离核取平均，某只脚单独接近会增加分数。误差大时指数衰减很快。|
|climb/feet_air|须先腾空再落地，目标距离缩短且沿坡 u 足够大。坡脚试探步很少触发。|
|climb/single_support|每脚在各自区域内的法向负载独立累积，按 5 N 归一化并取平均。一脚在区内达到 2.5 N 时约 +0.20/s，达到 5 N 时约 +0.40/s。另一脚无需承载。|
|climb/dual_support、稳定与 hold|两只前脚都须有效入区，保持还需后脚落地且通过运动与安全阈值。|

独立进步会给首次短暂掠过目标区的动作计入进步。实际承载、持续时间和安全条件都纳入评估。若出现只抬脚掠过的行为，下一轮应先对照基于区域接近速度或受力时间的门控。[支撑判定和奖励](../src/supermimic/push_elevator/climbing.py)

## 2. 同一批真实轨迹上的离线对照

5 坡度共 600 段，按进入 d≤0.44 m 时的状态配对，150 个站立起点分别跑动作均值和三个探索种子。每段最多 1 秒。每回合从 reset 开始按两脚实时距离更新各自历史最佳值，进入计分窗口前同样更新。代码逐步核对 A 与环境奖励。得分较高指同一组奖励下，采样动作段回报超过确定性段。[分段数据](../results/go2_brace_transition_review/metrics/reward_segments.csv) · [分组统计](../results/go2_brace_transition_review/metrics/reward_arms.csv)

|组|近墙权重|进步形式|进步权重|
|---|---:|---|---:|
|A|1.0|较远脚|5|
|B|0.25|较远脚|5|
|C|1.0|逐脚平均|5|
|D|0.25|逐脚平均|5|
|E|0.25|逐脚平均|10|

|探索比确定性多进步超过 1 cm|总对数|A|B|C|D|E|
|---|---:|---:|---:|---:|---:|---:|
|15°|54|45|50|45|50|52|
|30°|43|31|40|30|37|40|
|40°|47|26|38|27|37|41|
|60°|40|11|23|12|24|35|
|90°|13|5|5|5|5|5|
|合计|197|118|156|119|153|173|
|少进步超过 1 cm|75|16|7|23|10|7|
|提前终止或违规|6|0|0|0|0|0|

这里的进步判指标继续用较差脚的最小距离，方便与上轮比较，会低估只改善先行脚的中间过程。离线数据另存同一价值函数和共同尾端自举下的奖励差加权和，折扣为 (γλ)ᵏ，可解释为窗口内 GAE 差的贡献。PPO 实际 GAE 另从在线日志读取。所有组使用同一批状态与动作，表格无法回答策略重新训练后是否会造出不同的轨迹。

## 3. 规则式构型生成与三层验证

### 原有轨迹

重新回放历史 676、Mani 模板 25 和 658，固定场景键 0.75 m、横偏 0、FL。一组 12 个世界，混合 1 个确定性与 11 个采样世界，记录真实状态、上一关节目标和运动历史。676 从站立起步在 15°、30°、40°、60° 的最长干净保持分别为 7.84、6.44、1.48、1.86 秒，90° 为 0。15° 代表轨迹先 FR 后 FL，40° 先 FL 后 FR，30° 同一个 20 ms 控制步内先后不可分。模板 25 的 15° 接触前起点能保持到 6.50 秒，30° 的已搭墙起点达 2.86 秒。658 在五坡站立均没有区内承载。基线分项和文件中保持时长采用峰值，末段 2 秒成功需另行统计。[历史事件](../results/go2_brace_transition_review/metrics/historical_events.csv) · [完整代表性回放状态](../results/go2_brace_transition_review/trajectories) · [658 两脚指标](../results/go2_brace_transition_review/metrics/standing_by_foot_658.csv)

### 运动学与静态配平

1. S0 采用默认站姿，S1 在坡脚外放置同姿，S2 向非摆动脚侧移动机身 4 cm 并维持四脚参考位置。用 Configuration Bank 的目标构型确定后续采样中心。
2. FL-first 与 FR-first 分别搜索 S4。目标脚在各自区域内，另一前脚与两后脚留在地面。S6/S7 另搜双前脚在区内、后脚在地的目标。每组 32,768 个 Sobol 样本，改变机身位置和转角、前脚区内位置及地面落脚点。
3. 复用解析 IK、实际模型 FK 和现有接触力优化。按 IK、机械限位、脚位误差与禁止碰撞依次筛选。QP 核对自由基座静力平衡、摩擦锥和力矩上限。按姿态改变量筛选最多 500 个 IK 解，并对最多 32 个通过 QP 的解做自由释放。S3 与 S5 尝试沿法向留出空隙的前足路点。90° 的 S4 搜索在当前采样范围内连四腿同时 IK 可达的状态都没有，不能由此断言一般动态单脚支撑不可能。
4. 在当前 UniLab 生成的原始 MuJoCo 模型上，以原 PD、关节限位和 2 ms 物理步运行。S4 与 S7 从候选 qpos 零速释放一次，保持期间只发送固定 q_des=clip(q+τ_QP/Kp)，机身、足端及接触全部自由。统计接触力、速度、滑移、关节力矩以及每个物理子步的碰撞。在重复释放对照中，取 q_des=q。[生成及复现脚本](../scripts/explore_go2_brace_transition.py)

### 保持与连续运动

表中是连续合格的最长保持秒数，上限为试验时长 2.30 秒。S4 要求目标脚在区内至少 2.5 N，另三脚对地支撑。S7 要求双前脚区内承载、后脚在地。两组均采用原滑速、机身速度和角速度阈值。

|坡度|S4 FL-first|S4 FR-first|S7 双前脚|S1 连续运动 FL / FR 首个终止|
|---|---:|---:|---:|---|
|15°|2.30|2.30|2.30|S3 左小腿碰地 / S3 右小腿碰地|
|30°|2.30|2.30|2.30|S3 头碰地 / S3 右小腿碰地|
|40°|2.30|2.30|2.30|S3 左小腿碰地 / S3 头碰坡及右小腿碰地|
|60°|2.30|0.46|2.30|S4 头碰地 / S3 右小腿碰地|
|90°|无候选|无候选|2.30|S3 头碰地 / S3 头碰地|

60° FL-first 单足平均法向力约 10.0 N，FR-first 约 5.1 N 且以左后小腿碰地结束。90° 双足保持平均约 11.6/10.0 N，关节峰值力矩约 14.45 N·m。QP 解的前足摩擦利用率约 92%，说明该候选的接触余量较小。90° 双足保持成立的条件含合适的初态和力矩对应的 PD 目标，未连接到站立运动轨迹。所有无偏置释放的最长合格时间均为 0。[无偏置对照](../results/go2_brace_transition_review/metrics/no_offset_hold.json) · [构型和完整力学轨迹](../results/go2_brace_transition_review/trajectories)

连续试验由 S1 放置后起步，平滑插值足端、基座参考位姿，逐帧 IK 并将关节目标变化截在 0.10 rad/控制步。机身实际位姿随接触动力学演化。全部路径在出现第一个区内承载前结束。另从已验证的 S4 释放，尝试第二条腿摆动。15° 两侧、30° FR 很快碰撞，剩余满足起点条件的轨迹因 S5 目标 IK 越界未执行。所有尝试均未得到 S4→S7 连续双足承载。静态端点可达与动态轨迹碰撞之间的差距，指向第二只脚释放时的基座和后脚位置需要一起规划。现有数据只覆盖名义 FL 按钮键，左右差异可能受场景、候选采样和 IK 支路影响。

### MuJoCo 渲染

拼图每格为几何候选单帧，`FK` 标记的画面不对应连续物理状态。蓝/橙色分别标 FL/FR 的区域角点、目标与脚上方的小点，绿色引线指机身子树质心，黄色为实际物理帧的接触足。另给自由释放保持帧和连续失败帧。

|坡度|两侧拼图|单前脚保持 / 双前脚保持 / 失败|
|---|---|---|
|15°|[FL 斜视](../results/go2_brace_transition_review/figures/15_FL_oblique.jpg) · [FR 侧视](../results/go2_brace_transition_review/figures/15_FR_side.jpg) · [FR 斜视](../results/go2_brace_transition_review/figures/15_FR_oblique.jpg)|[FL 单足](../results/go2_brace_transition_review/snapshots/15_FL_S4.jpg) · [FR 单足](../results/go2_brace_transition_review/snapshots/15_FR_S4.jpg) · [双足](../results/go2_brace_transition_review/snapshots/15_FL_S7.jpg) · [失败](../results/go2_brace_transition_review/snapshots/15_FL_end.jpg)|
|30°|[FL 斜视](../results/go2_brace_transition_review/figures/30_FL_oblique.jpg) · [FR 侧视](../results/go2_brace_transition_review/figures/30_FR_side.jpg) · [FR 斜视](../results/go2_brace_transition_review/figures/30_FR_oblique.jpg)|[FL 单足](../results/go2_brace_transition_review/snapshots/30_FL_S4.jpg) · [FR 单足](../results/go2_brace_transition_review/snapshots/30_FR_S4.jpg) · [双足](../results/go2_brace_transition_review/snapshots/30_FL_S7.jpg) · [失败](../results/go2_brace_transition_review/snapshots/30_FL_end.jpg)|
|40°|[FL 斜视](../results/go2_brace_transition_review/figures/40_FL_oblique.jpg) · [FR 侧视](../results/go2_brace_transition_review/figures/40_FR_side.jpg) · [FR 斜视](../results/go2_brace_transition_review/figures/40_FR_oblique.jpg)|[FL 单足](../results/go2_brace_transition_review/snapshots/40_FL_S4.jpg) · [FR 单足](../results/go2_brace_transition_review/snapshots/40_FR_S4.jpg) · [双足](../results/go2_brace_transition_review/snapshots/40_FL_S7.jpg) · [失败](../results/go2_brace_transition_review/snapshots/40_FL_end.jpg)|
|60°|[FL 斜视](../results/go2_brace_transition_review/figures/60_FL_oblique.jpg) · [FR 侧视](../results/go2_brace_transition_review/figures/60_FR_side.jpg) · [FR 斜视](../results/go2_brace_transition_review/figures/60_FR_oblique.jpg)|[FL 单足](../results/go2_brace_transition_review/snapshots/60_FL_S4.jpg) · [FR 短暂承载](../results/go2_brace_transition_review/snapshots/60_FR_S4.jpg) · [双足](../results/go2_brace_transition_review/snapshots/60_FL_S7.jpg) · [失败](../results/go2_brace_transition_review/snapshots/60_FL_end.jpg)|
|90°|[FL 斜视](../results/go2_brace_transition_review/figures/90_FL_oblique.jpg) · [FR 侧视](../results/go2_brace_transition_review/figures/90_FR_side.jpg) · [FR 斜视](../results/go2_brace_transition_review/figures/90_FR_oblique.jpg)|[双足](../results/go2_brace_transition_review/snapshots/90_FL_S7.jpg) · [失败](../results/go2_brace_transition_review/snapshots/90_FL_end.jpg)|

![15 度侧视几何构型](../results/go2_brace_transition_review/figures/15_FL_side.jpg)
![30 度侧视几何构型](../results/go2_brace_transition_review/figures/30_FL_side.jpg)
![40 度侧视几何构型](../results/go2_brace_transition_review/figures/40_FL_side.jpg)
![60 度侧视几何构型](../results/go2_brace_transition_review/figures/60_FL_side.jpg)
![90 度侧视几何构型，S4 无有效候选](../results/go2_brace_transition_review/figures/90_FL_side.jpg)

![40 度单前脚自由基座保持](../results/go2_brace_transition_review/snapshots/40_FL_S4.jpg)
![90 度双前脚自由基座保持](../results/go2_brace_transition_review/snapshots/90_FL_S7.jpg)
![60 度连续物理仿真失败回放](../results/go2_brace_transition_review/trajectories/60_FL.gif)

其他连续回放为 [15°](../results/go2_brace_transition_review/trajectories/15_FL.gif)、[30°](../results/go2_brace_transition_review/trajectories/30_FL.gif)、[40°](../results/go2_brace_transition_review/trajectories/40_FL.gif) 和 [90°](../results/go2_brace_transition_review/trajectories/90_FL.gif)。

### 显式关节力矩前馈

按相同初态和目标轨迹对照了三种施加方式。裸 PD、目标偏置 PD，以及原 PD 加 QP 力矩。显式方式在独立诊断模型的原生关节执行器仿射力矩中增加常数项 τ_QP，执行器在 PD 与前馈合成后按原力矩限制裁剪。自由基座的外力保持为零。连续过渡使用相邻构型 QP 力矩的平滑插值。五坡静态结果与上表一致，包括 90° 的双足 2.30 秒。连续实验仍全部止于同一阶段与同类碰撞。15° 的 S4 释放后可短暂让第二只脚碰到斜坡，但未形成合格双支撑。诊断表明静态前馈解决了候选状态的初始接触受力，过渡仍需可行的摆腿路径和随姿态变化的支撑分配。[15°](../results/go2_brace_transition_review/metrics/15_feedforward.json) · [30°](../results/go2_brace_transition_review/metrics/30_feedforward.json) · [40°](../results/go2_brace_transition_review/metrics/40_feedforward.json) · [60°](../results/go2_brace_transition_review/metrics/60_feedforward.json) · [90°](../results/go2_brace_transition_review/metrics/90_feedforward.json)

## 4. 100 次 PPO 更新的 CPU 对照

唯一 GPU 正在运行独立的 M1 任务。按用户确认的范围，完整 4,096 环境对照省略。用 128 环境 CPU MuJoCo 顺序运行 A/E 各 100 次。从同一个 Update 658 继承 Actor、Critic、动作噪声并重建优化器。种子 2026，学习率 3e-6，每回合起点分布、RSI Bank、坡度课程和求解参数相同，两组均停在 RSI tier 0。128 环境每轮有 4,096 个 Mani 样本，单 epoch 有一个 minibatch。该结果不能外推 4,096 环境的学习速度。还原出的 12 个历史 Loco 与共享主干参数张量从开跑到结束均逐位相同。[初始化与权重校验](../results/go2_brace_transition_review/metrics/ppo_128_provenance.json)

|统计|A|E|
|---|---:|---:|
|CPU 训练时间|282.9 s|261.9 s|
|已结算普通站立回合|458|433|
|前足在任意坡面位置发生接触|161|159|
|站立区内双脚承载 / 末段稳定|0 / 0|0 / 0|
|站立碰撞|9/458|18/433|
|平均 KL|0.000460|0.000547|
|最高尝试 minibatch KL|0.006035|0.006333|
|平均 clip fraction|0.00114|0.00141|
|原始 Mani GAE 的更新平均值|−0.02345|−0.00718|
|原始 Mani GAE 的更新内标准差均值|0.56357|0.44707|
|机身接近 每步奖励|+0.02461|+0.02301|
|足端进步 每步奖励|+0.00200|+0.00393|
|线速 / 偏航 每步奖励|+0.00707 / +0.00626|+0.00200 / +0.00173|
|软净空 每步奖励|−0.00496|−0.00503|

实际训练中 E 的足端进步奖励接近翻倍，机身推进依然约是它的 5.9 倍。GAE 的统计来自原值再做任务内归一化之前，各组按各自奖励与价值函数产生。回滚与接触溢出均为零。[每次更新分项与 PPO 指标](../results/go2_brace_transition_review/metrics/ppo_128_updates.csv)

闭环评估每坡每组各 32 个确定性和 32 个采样首回合，固定种子 2027。表格为确定性轨迹中各脚相对初态最大 u 位移的均值，单位 cm。u 随坡度变化，15° 主要含水平前进，90° 才直接对应垂直抬升。脚抬升统计采用首次离开地面且高出起点至少 2 cm 的帧。最后两列用确定性加采样合计 64 个世界。

|坡度|A 最大 u FL/FR|E 最大 u FL/FR|A→E 左脚抬升次数，确定性 /32|A→E 头碰撞 /64|A→E 小腿碰撞 /64|
|---|---:|---:|---:|---:|---:|
|15°|48.5/49.1|53.0/52.7|10→19|0→0|0→0|
|30°|44.6/46.7|48.4/50.8|14→22|0→0|0→0|
|40°|39.3/42.4|42.7/48.6|15→27|0→2|0→0|
|60°|24.5/25.1|27.3/29.1|23→30|1→13|0→0|
|90°|2.4/4.5|3.7/4.8|17→28|13→43|0→0|

每组 320 个评估回合。合格区域首次单脚接触、单脚法向承载、双脚区内承载和末段稳定均为零。单脚到双脚转化的分母为零。E 较积极地靠近和抬脚，同时头部碰撞从 14/320 升到 58/320。这个结果支持给 P0 单独做训练对照，也说明现有 E 配置还不能作为新的默认训练配方。[逐坡、逐脚和噪声对照](../results/go2_brace_transition_review/metrics/ppo_128_standing_by_foot.csv)

## 5. 后续检查顺序

- 人工优先看 15°、30°、40° 的 S4 和 60° FL-first。将它们与 676 的真实单足到双足过渡轨迹对齐。若加入 RSI，需要检验保存真实受力姿态、上一物理目标和动作历史后的释放结果，且区分保持阶段使用前馈和 PPO 推理时仅用策略动作的差异。
- 先比较 P0-only 与现有 A/E，在低坡单独要求有效首足承载。60° 和 90° 的头部碰撞超过基线，回到同一机身状态检查第一脚抬升路径，尤其是坡脚横向支撑和机身俯仰。后续可比较机身接近权重 30、15 以及沿 u 进步的分段上限。
- 规则运动下一步从 676 成功轨迹提取 S3→S4 与 S4→S6 的实际后脚换位和机身运动。在 15° 上重新生成连续候选，再把动态前馈用于安全诊断。90° 先独立改进单足目标搜索，保留原机械限位与接受条件。
- 等人工检查这些构型和短训指标后再决定是否扩展状态库。本轮使用原网络、Loco、RSI Bank 和现有搭墙验收条件。

## 6. 复现

```bash
conda activate go2_unilab
export PYTHONPATH=src:. OMP_NUM_THREADS=1
ck=logs/go2_mani_historical_loco_approach60_120min/checkpoint_000658.pt
out=results/go2_brace_transition_review
tmp=$(mktemp -d)
for slope in 15 30 40 60 90; do
  python scripts/audit_go2_brace_rewards.py "$ck" "$slope" 0 "$tmp/$slope.csv"
done
python scripts/summarize_go2_brace_experiments.py reward "$tmp/reward_arms.csv" "$tmp"/*.csv
bash scripts/run_go2_brace_reward_comparison.sh mujoco 128 100 logs/go2_brace_reward_cpu_repeat
for arm in A E; do
  for slope in 15 30 40 60 90; do
    python scripts/evaluate_go2_mani_rsi.py "logs/go2_brace_reward_cpu_repeat/$arm/checkpoint_000100.pt" \
      --slope "$slope" --output "$tmp/${arm}_$slope.json"
  done
done
python scripts/summarize_go2_brace_experiments.py eval "$tmp/standing_by_foot.csv" "$tmp"/[AE]_*.json
MUJOCO_GL=egl python scripts/explore_go2_brace_transition.py "$ck" 60 "$tmp"
python scripts/explore_go2_brace_transition.py "$ck" 60 "$out" --neutral-hold
python scripts/explore_go2_brace_transition.py "$ck" 60 "$out" --torque-feedforward
```

报告附带聚合 CSV、短窗口数据、构型、精选回放、截图和 GIF。原始训练日志和 checkpoint 在本地 `logs/go2_brace_reward_cpu_128_100`。测试全套 39 项通过，其中既有 mjwarp 单元测试会短暂创建 CUDA 上下文。之后屏蔽 CUDA 重跑，33 项通过且 6 项 GPU 测试跳过。本轮两组 PPO 均使用 CPU。

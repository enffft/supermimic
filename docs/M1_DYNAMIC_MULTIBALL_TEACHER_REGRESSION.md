# M1 多球 Teacher 续训退化分析

2026-12-10。本次评测覆盖续训前、续训中和最终 checkpoint。最终策略在独立 20 场景中全部于抓取前触发失稳终止，最短 0.74 秒，中位 0.80 秒，最长 0.84 秒。双向换动作实验把这一退化定位在 **12 路腿位置命令**。把腿动作换回可稳定运行的中间策略后，20 场景均通过站立阶段，但仍在接近阶段超时。训练中还存在一个更早的问题，抽查的全部 checkpoint 从完整起点均未触碰球。 [逐场和动作替换数据](../results/m1_multiball_teacher_regression/results.json)

## 训练与评测口径

续训从第 251 轮开始，配置为 2048 环境、50 Hz、每轮 24 帧、探索标准差 0.12、imagination 5 帧、学习率 `1e-4`（Actor）。目录名含 `30min`，实际预算为 150 分钟。运行在 145 分 18 秒收到停止信号，最终保留第 4079 轮。本次续训增加 188,153,856 个物理控制步，累计 200,491,008 步。参考库增至 500 条。续训日志共计 2,312,450 个结束 Episode，其中 1,983,519 个失稳终止（85.8%），有效抓取、持球和落框均为零。日志最后 60 秒窗口有 34,337 个结束 Episode，34,302 个失稳终止（99.9%）。 [本机训练摘要](../logs/m1_multiball/teacher_2048_continue_30min/summary.json)

每次完整评测对同一批独立场景从任务起点开始，1–4 球各 5 条。均关闭 Actor 探索噪声和 RSI，使用同一物理 XML、状态初始化、动作映射、电机中心与尺度。没有辅助抓持约束。失稳判据为机身根低于 0.18 m，或机身倾斜触发约 45° 门槛。最终 checkpoint 完整评测失稳时根高度为 0.428–0.434 m，20 场全部由倾斜触发。下表的接近距离是逐 Episode 的物理步后最小 TCP–球心三维距离，再在场景间取中位。 [物理终止判据](../src/supermimic/sugarv2/dynamic_reference.py#L265) · [最终评测原始记录](../logs/m1_multiball/eval_after_training.7XUGxYwz/latest.json)

## 退化时间线

| 本次续训时间 | Checkpoint 轮次 | 失稳终止 | 中位 Episode 仿真时间 | 最近到球中位距离 |
| --- | ---: | ---: | ---: | ---: |
| 续训前 | 251 | 0/20 | 11.55 s | 1.518 m |
| 14:02 | 626 | 0/20 | 11.55 s | 1.471 m |
| 29:40 | 1026 | 0/20 | 11.55 s | 1.456 m |
| 44:18 | 1351 | 0/20 | 11.55 s | 1.612 m |
| 59:19 | 1751 | 15/20 | 9.74 s | 1.419 m |
| 89:27 | 2526 | 20/20 | 0.70 s | 1.511 m |
| 119:40 | 3376 | 0/20 | 11.55 s | 1.349 m |
| 143:21 | 4026 | 20/20 | 0.74 s | 1.609 m |
| 145:18 | 4079 | 20/20 | 0.80 s | 1.657 m |

表中的九个 checkpoint 均为 0/20 夹指触球、0/20 有效抓取和 0/20 完整成功。最终 1、2、3、4 球各组均失稳 5/5。第 3376 轮曾恢复到 20 场不倒，中位接近距离也是本次抽查中最小的 1.349 m，但它仍停留在首球接近阶段。若需要一份便于站立诊断的旧权重，可用第 3376 轮。 [本机第 3376 轮 checkpoint](../logs/m1_multiball/teacher_2048_continue_30min/teacher_003376.pt) · [中间 checkpoint 逐场记录](../results/m1_multiball_teacher_regression/results.json)

## 腿动作做了什么

以第 3376 轮作为站立对照，第 4079 轮作为最终策略。每个控制帧两个 Actor 读取同一个真实状态、上一实际执行动作和参考条件。只替换指定的输出维度，其余维度由原策略输出。所有组合都在相同 20 场景真实步进。

| 替换的动作组 | 3376 为主策略，换入 4079 | 4079 为主策略，换入 3376 |
| --- | ---: | ---: |
| 纯策略 | 0/20 失稳 | 20/20 失稳 |
| 腿位置 12D | 20/20 失稳，中位 0.82 s | 0/20 失稳 |
| 轮速度 4D | 0/20 失稳 | 20/20 失稳 |
| 机械臂 6D | 0/20 失稳 | 20/20 失稳 |
| 夹爪 1D | 0/20 失稳 | 20/20 失稳 |
| 腿和轮 16D | 20/20 失稳，中位 0.82 s | 0/20 失稳 |

最终策略在开局前 25 帧，89.3% 的腿动作、71.0% 的轮动作及 100% 的臂和夹爪动作满足 `abs(action) > 0.98`。第 3376 轮的腿动作饱和率也达到 64.3%，轮为 0%，臂为 98.5%。腿目标的平均绝对参考误差不足以解释失稳，最终策略约 0.441 rad，第 3376 轮约 0.485 rad。双向替换证明，在这两份策略和这批场景上，腿命令的时序和联合支撑效果才是要进一步追踪的对象；单个关节和训练梯度的贡献还没有隔离。训练端动作仍通过相同的 actuator 映射发送。 [物理动作映射](../src/supermimic/sugarv2/interaction_unilab.py#L189) · [动作消融数据](../results/m1_multiball_teacher_regression/results.json)

## 接近、夹爪与 World Model 的证据

- 为隔离夹爪，另从首球名义抓取事件前 5 帧做了诊断性初始化。自由球从地面开始，仍由 Actor 控制所有动作。最终策略在 20 场均有单指接触、零场双指接触，近球时夹爪命令中位为每指 49.94 mm，接近 50 mm 开度上限，参考闭合值为每指 27.50 mm。续训前策略近球时的夹爪命令中位为 0.80 mm，18 场有单指接触，双指仍为零。两者都未获得连续 12 帧的有效持球。完整起点评测先暴露站立与接近问题，这项诊断进一步暴露了夹爪动作偏置。 [夹持判据](../src/supermimic/sugarv2/dynamic_reference.py#L265) · [接触诊断](../results/m1_multiball_teacher_regression/results.json)
- 用最终 World Model 从最后一个真实状态和实际 Actor 动作做一步预报。在完整起点的 20 个真实终止步中，模型漏过 9 个倾斜终止；近抓取初始化中漏过 15/20。此测试只检查终止边界上的召回，未测误报率。World Model 用随机 replay 起点拟合多步状态，终止风险和接触成功没有单独的验证指标。首尾 100 轮的平均 World Model loss 分别为 0.0635 和 0.0472，同期真实平均 reward 从 1.631 降至 1.001。平均预测误差下降能与闭环退化同时发生。 [模型拟合](../src/supermimic/sugarv2/ball_teacher.py#L630) · [诊断数据](../results/m1_multiball_teacher_regression/results.json)
- Actor 的梯度来自学习模型中的 5 步（0.10 秒）想象和末端 Critic bootstrap。真实 rollout 拟合 Critic 和 World Model。想象里倾斜终止、双指阈值、掉球、放球及 survival mask 是布尔判断。越过这些阈值不会产生连续的纠偏梯度。现有密集奖励含全身、速度、TCP、球心跟踪和动作正则，夹爪显式的开度跟踪项缺席。一次成功抓取需要 12 帧连续双指保持并抬升，物理 replay 中没有该类成功样本。当前证据支持优先检查模型中的失稳梯度和真实动作监督。确认二者各自对长期优化的影响需要训练消融。 [Actor 更新](../src/supermimic/sugarv2/dynamic_train.py#L156) · [奖励实现](../src/supermimic/sugarv2/dynamic_reference.py#L308)

## 改动对照与结论边界

| 代码阶段 | 已确认的改动 | 与本回合退化的关系 |
| --- | --- | --- |
| 旧 reference-anchor Teacher | Decoder 输出残差，与物理标定的参考电机目标在 tanh 前合成。旧球任务按配置走 PPO 或 World Model 更新。 | 旧策略起步时可借助参考动作；旧评估存在不同的任务与辅助设置，无法直接对照本次无辅助抓球成功率。 |
| `d4fb08f` 单球 Dynamic Teacher | 改为直接输出 23D 动作，保留 64D latent。Actor 采用 5 步想象更新，学习率 `1e-4`，从头初始化。 | 直出动作和短时域想象在单球阶段已经存在。上一轮短训也没有真实有效抓取。 |
| `820b9f6` 1–4 球 | 四个自由球、球数分层采样、真投放与摆脱后切换、跨目标 mask。Teacher 形状和直接输出保留。 | 第 251、3376、4079 轮都运行于同一多球物理链路。最终倒地发生在第一次接触前，动作替换也没有触发换球。 |
| `bb3ebde` 按时训练 | 墙钟停止条件、时间进度、输出路径检查。采样、动作映射、门控、优化器和每轮更新顺序保持原实现。 | 同一评测和同一初始化下，替换权重或单组动作即可复现或移除失稳。计时提交的差分没有改动动作和奖励。 |

训练期间动态库从 141 条扩展到 500 条，长程恢复了网络和优化器，真实仿真及短期 replay 从新运行建立。此次没有跑同预算的固定库或真实 Actor 更新对照，无法给动态库扩充或优化器状态分配独立的退化贡献。综合实测，最终权重不适合作为下一次长训起点。第 3376 轮可用作站立对照。接下来的验收应先分开验证无噪声站立／跟踪与近球夹持，再比较真实跟踪监督或带连续姿态代价的稳定性训练；checkpoint 的留存应基于固定物理评估中的倾倒、接近和抓持指标。 [旧 Actor](../src/supermimic/sugarv2/ball_teacher.py#L477) · [单球到多球差分](https://github.com/enffft/supermimic/compare/d4fb08f...820b9f6) · [计时差分](https://github.com/enffft/supermimic/compare/820b9f6...bb3ebde)

## 复现

训练资产位于运行机器的 `logs/m1_multiball`。以下命令在仓库根目录和已配置的 `go2_unilab` 环境中运行。每个 checkpoint 的 SHA-256、独立场景种子、动作替换逐场结果已随本报告提交。诊断使用与评估相同的 `BallCollectionLane` 和 `CommandTeacher`，仅通过上述协议替换输出维度。 [实验数据](../results/m1_multiball_teacher_regression/results.json)

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run=logs/m1_multiball
out=$(mktemp -d "$run/repro_regression.XXXXXXXX")
banks=(--bank "$run/eval_1" --bank "$run/eval_2" --bank "$run/eval_3" --bank "$run/eval_4")

python -m supermimic.sugarv2.dynamic_train evaluate \
  --checkpoint "$run/teacher_2048_continue5000/teacher.pt" "${banks[@]}" --output "$out/before.json"
python -m supermimic.sugarv2.dynamic_train evaluate \
  --checkpoint "$run/teacher_2048_continue_30min/teacher_003376.pt" "${banks[@]}" --output "$out/middle.json"
python -m supermimic.sugarv2.dynamic_train evaluate \
  --checkpoint "$run/teacher_2048_continue_30min/teacher.pt" "${banks[@]}" --output "$out/final.json"
```

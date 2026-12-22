# CoMotive M1 Teacher 纠偏能力与自适应参考时钟专项验证

本轮在 Git 基线 `07de32e` 上进行物理诊断，实验目录为 `logs/m1_multiball/teacher_recovery_clock_20261222_142020/`。使用原始 C Teacher、阶段 2 Best Teacher 和两代 Student Best 的已有权重。所有接管均在 MuJoCo 中闭环执行，控制频率 50 Hz，辅助抓取和释放采用现有物理协议。完整实验覆盖 8 个 validation 布局、56 个分组快照、280 条接管分支及 16 条正常出生对照。

## 1. 主要结论

1. **旧 Teacher 的实际恢复能力明显优于新 Teacher。** 同一批 56 个 Student 持球偏离快照，旧 Teacher 原始时钟恢复并投放 56/56，新 Teacher 为 47/56。尤其在真实 TCP 首次超过 75 mm 的三个状态上，旧 Teacher 全部恢复，新 Teacher 仅恢复一个。新 Teacher 在轻度偏离阶段仍有较强的跟踪能力。这个结论限于本轮配对物理状态，支持进一步研究 Teacher 的纠偏覆盖和训练目标与正常跟踪精度之间的关系。
2. **参考时钟确实会使尚未到达合法投放位置的机器人读到释放命令。** 新实验时钟冻结参考姿态、未来参考及速度命令，并且自然保留参考闭合夹爪。新 Teacher 的 8 次掉球全部转为 5 s 等待超时，最终成功数仍为 47/56。两个典型布局在等待期间 TCP 和篮筐几何误差仅少量改善。单独延长纠偏时间对此组失败不足。
3. **旧 Teacher 对相同偏离能提供具有任务价值的闭环标签。** 特别是 741、82 的晚期偏差，旧 Teacher 能在原始时钟下完成投放，等待版本仅增加 0.24/0.26 s 即恢复。结合上一轮审计，新 Student 蒸馏失败的一部分可能来自新 Teacher 在某些持球偏离状态下的纠偏能力不足。Student 训练中的总体占比、Teacher 训练变化的具体因果机制及换回旧 Teacher 的后续蒸馏结果仍待验证。

[全部实验汇总](results/m1_teacher_recovery_reference_clock_audit/summary.json)

## 2. 权重、参考和执行合同

| 模型 | 实际文件 |
|---|---|
| 旧 Teacher C | `logs/m1_multiball/tracking_only_reward.yhbSXyol/C/final/teacher.pt` |
| 新 Teacher | `logs/m1_multiball/phase_replay_teacher_20261221_193804/teacher_2/best/teacher.pt` |
| 旧 Student | `logs/m1_multiball/student_dagger_formal_20261221_144416/train/best.pt` |
| 新 Student | `logs/m1_multiball/student_latest_teacher_20261222_103611/train/best.pt` |

旧 Teacher SHA256 为 `bb883aec855d073188b04d56907ccac6561a671304811249e9fc95b7d9439bfa`，新 Teacher 为 `2ddc9142df785e70f30e0e3e595c666e5160d5b45e5a69941c2b58f744d0eaf2`。实际加载通过 `load_teacher` 与 `read_teacher` 的 schema、网络和输入合同、Controller identity、归一化 buffers 及 SI motion coordinates 检查。两代 Student 载入时各自的 Decoder 张量与对应 Teacher 逐张量相同。

控制使用既有 10×78 History、4D Task、6D Command，Teacher 另接收同一 reference 的未来特征，输出 64D latent，经原冻结 Decoder 生成运动目标。Teacher 的实际 jaw 来自 `reference_jaw`，Student 使用自主 jaw。底盘腿和机械臂位置目标、轮速目标、单侧夹爪滑移目标经既有 Motor23 映射及 PD 执行。所有模型 eval，权重只读。

使用滚动 bank 中的 541、11、588、741、352、82、789、514（1–4 球各两个）。逐布局比较新旧 bank 的 `record.json` 和 `episode.npz` SHA256，八个布局完全相同。全部权重哈希及路径和逐布局文件哈希见合同记录。[合同记录](results/m1_teacher_recovery_reference_clock_audit/contract.json) · [模型载入](../src/supermimic/sugarv2/student_dagger.py) · [checkpoint 合同校验](../src/supermimic/sugarv2/tracking_model_train.py#L111)

## 3. 原始参考时钟与实验机制

### 原始调用链

- `BallCollectionLane.step` 先执行 motion 的物理动作映射，`assist_control` 按当前球位置、实际 Gate 和执行 jaw 命令计算辅助捕获或释放。物理积分后 `advance` 调用 bank 的 `interaction` 更新任务与参考帧。原条件要求完整球体在篮筐 XY 开口内、球底高于 rim 且处于 PLACE，辅助打开计数达到三个连续控制步才解约束。连续打开命令阈值为 30 mm。[物理步](../src/supermimic/sugarv2/dynamic_unilab.py#L248) · [释放条件](../src/supermimic/sugarv2/dynamic_reference.py#L775) · [打开计数](../src/supermimic/sugarv2/ball_teacher.py#L447)
- `interaction` 对抓取等待、lift、篮筐航向和撤离条件设置参考推进上限和超时。篮筐 Gate 使用实际 heading error，运输与篮筐接近期间的平移位置差以及球是否已经进入篮筐安全 XY 区域不参与其暂停条件。只有撤离时才明确检查 settled ball 与手臂安全距离，已经晚于释放命令。[参考推进](../src/supermimic/sugarv2/dynamic_reference.py#L812)
- `packed_inputs` 在控制前从实际 state、last Motor23、frame 和 gate 同步构造共享 history、task、command。 `command_latent.future_reference` 从当前帧读取未来 0–35 帧，根据 `future_end`、stationary、抓取与航向等待、撤离资格截断，并将停止帧的 root twist、joint velocities、command velocity 置零。 `explicit_command` 从第一个未来帧构造 3D 平面运动命令及机体系 TCP 目标。Teacher Encoder 同时得到实际参考相对位移与姿态特征。[输入构造](../src/supermimic/sugarv2/student_dagger_train.py#L173) · [未来参考与 Command](../src/supermimic/sugarv2/command_latent.py#L157)
- `reference_jaw` 单独调用 `command_frame`，通常读取当前 frame+1，受当前任务段尾限制，篮筐航向等待读取当前帧。 `teacher_labels` 将这个物理 jaw 目标与 Decoder 的其余运动输出组合。因此冻结 lane.frame 本身无法保证未来参考和夹爪一致。[参考命令帧](../src/supermimic/sugarv2/dynamic_reference.py#L678) · [Teacher 标签](../src/supermimic/sugarv2/student_dagger.py#L140)

### 可选等待设计

实验机制位于独立脚本 `scripts/m1_recovery_reference_clock.py`，通过 `--adaptive-wait` 启用，作用范围为本轮物理诊断。

1. 在每个球的 LIFT 后按原 `reference_jaw` 和 `command_frame` 寻找首次达到 30 mm 的命令帧。在此范围内选择最后一个 reference attached 为真、当前 jaw 小于 30 mm、篮筐转向结束后、参考球底高于 rim 且球 XY 安全余量不低于 -20 mm 的帧。-20 mm 仅是参考候选搜索容差，实际释放仍使用原始零容差谓词。若无候选，记录 -1 并按原时钟运行。
2. 每步输入生成前，检查当前真实球、PLACE、CONNECT、RELEASED、frame 及该球等待边界。仍未满足合法释放条件且未越过候选帧时，限制未来参考末帧和 command_frame。到达边界后，`stationary` 为真，reference 保持该姿态，既有 `future_reference` 自动将全部速度通道置零，jaw 自然读取闭合参考帧。Task 继续由实际机身及目标几何构造。
3. 使用原物理交互计算得到下一帧，再将合格等待的参考推进限制在边界。实际状态首次满足既有合法几何条件时取消上限，恢复正常逐帧推进。每个球最多执行额外 250 个冻结控制步，若最后一步真实几何仍不合格，诊断以 `wait_timeout` 终止。所有分支共享相同的 2000 步接管预算。

20 个参考球任务全部找到候选帧，所有候选的参考球 XY 余量为正，最小约 17.5 mm，球底距离 rim 132.5 mm。实际找到的边界均为各自 RELEASE-1，首次正常 jaw 开启命令在更后方。741 第一球分别为 1708 和 1713，82 第一球分别为 1771 和 1776。安全边界来自实际逐帧查询。开度阈值在 SI 与 Motor23 浮点映射后可能相差一控制步，最终掉球仍由真实执行协议判定。

实验对全部冻结步验证以下条件成立。参考 frame 单调不减、上限生效、command_frame 保持当前冻结帧、未来姿态相同、速度参考全零、3D 运动 Command 为零、Teacher 执行 jaw 小于 30 mm。原辅助物理逻辑对实际动作正常判定。新机制仅在诊断包装的 bank 内启用，正式训练和评估入口仍使用原 bank。

[安全边界逐球记录](results/m1_teacher_recovery_reference_clock_audit/boundaries.json) · [实验时钟代码](../scripts/m1_recovery_reference_clock.py) · [逐步断言和物理诊断](../scripts/audit_m1_teacher_recovery_clock.py)

## 4. 同状态接管设计与恢复精度

新 Student 从八个布局真实出生，自主闭环前进，使用已有 SevereTracking 与 PhysicsMonitor。采集 PLACE 且 CONNECT active 的真实状态。每个球取首次 PLACE（实际抬升）、首次 TCP 超过 25/50/75 mm、loaded turn 结束前约半秒及首次正常 jaw 开启前 25 帧。没有出现对应偏差或阶段的状态缺省。12 个实际球任务产生 56 个分组快照，对应 49 个不同物理控制时刻，部分阈值和首次抬升发生在同一时刻。后续球来自 352、789、514 等成功推进的场景。

每个快照执行五种实时策略，新 Student 自主原时钟、旧 Teacher 原时钟、新 Teacher 原时钟、旧和新 Teacher 自适应时钟。各组从相同的恢复状态查询当步动作，每步重新读取实际观测及历史。分支在当前球真实 placed、掉球、原任务终止、严重偏离、物理异常或者统一预算结束时停止。恢复成功定义为本球合法释放并完成真实投放，不要求在局部接管内完成其他球。

| 首次偏离/阶段 | 快照数 | 旧 Teacher 原时钟投放 | 新 Teacher 原时钟投放 |
|---|---:|---:|---:|
| 刚抬升 | 12 | 12/12 | 12/12 |
| 25 mm | 12 | 12/12 | 12/12 |
| 50 mm | 6 | 6/6 | 4/6 |
| 75 mm | 3 | 3/3 | 1/3 |
| loaded turn 末期 | 12 | 12/12 | 9/12 |
| 释放前 | 11 | 11/11 | 9/11 |
| 合计 | 56 | 56/56 | 47/56 |

75 mm 组三个快照来自 541、741、82 的第一球，实际误差为 75.74、75.25、75.21 mm。50 mm 组另外包含 789、352、514 的第二球。偏差阈值是首次超过阈值的事件分组，存在重叠和同一布局内相关性。释放前组的真实 TCP 误差范围 26.71–127.58 mm。

快照包含全量 qpos/qvel（包括所有球）、reference、frame、gate、控制与上一真实 Motor23、Observation History、CONNECT active 和 anchor 及既有物理/任务计时信息。实际恢复后这些字段与原快照最大误差为 0。TCP 最大差 0.00024 mm，工具姿态与速度最大数值差 8.41e-8。12/56 个状态的双指接触传感器布尔值与采集时有差异，原生积分时钟和 solver warmstart 未单独保存。五种恢复分支之间首步 packed state 各字段逐元素一致。该接触恢复限制及原生积分状态缺失可能影响恢复轨迹，五组具有共同起始条件。没有数值异常或 native 自动 reset。

[快照清单](results/m1_teacher_recovery_reference_clock_audit/snapshots.json) · [实际保存状态](results/m1_teacher_recovery_reference_clock_audit/snapshots.pt) · [恢复一致性](results/m1_teacher_recovery_reference_clock_audit/restore_detail.json)

## 5. 时钟消融结果与纠偏能力

| 策略 | 真实合法区域 | 合法释放 | 投放 | 掉球 | 严重偏离 | 等待超时 |
|---|---:|---:|---:|---:|---:|---:|
| 新 Student 自主 | 39/56 | 39 | 39 | 12 | 5 | 0 |
| 旧 Teacher 原时钟 | 56/56 | 56 | 56 | 0 | 0 | 0 |
| 旧 Teacher 等待 | 56/56 | 56 | 56 | 0 | 0 | 0 |
| 新 Teacher 原时钟 | 47/56 | 47 | 47 | 8 | 1 | 0 |
| 新 Teacher 等待 | 47/56 | 47 | 47 | 0 | 1 | 8 |

没有跌倒或数值失败。280 条分支共 192,527 个有效物理步。旧 Teacher 仅两个释放前状态触发等待，分别 12、13 步，恢复后真实投放成功。新 Teacher 八个原先掉球状态全部等待 250 步，皆未达到几何恢复条件。其余分支结果相同，原始失败转投放成功数为零。

| TCP 分组 | 旧原时钟 1s ΔXY / ΔTCP (mm) | 新原时钟 1s ΔXY / ΔTCP (mm) | 旧原时钟 held TCP (mm) | 新原时钟 held TCP (mm) |
|---|---:|---:|---:|---:|
| 25 mm (12) | -2.97 / -0.85 | -6.98 / -10.92 | 15.68 | 7.55 |
| 50 mm (6) | -13.44 / -21.77 | -11.01 / -6.41 | 14.97 | 34.52 |
| 75 mm (3) | -19.32 / -46.90 | +7.13 / -6.68 | 20.75 | 81.00 |

负号表示误差下降。held TCP 是每个分支持球期间 TCP 误差均值，再对分支平均。上述三组的所有分支至少持续 1 s。新 Teacher 对 25 mm 组初期修正更好，50–75 mm 的恢复差异明显反转。全体原时钟组 1 s TCP 平均变化为旧 -8.71 mm（56 条）、新 -7.16 mm（54 条，2 条已掉球）。541 的 turn 末期快照真实 TCP 误差约 205 mm，新 Teacher 继续增至约 351 mm 后触发严重偏离，旧 Teacher 可恢复。该现象提示新 Teacher 恢复范围有限，未单独确定网络参数或训练状态分布造成的具体原因。

[逐快照、逐分支结果](results/m1_teacher_recovery_reference_clock_audit/takeovers.json)

### 741 与 82 的代表性物理过程

从各自第一次持球 TCP 误差超过 75 mm 的真实状态出发。

| 指标 | 741 | 82 |
|---|---:|---:|
| 初始 TCP (mm) | 75.25 | 75.21 |
| 原时钟新 Teacher 至掉球 (s) | 4.62 | 5.08 |
| 原时钟旧 Teacher 至投放 (s) | 5.16 | 5.62 |
| 新 Teacher 等待边界 | 1708 | 1771 |
| 新 Teacher 等待 TCP 起始→末期 (mm) | 120.52→115.24 | 129.32→125.05 |
| 新 Teacher 等待 XY 起始→末期 (mm) | 110.98→110.28 | 128.83→127.74 |
| 球 XY 最小安全余量 起始→末期 (mm) | -31.72→-26.21 | -50.80→-46.65 |
| 等待结束 | 5 s 超时 | 5 s 超时 |

原时钟新 Teacher 在实际区域外触发打开计数并掉球。等待版本参考保持闭合，逐步产生的控制使 TCP 误差略降，但底盘 XY 几乎不动，球始终未进入合法开口，两场最终均超时。这里仍显示旧 Teacher 的运动纠偏能力有实际任务价值，而新 Teacher 在固定目标下没有充分修正平移偏差。实际展开的曲线同时记录 base/参考位置与 yaw、速度指令、腿/轮/臂 SI 目标、TCP、球、篮筐几何、CONNECT anchor、jaw、frame、等待、Gate 等信号。

![场景741配对纠偏曲线](results/m1_teacher_recovery_reference_clock_audit/recovery_741.png)

![场景82配对纠偏曲线](results/m1_teacher_recovery_reference_clock_audit/recovery_82.png)

视频按共享快照后的实际物理时间并排播放两种时钟。终止后保持最后一个控制前姿态，状态文字显示真实终止类型。

[741 对照视频](results/m1_teacher_recovery_reference_clock_audit/recovery_741.mp4) · [82 对照视频](results/m1_teacher_recovery_reference_clock_audit/recovery_82.mp4) · [典型原始时间序列](results/m1_teacher_recovery_reference_clock_audit/representative/)

## 6. 正常完整出生回归

固定选择原本成功的 11、741、352、514（分别 1/2/3/4 球）。各 Teacher 与各时钟从出生执行完全任务，采用原 Teacher 的正常评估终止逻辑和 11100 步预算。

| Teacher / 时钟 | 完整任务 | 投放 | 额外等待 | 跌倒/数值异常 |
|---|---:|---:|---:|---:|
| 旧 / 原始 | 4/4 | 10 | 0 | 0 |
| 旧 / 自适应 | 4/4 | 10 | 0 | 0 |
| 新 / 原始 | 4/4 | 10 | 0 | 0 |
| 新 / 自适应 | 4/4 | 10 | 0 | 0 |

16 场共 79,124 个有效控制步。同 Teacher 下原始与自适应时钟每场总控制步数及逐步参考帧完全一致，前三个场景实际运动目标及 qpos 逐元素一致。514 的最后一个球由于提前截断未来参考，仍有小量运动差异（旧/新 qpos 最大绝对坐标差 0.00595/0.00293，运动目标各自最大绝对 SI 数值差 0.1673/0.1750）。两者均顺利完成所有球且无额外等待。更大规模正常任务的影响尚未知。26 项原有定向测试通过。

[完整出生逐场结果](results/m1_teacher_recovery_reference_clock_audit/normal.json) · [逐步回归差异](results/m1_teacher_recovery_reference_clock_audit/restore_detail.json) · [测试日志](results/m1_teacher_recovery_reference_clock_audit/tests.log)

## 7. 下一阶段建议

1. **优先基于旧 Teacher 开展针对性恢复能力比较与恢复状态覆盖验证。** 本轮真实 50–75 mm 偏离下旧 Teacher 有明显优势。先扩展独立 validation 的真实 Student 持球快照，在保持原始 PD、奖励和网络合同的条件下比较任务恢复成功率。如果后续需要增强 Teacher，优先从真实偏离状态构造物理 RSI，并衡量当前球合法释放和投放、接管后误差下降、正常出生成功率。对旧 Teacher 恢复能力的优势来源目前未知。
2. **将投放前时钟等待作为候选安全同步机制继续验证。** 本轮已证实它能避免相应区域外解约束，并允许具备足够纠偏能力的 Teacher 通过短等待后继续任务。正式集成的前提应是更广泛的 Teacher 恢复成功和正常出生回归，以及在同一时钟合同下重新验证 Student 自主 jaw 与数据采集标签。当前新 Teacher 的 8 个超时没有转为投放，证据不足以支持立即开始新一轮长期蒸馏。

## 8. 复现与数据

实际运行使用 seed 731、CUDA、逻辑 CPU 0–18 的偶数编号，环境 `go2_unilab`。源码新增 `scripts/m1_recovery_reference_clock.py`、`scripts/audit_m1_teacher_recovery_clock.py`、`scripts/render_m1_teacher_recovery_clock.py`。复现命令如下，输出目录按时间新建。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out="logs/m1_multiball/teacher_recovery_clock_$(date +%Y%m%d_%H%M%S)"
python -u scripts/audit_m1_teacher_recovery_clock.py \
  --output "$out" --adaptive-wait \
  --device cuda --seed 731 --wait-steps 250 --branch-steps 2000 \
  --normal-steps 11100 --cpus 0 2 4 6 8 10 12 14 16 18
python scripts/render_m1_teacher_recovery_clock.py \
  --run "$out" --output "$out/analysis"
python -m pytest -q tests/test_m1_command_latent.py \
  tests/test_m1_student_dagger.py tests/test_m1_tracking_validity.py
```

实际 run 的完整控制步数据与场景 XML 位于原实验目录，并在本机 `docs/results/m1_teacher_recovery_reference_clock_audit/raw/` 下保存硬链接。全部 296 条分支结果 JSON、快照、恢复检查、两场视频及四个代表性快照的全部五组物理时间序列入库。完整大体积 NPZ 约 353 MB，保留于本地以供复核。其余逐步数据可按上述命令重新生成。此次诊断没有执行模型优化更新。原始 checkpoint 保持在各自目录。

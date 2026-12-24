# M1 Teacher–Student 纠偏与运动 latent 审计

本轮实验回答 Teacher 是否能在旋转和抓取前偏离状态下闭环纠偏，以及 Student latent 是否保留 Teacher 的运动趋势、步态相位和纠偏能力。实验没有训练新模型，也没有修改 PD、奖励、参考时钟、抓取判据或正式部署接口。

## 实验合同

实验使用当前任务分支 `feat/sugarv2-m1-student` 和 `go2_unilab` 环境。旧 Teacher 的 SHA256 为 `bb883aec855d073188b04d56907ccac6561a671304811249e9fc95b7d9439bfa`，新 Teacher 的 SHA256 为 `2ddc9142df785e70f30e0e3e595c666e5160d5b45e5a69941c2b58f744d0eaf2`。新 Teacher 的实际路径是 `teacher_2/checkpoints/best_00033373/teacher.pt`，仓库中的 `teacher_2/best` 是指向该文件的符号链接。

八个共有 validation 场景为 `541, 11, 588, 741, 352, 82, 789, 514`。旧 Bank 和新 Bank 的 `record.json` 与 `episode.npz` SHA256 逐场一致。Controller、输入归一化、动作映射、PD 执行和辅助抓取合同都经过加载检查。每个 Student 的冻结 Decoder 与配对 Teacher 逐张量一致。完整记录见 [contract.json](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/teacher_student_latent_audit_20261224_170313/contract.json)。

`CommandLatentTeacher.encode()` 返回独立的 Command 和 `tanh` 后的 Reference latent。Reference latent 使用 10 个未来偏移 `(0, 1, 2, 3, 5, 8, 12, 18, 25, 35)`。Oracle 分支只把配对 Teacher latent 注入 Student 的冻结 Decoder，Student Jaw Head 仍使用 Student 自己的 latent，并且在每个控制步从当前实际状态实时计算。完整 Teacher 分支使用 `teacher_labels()` 的原始参考夹爪目标。

## 实验规模和快照精度

- 完整出生对照共 48 条分支，包含旧配对的 Student、Oracle Motion Latent 和旧 Teacher，以及新配对的 Student、Oracle Motion Latent 和新 Teacher。
- 同状态局部接管共 192 条分支。每个快照分别执行 Student、Oracle Motion Latent、旧 Teacher 和新 Teacher。旋转开始、旋转偏差、抓取前 TCP 偏差和抓取窗口均来自真实 Student 闭环。
- 原始逐控制步数据保存在 [birth](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/teacher_student_latent_audit_20261224_170313/birth) 和 [takeovers](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/teacher_student_latent_audit_20261224_170313/takeovers)。启动命令保存在 [command.sh](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/teacher_student_latent_audit_20261224_170313/command.sh)。
- qpos、qvel、History、Gate、上一实际 Motor23、球状态、CONNECT 约束和任务计时字段在恢复后逐字段检查。qpos、qvel、History、Gate、Motor23、CONNECT 和 packed state 的最大数值误差为 `2.38e-7`。检查结果见 [restore.json](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/teacher_student_latent_audit_20261224_170313/takeovers/restore.json)。
- 现有快照接口没有保存 MuJoCo 原生积分时钟和 solver warmstart。恢复后的原生时钟最大差异为约 `10.76 s`，轮地接触传感器会由恢复后的物理状态重新计算，4 行出现传感器差异。这个限制已保留在结果中，局部策略结论只使用共享 qpos、qvel、History、Gate 和控制状态的分支对照。

## 完整出生结果

| 配对和分支 | 完整任务 | 首次捕获 | 首次抬升 | 投放数 | 平均最小 TCP–球距离 | 旋转 yaw RMSE | 对角支撑占比 | 摆动召回率 | 四轮同时接触占比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧 Student | 6/8 | 6/8 | 6/8 | 12 | 33.7 mm | 3.15° | 0.107 | 0.149 | 0.437 |
| 旧 Oracle Motion Latent | 0/8 | 7/8 | 7/8 | 0 | 17.2 mm | 0.62° | 0.297 | 0.336 | 0.464 |
| 旧 Teacher | 7/8 | 7/8 | 7/8 | 17 | 18.1 mm | 0.57° | 0.317 | 0.360 | 0.422 |
| 新 Student | 2/8 | 8/8 | 8/8 | 9 | 8.4 mm | 4.86° | 0.389 | 0.417 | 0.291 |
| 新 Oracle Motion Latent | 8/8 | 8/8 | 8/8 | 20 | 8.4 mm | 0.18° | 0.727 | 0.771 | 0.100 |
| 新 Teacher | 8/8 | 8/8 | 8/8 | 20 | 8.4 mm | 0.18° | 0.727 | 0.771 | 0.101 |

这些步态指标来自实际轮地接触传感器和轮胎几何净空。对角支撑占比、摆动召回率和四轮同时接触占比只在参考 yaw 速度超过 `0.20 rad/s` 且参考计划包含摆动的旋转窗口统计。

新 Student 的首球捕获和抬升达到 8/8，但完整任务只有 2/8。失败原因是 2 次 `severe_tracking`、2 次 `assist_drop` 和 2 次 `grasp_end_timeout`。替换为 Teacher latent 后，完整任务恢复到 8/8，运动误差和步态统计与新 Teacher 基本一致。这是运动 latent 影响闭环行为的直接物理证据。

旧 Student 的完整任务为 6/8。旧 Oracle Motion Latent 将最小 TCP–球距离从 33.7 mm 降到 17.2 mm，yaw RMSE 从 3.15° 降到 0.62°，首捕获和首抬升分别达到 7/8，但 7 条分支发生 `assist_drop`，最终完整任务为 0/8。旧配对的 Oracle 结果说明运动 latent 能改善接近和步态，Jaw 时序、TCP 与夹爪的同步关系仍会独立决定最终任务结果。

## 同状态局部接管

局部接管在每个真实快照恢复后实时重构 History、Task、Command 和未来参考。旧配对的 27 条快照中，旧 Teacher 捕获 23/27，旧 Oracle 捕获 23/27，旧 Student 捕获 19/27。新配对的 21 条快照中，新 Teacher、Oracle 和 Student 都捕获 21/21，因为其中一部分快照已经接近有效捕获窗口。新 Student 的差异主要出现在旋转偏差形成后，旋转偏差快照的平均 yaw RMSE 为 1.75°，对应 Oracle 和新 Teacher 均为 0.45°左右。

在抓取前偏差快照中，旧配对的 Student 捕获 5/7，旧 Teacher 捕获 5/7，旧 Oracle 捕获 5/7。新配对的 Student、Oracle 和新 Teacher 在选中的 4 个快照中均完成捕获。局部结果主要用于观察短时真实运动响应，最终抓取能力以完整出生对照为准。

## 步态和 latent 诊断

完整出生旋转窗口显示，新 Teacher 和新 Oracle 的对角支撑占比约为 `0.727`，摆动召回率约为 `0.771`，四轮同时接触占比约为 `0.10`。新 Student 对应数值为 `0.389`、`0.417` 和 `0.291`。新 Student 的旋转 yaw RMSE 为 `4.86°`，新 Oracle 和新 Teacher 均为 `0.18°`。这与“Student 更倾向依靠轮子旋转而减少有效抬腿”的定性观察一致，并且来自实际接触和净空。

固定旋转输入诊断从 [fixed_inputs.pt](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/teacher_student_latent_audit_20261224_170313/fixed_inputs.pt) 读取 3,727 条 Student 策略样本。对每条样本寻找同一配对中不同控制时刻的最近 790D 归一化输入。旧配对最近邻的输入距离中位数和 90 分位数为 `10.20` 和 `15.66`，对应 Teacher latent RMS 差异中位数和 90 分位数为 `0.283` 和 `0.495`。新配对对应数值为 `4.28`、`8.77`、`0.204` 和 `0.470`。Teacher 动作差异同时出现在腿、轮和机械臂组，旧配对的原始动作 RMS 约为 `0.072 rad`、`1.02 rad/s` 和 `0.032 rad`，新配对约为 `0.071 rad`、`0.82 rad/s` 和 `0.032 rad`。

这些最近邻统计只说明相似的有限历史输入可能对应不同相位和 latent。它没有把输入直接视为不可区分，也没有把 latent MSE 作为运动能力判据。主要结论仍来自 Oracle latent 的真实物理闭环结果。

## 可视化

每个视频有 Student、Oracle Motion Latent、旧 Teacher 和新 Teacher 三列。图中包含轮腿净空、四轮接触时序、实际与参考 yaw 速度、latent 差异、腿部目标误差和 TCP–球距离。

- [新配对 episode 588 旋转开始视频](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/teacher_student_latent_audit_20261224_170313/visuals/episode_588_turn_start_snapshot_13.mp4) · [图表](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/teacher_student_latent_audit_20261224_170313/visuals/episode_588_turn_start_snapshot_13.png)
- [新配对 episode 741 旋转偏差视频](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/teacher_student_latent_audit_20261224_170313/visuals/episode_741_turn_deviation_snapshot_20.mp4) · [图表](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/teacher_student_latent_audit_20261224_170313/visuals/episode_741_turn_deviation_snapshot_20.png)
- [旧配对 episode 82 抓取前偏差视频](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/teacher_student_latent_audit_20261224_170313/visuals/episode_82_pregrasp_deviation_snapshot_40.mp4) · [图表](/home/yifeiy/ws_supermimic_sugarv2/logs/m1_multiball/teacher_student_latent_audit_20261224_170313/visuals/episode_82_pregrasp_deviation_snapshot_40.png)

## 技术判断

### 已验证事实

- 新 Teacher 在本轮旋转和抓取前偏差场景中具有真实闭环纠偏能力。完整出生为 8/8，局部旋转接管的 yaw 误差和步态接触统计接近其正常参考执行。
- 旧 Teacher 在相同类型的旧配对场景中也能恢复大多数状态，完整出生为 7/8。这个结果覆盖旋转和抓取前阶段，和此前只在持球状态得到的旧 Teacher `56/56` 恢复结果属于不同阶段。
- 新 Student 的冻结 Decoder 保留了新 Teacher 的运动能力。只替换运动 latent 后，8/8 完整任务、0.18°旋转 yaw RMSE、0.727 对角支撑占比和 0.771 摆动召回率均恢复到新 Teacher 水平。
- 新 Student 的当前失败主要由其生成的运动 latent 引起。它在首球捕获和抬升已经达到 8/8，但运输和旋转闭环的完整成功只有 2/8。
- 旧配对的 Oracle Motion Latent 改善了 TCP 接近和旋转运动，却出现 7 次辅助掉球。这表明保留 Student Jaw Head 后，运动和夹爪的同步仍然需要单独验证。

### 有数据支持的推测

- 新 Student Encoder 在旋转相位、腿部摆动和底盘纠偏之间形成了被平滑的运动输出。新 Student 的真实四轮接触比例高于新 Teacher，实际 yaw 误差明显更大，Oracle latent 可以在不改变 Student Jaw Head 的情况下恢复运动能力。
- 仅增加固定输入上的 latent 监督权重未必能解决这个问题。当前证据更接近部分可观测历史无法稳定确定完整运动模态，或者确定性 Encoder 在相位切换附近产生平均化输出。
- 新 Teacher 的正常参考和偏离恢复在本轮都强于旧 Teacher。此前持球偏离审计中的旧 Teacher 优势仍然说明 Teacher 训练分布和阶段覆盖会影响恢复能力，但不能直接推断本轮应优先重训 Teacher。

### 下一阶段建议

下一阶段优先研究 Student 的时序 latent 生成和相位连续性，同时保留冻结 Decoder 作为诊断基线。可在真实旋转窗口增加连续相位、运动组和闭环恢复指标，再比较带时序先验或多模态输出的 Encoder。旧配对的 Oracle 掉球结果要求同步分析 Student Jaw Head 与运动接近误差，不能只优化腿部 latent。

当前证据不支持直接重构为 CVAE、GRU 或 Transformer，也不支持现在解冻 Decoder。Teacher 训练分布仍值得后续单独做恢复状态覆盖实验，优先级低于先解决新 Student latent 生成问题。

## 代码和验证

新增诊断入口为 [audit_m1_teacher_student_latent.py](/home/yifeiy/ws_supermimic_sugarv2/scripts/audit_m1_teacher_student_latent.py)，可视化入口为 [render_m1_teacher_student_latent.py](/home/yifeiy/ws_supermimic_sugarv2/scripts/render_m1_teacher_student_latent.py)。本轮没有修改现有网络、权重或正式执行接口。

`python -m pytest -q tests/test_m1_student_dagger.py tests/test_m1_command_latent.py` 在 `go2_unilab` 环境中通过，结果为 20 passed。首次直接调用系统 `pytest` 时使用了仓库外的 Python 3.8，导致依赖导入失败，最终验证已改用环境内的 `python -m pytest` 并通过。

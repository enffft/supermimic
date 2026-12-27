# M1 CVAE Student 对齐与 Physical DAgger

2026-12-27 的 checkpoint 趋势复评和本地资产清理见 [能力趋势与保留清单](m1_cvae_student_training_trend.md)。部分历史路径已归档评测结果并清理本机权重。

2026-12-27，正式训练在 Block 535 触发五分钟迁移检查后暂停。随后从完整 checkpoint 续训至累计 60 分钟，完成 52,387,840 条有效转移及 25,580 次更新。固定 20 场复跑中，Best 完成 1 场、投放 9/50，Final 完成 3 场、投放 5/50。启动权重及 Block 535 均为 0 场、0 次投放。[续训及最终评测](#续训至累计-60-分钟)

本次蒸馏教师为 `cvae_teacher_rl_20261226_143320/final/teacher.pt`，SHA-256 为 `409c90706c39a862d6b0f98be37f868f377d2c1f8ed0ceea5c26671cd1301e35`。CVAE Final Teacher 在固定 20 场验证中完成 20/20 场、投放 50/50。[Teacher 实验报告](m1_cvae_teacher_training.md)

## 执行合同

Student 继承 790D → 512 → 256 → 128 → 128 的 CVAE Conditional Prior，使用 128D 输出的前 64 维，经 tanh 得到确定性 latent。继承同一个冻结 Action Decoder 与归一化缓冲区。自主 Jaw Head 沿用 854D → 128 → 1 结构，从新权重训练。Student 前向只读取 10×78D History、4D Task 和 6D Command。Posterior 和 Motion Decoder 不进入前向。

在线 Teacher 和物理标签生成使用实际状态下的 `encode_posterior(..., sample=False)`。腿、轮、臂采用 Teacher Decoder 的 SI 目标，夹爪采用当步实际执行的参考夹爪目标。两阶段优化使用原分组动作误差、0.1 倍确定性 latent MSE、夹爪误差。Teacher 与 Student Decoder 保持冻结。监督样本和 DAgger 期间均使用同一 PD、Motor23 映射与辅助抓取协议。

仿真 Task 的目标位置和 PLACE 模式使用仿真任务状态，Command 仍取当前参考时钟下的底盘速度和相对机体 TCP。该合同支持和历史 Student 同条件比较，真实机器人部署仍需另行提供目标估计、任务状态和指令来源。

## 数据与初始对齐

在 rolled Bank 的 800 个训练布局使用 CVAE Final 实际控制，产生 4,017,334 个有效物理转移、96,581 个 RSI 快照，覆盖全部 800 个训练布局和 99.63% 的参考区间。Teacher 完成 780/800 个出生回放，数值无效转移为零。每隔八个物理控制步从当前实际 History 采样，得到 502,156 条训练标签。独立验证的 20 个布局得到 12,601 条标签。两组标签均由当前 CVAE Final 重新生成。

用 AdamW、1e-4、batch 2048 完成 2,000 次固定标签更新。每 100 步在固定验证样本上比较动作及 latent，闭环比较使用 seed 731 的 541、588、352、789 四场。

| 固定验证样本 | 继承 Prior 与新 Jaw | 对齐 2,000 步 |
|---|---:|---:|
| Latent MSE | 0.92311 | 0.001010 |
| 腿目标 RMSE（rad） | 0.13311 | 0.00485 |
| 轮速目标 RMSE（rad/s） | 3.13681 | 0.10143 |
| 臂目标 RMSE（rad） | 0.11558 | 0.00289 |
| Jaw 目标 RMSE（mm） | 15.957 | 0.495 |

转向／篮筐对齐阶段轮速目标 RMSE 从 3.076 降至 0.082 rad/s，携球运输／对齐阶段从 3.798 降至 0.080 rad/s。出生闭环四场首秒 TCP RMSE 从 415–420 mm 降至 2.9–14.9 mm。持续执行时四场仍在抓取前因严重跟踪偏差终止，因此追加了同状态诊断和小规模真实偏离标签校正。

32 环境短测从初始对齐 Best 开始，24 个 block 采集 6,144 条有效转移，执行 96 次梯度更新。完整恢复后再运行 2 个 block，累计 6,656 条有效转移。两段均无数值无效转移，冻结权重逐张量比对通过。定向回归 51 项通过，另外对初次对齐启动时发现的误差汇总错误做了专项回归。

[RSI 清单](results/m1_cvae_student_dagger/pool_manifest.json) · [初始对齐曲线数据](results/m1_cvae_student_dagger/alignment_training.jsonl.gz) · [四场开发集](results/m1_cvae_student_dagger/alignment_development.json) · [短测恢复摘要](results/m1_cvae_student_dagger/smoke_summaries.json)

## 对齐闭环诊断

从相同出生状态，仅替换运动 Decoder 使用的 latent 为当前 Teacher Posterior，Jaw 继续用 Student 在本分支实时生成的 Prior latent。四场全部进入 45 mm 捕获范围，最小 TCP 距离 5.0–13.3 mm。具有转向样本的三场 yaw RMSE 从 11.9–20.3° 降至 0.13–0.21°。四场仍在抓取窗口超时，窗口末段自主 Jaw 开度约 48 mm，参考标签已到约 27.5 mm，合法捕获几何帧数均为零。这个对照支持运动和夹爪两个闭环问题。[分支日志及逐场结果](results/m1_cvae_student_dagger/alignment_oracle_motion_diagnostic.json)

追加的 128 环境有界校正使用普通 Replay 和相同损失，零 Teacher 动作执行概率。500 个 block 获得 512,000 条有效在线监督，完成 2,000 次更新。布局 541 从严重跟踪终止推进至抓取超时，首球最小 TCP 距离从 326.5 mm 降至 90.7 mm，四场仍无捕获。随后从该短跑的 Best 出发进行最后 1,000 步监督对齐，每批等量采样名义 Teacher 标签和同一 Teacher 给实际偏离状态生成的 Replay 标签。这个混合仅用于对齐阶段。[有界校正摘要](results/m1_cvae_student_dagger/alignment_correction_summary.json) · [混合对齐日志](results/m1_cvae_student_dagger/alignment_mixed_training.jsonl.gz)

## 运行记录

运行根目录为 `logs/m1_multiball/cvae_student_20261227_165215`。使用 `go2_unilab`，并设置 `PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"`、`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1` 和 `MKL_NUM_THREADS=1`。

[完整运行及复跑命令](results/m1_cvae_student_dagger/commands.md) · [训练与验证数据清单](results/m1_cvae_student_dagger/alignment_data_manifest.json)

混合对齐的固定验证 Best 为第 800 步，四场闭环排序也选出同一权重。布局 541 首球最小 TCP 距离达到 12.4 mm，并完成自主捕获和抬升，随后掉球。其余三场因严重跟踪偏差终止。混合对齐选择的权重比初始对齐多完成一次抬升，仍需通过在线训练改善连续闭环能力。初始对齐、短程校正和混合对齐合计执行 5,000 次更新。[混合对齐四场逐场结果](results/m1_cvae_student_dagger/alignment_mixed_development.json)

正式 DAgger 从 `alignment_mixed/best.pt` 启动。配置为 1,024 环境、60 分钟、每 block 采集 8 步并更新 4 次、batch 2048、Replay 容量 131072、Recent 0.5、LR 1e-4、Teacher 执行概率 0、每 5 分钟闭环评估。沿用出生、Uniform RSI、Difficult RSI 的 30%／30%／40% 配比和普通 Replay。这次启动额外启用了现有的 `--migration-check-minutes 5`，复用早期迁移检查作为停止条件。

## 五分钟迁移检查与实际退出

启动于北京时间 17:11，五分钟检查与保存完成后主动退出。实际累计 535 blocks、4,382,720 条有效物理转移、2,140 次梯度更新，数值无效转移和非有限梯度均为零。

| 四场开发集 | 启动 | Block 535 |
|---|---:|---:|
| 首球捕获／抬升 | 1／1 | 0／0 |
| 完整任务／投放 | 0／0 | 0／0 |
| 平均参考覆盖率 | 22.17% | 13.41% |
| 严重跟踪终止 | 3 | 0 |
| 抓取窗口超时 | 0 | 4 |

覆盖率下降来自布局 541。启动时该局抬球后掉球，覆盖 61.1% 的参考。Block 535 首球抓取超时，仅覆盖 26.0%。其余三场参考时钟推进幅度基本相同，但由严重跟踪判据终止变成了等到抓取超时。开发集首球捕获为零且覆盖率下降，故命中既有迁移检查的退出条件。我在启动时选择启用这项硬停条件，它用四场开发集和一个早期检查点截断了原定训练预算。

`train/best.pt` 对应 Block 0，与 `alignment_mixed/best.pt` 的模型张量完全一致。停止前已写入 `train/checkpoint_00000535/student.pt` 和完整 `state.pt`，`train/latest` 指向该目录。进程在最终导出之前退出，未产生 `train/final.pt`。Block 535 的冻结 Decoder 与启动权重逐张量一致。[启动四场](results/m1_cvae_student_dagger/development_block0.json) · [Block 535 四场](results/m1_cvae_student_dagger/development_block535.json) · [迁移检查](results/m1_cvae_student_dagger/migration_check.json) · [运行汇总](results/m1_cvae_student_dagger/run_summary.json) · [权重及完整恢复点路径与哈希](results/m1_cvae_student_dagger/checkpoints.json)

![对齐、在线训练及迁移检查曲线](results/m1_cvae_student_dagger/training_curves.png)

[完整 stdout 日志](results/m1_cvae_student_dagger/train.log) · [逐 block 指标 CSV](results/m1_cvae_student_dagger/training_blocks.csv) · [原始训练 JSONL 压缩包](results/m1_cvae_student_dagger/training.jsonl.gz) · [测试日志](results/m1_cvae_student_dagger/tests.log)

## 启动权重与五分钟 checkpoint 复跑

和最新 CVAE Teacher 使用同一批 20 个布局、同一参考、实际控制合同和仿真成功判据。全部 Student 均执行自主夹爪，只接受 History、Task 和 Command。Teacher 行复用已保存的同场评估。历史 Student 为确定性配对 Best5220，其历史 100 场结果与本表使用不同样本数。

| 指标 | CVAE Final Teacher | 历史 Student Best5220 | CVAE Student 启动／Best | CVAE Student Block 535 |
|---|---:|---:|---:|---:|
| 完整任务 | 20/20 | 13/20 | 0/20 | 0/20 |
| 投放 | 50/50 | 34/50 | 0/50 | 0/50 |
| 首球 TCP 进入 45 mm | 20/20 | 18/20 | 5/20 | 5/20 |
| 首球捕获 | 20/20 | 18/20 | 4/20 | 4/20 |
| 首球抬升 | 20/20 | 18/20 | 3/20 | 4/20 |
| 首球完成投放 | 20/20 | 18/20 | 0/20 | 0/20 |
| 跌倒／掉球 | 0／0 | 0／0 | 0／2 | 0／0 |
| 严重跟踪终止 | 0 | 0 | 18 | 5 |
| 抓取窗口超时 | 0 | 4 | 0 | 15 |
| 平均参考覆盖率 | 99.95% | 84.11% | 18.77% | 16.83% |
| TCP RMSE（mm） | 8.00 | 38.75 | 116.89 | 101.78 |
| 底盘 XY RMSE（mm） | 7.02 | 34.18 | 78.38 | 82.42 |
| 底盘 yaw RMSE（°） | 0.186 | 2.107 | 4.310 | 3.658 |

主要失败阶段发生了变化。Block 535 在布局 741、840、136 新增了首球抬升，仍能在 103 抬升，失去了在 541 和 11 的抬升。严重跟踪终止减少、抓取窗口超时增多，同时参考覆盖率下降。两个早期 checkpoint 均未完成从抓取、运输到投放的全流程。表中的 RMSE 是各回放实际执行前缀的逐场平均，终止时刻和球数进度不同会影响比较。

[Teacher 逐场](results/m1_cvae_student_dagger/validation_teacher.json) · [历史 Student 逐场](results/m1_cvae_student_dagger/validation_historical.json) · [启动权重逐场](results/m1_cvae_student_dagger/validation_best.json) · [Block 535 逐场](results/m1_cvae_student_dagger/validation_block535.json) · [汇总数据](results/m1_cvae_student_dagger/validation_summary.json)

### 旋转片段与回放

用布局 541、588、514 的实际 MuJoCo 接触和轮胎几何净空统计步态。只在参考有摆动计划且命令 yaw 速度至少 0.20 rad/s 的控制步统计支撑比例。各策略实际到达的参考帧不同，应连同分母读数。

| 指标 | CVAE Final Teacher | 历史 Student | CVAE Student 启动／Best | CVAE Student Block 535 |
|---|---:|---:|---:|---:|
| 达到的旋转步态帧 | 3,223 | 1,155 | 364 | 219 |
| 转向 yaw RMSE（°） | 0.10 | 2.66 | 3.59 | 2.22 |
| 对角支撑比例 | 71.1% | 6.7% | 45.1% | 28.8% |
| 摆动召回 | 73.5% | 10.1% | 17.3% | 30.4% |
| 四轮接地比例 | 14.9% | 50.9% | 29.1% | 26.5% |

两段视频并排展示 Teacher、启动权重及 Block 535 的实际执行，Student 结束后停在末帧。541 展示启动权重捕获后掉球、Block 535 转为抓取超时。741 展示 Block 535 从启动阶段的严重跟踪终止推进到首球抬升，随后仍终止于严重跟踪。

[步态统计](results/m1_cvae_student_dagger/gait_summary.json) · [布局 541 视频](results/m1_cvae_student_dagger/episode_541.mp4) · [布局 741 视频](results/m1_cvae_student_dagger/episode_741.mp4)

## 续训至累计 60 分钟

在北京时间 17:56 从 Block 535 的 `state.pt` 恢复 Student、优化器、Replay、RSI、仿真状态、History、随机数及训练计数，保留原 Teacher、训练布局、超参数及五分钟开发集评估。恢复时将 `--migration-check-minutes` 设为 0。续训产物保存在目录 `logs/m1_multiball/cvae_student_20261227_165215/train_to_60_20261227_175623`。

训练在 Block 6395 到达 60 分钟，包含末次评估及保存的累计耗时为 60.36 分钟。两段合计 52,387,840 条有效转移、25,580 次更新，无数值无效转移或非有限梯度。Best 按四场开发集排序选于 Block 5349（约第 50.3 分钟），Final 为 Block 6395。两者的冻结 Decoder 都与 Block 0 逐张量一致。

| 累计时间 | 首球捕获／抬升 | 完整任务 | 投放 |
|---|---:|---:|---:|
| 约 5 分钟，恢复点 | 0／0 | 0/4 | 0/10 |
| 约 25 分钟 | 3／3 | 0/4 | 0/10 |
| 约 35 分钟 | 4／4 | 0/4 | 0/10 |
| 约 40 分钟 | 2／2 | 0/4 | 2/10 |
| 约 50 分钟，Best | 4／4 | 1/4 | 3/10 |
| 约 60 分钟，Final | 2／2 | 1/4 | 2/10 |

四场开发集中，首次投放出现在约第 40 分钟，首次完整成功出现在约第 50 分钟。五分钟的退出结果遗漏了随后出现的抓取、抬升和投放改善。训练后半段的开发集表现仍有明显波动。

![累计 60 分钟训练曲线](results/m1_cvae_student_dagger/continuation/training_curves.png)

[开发集全集](results/m1_cvae_student_dagger/continuation/development_curve.json) · [累计运行指标](results/m1_cvae_student_dagger/continuation/run_totals.json) · [逐 Block CSV](results/m1_cvae_student_dagger/continuation/training_blocks.csv) · [续训 JSONL 压缩包](results/m1_cvae_student_dagger/continuation/training.jsonl.gz) · [续训日志](results/m1_cvae_student_dagger/continuation/train.log) · [实际恢复命令](results/m1_cvae_student_dagger/continuation/resume.command.sh) · [Best、Final 与完整恢复点](results/m1_cvae_student_dagger/continuation/checkpoints.json)

### Best 和 Final 固定 20 场验证

两组均和早期权重使用同一批 20 个布局与实际任务合同，Student 自主控制夹爪。四场开发评估和 20 场复跑使用不同批量，报告分别保留两套结果。Best 的命名依据四场开发集，20 场复跑仅用于对照。

| 指标 | CVAE Final Teacher | 历史 Student Best5220 | CVAE Student 启动 | CVAE Student Block 535 | CVAE Student Best 5349 | CVAE Student Final 6395 |
|---|---:|---:|---:|---:|---:|---:|
| 完整任务 | 20/20 | 13/20 | 0/20 | 0/20 | 1/20 | 3/20 |
| 投放 | 50/50 | 34/50 | 0/50 | 0/50 | 9/50 | 5/50 |
| 首球 TCP 进入 45 mm | 20/20 | 18/20 | 5/20 | 5/20 | 16/20 | 11/20 |
| 首球捕获 | 20/20 | 18/20 | 4/20 | 4/20 | 16/20 | 11/20 |
| 首球抬升 | 20/20 | 18/20 | 3/20 | 4/20 | 13/20 | 11/20 |
| 首球投放 | 20/20 | 18/20 | 0/20 | 0/20 | 9/20 | 5/20 |
| 跌倒／掉球 | 0／0 | 0／0 | 0／2 | 0／0 | 0／1 | 0／4 |
| 平均参考覆盖率 | 99.95% | 84.11% | 18.77% | 16.83% | 38.09% | 33.97% |
| TCP RMSE（mm） | 8.00 | 38.75 | 116.89 | 101.78 | 77.52 | 64.82 |
| 底盘 XY RMSE（mm） | 7.02 | 34.18 | 78.38 | 82.42 | 49.92 | 50.00 |
| 底盘 yaw RMSE（°） | 0.186 | 2.107 | 4.310 | 3.658 | 5.299 | 3.176 |

Best 的完整成功为布局 740，另有八个多球布局完成了首球投放。Final 完成了 541、11、103 三个单球布局，并在 789、514 两个多球布局完成首球投放。Best 和 Final 完成的多球任务均为 0/15。Best 的首球抓取覆盖和总投放更高，Final 的完整成功更多。两者均低于历史 Student 的 13/20、34/50。RMSE 为实际回放前缀的逐场平均，应结合终止原因和参考覆盖率使用。

Best 的终止分布为严重跟踪 10 场、抓取超时 4 场、安全抬升超时 4 场、掉球 1 场、完成 1 场。Final 为抓取超时 11 场、掉球 4 场、完成 3 场、严重跟踪 1 场、篮筐朝向超时 1 场。继续训练改善了首球进入捕获范围、抓取和投放，后续球的完整控制尚未建立。[Best 逐场](results/m1_cvae_student_dagger/continuation/validation_best.json) · [Final 逐场](results/m1_cvae_student_dagger/continuation/validation_final.json) · [汇总数据](results/m1_cvae_student_dagger/continuation/validation_summary.json)

### 旋转步态

| 三场实际回放中的旋转步态指标 | Teacher | Best 5349 | Final 6395 |
|---|---:|---:|---:|
| 到达的旋转步态帧 | 3,223 | 1,544 | 954 |
| 转向 yaw RMSE（°） | 0.10 | 10.47 | 4.34 |
| 对角支撑占比 | 71.1% | 28.8% | 46.4% |
| 摆动召回 | 73.5% | 17.5% | 26.9% |
| 四轮接地占比 | 14.9% | 42.6% | 28.0% |

三个布局的实际执行长度各异。Best 对这些场景的转向参考覆盖更长，Final 的实际对角支撑和摆动召回更高。两者在所到达帧上的摆动召回均明显低于 Teacher。进一步按布局、目标球和参考帧对齐首次到达的 866 个共同步态帧，Teacher、Best、Final 的转向 yaw RMSE 分别为 0.11°、11.27°、3.73°，对角支撑占比分别为 71.2%、25.8%、45.4%。[步态明细](results/m1_cvae_student_dagger/continuation/gait_summary.json)

两段同步实际回放分别展示 Best 在 740 成功与 Final 在 541 成功。教师和 Student 轨迹均来自真实 MuJoCo 闭环。提前终止的策略停在末帧。[布局 740 视频](results/m1_cvae_student_dagger/continuation/episode_740.mp4) · [布局 541 视频](results/m1_cvae_student_dagger/continuation/episode_541.mp4)

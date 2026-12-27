# M1 CVAE Student 固定专家池与在线 DAgger 续训

实验从 CVAE Student Best5349 的完整状态出发，在原在线 DAgger 上增加固定专家数据。固定 20 场沿用 rolled Motion Bank 的 validation 分割，seed 731，每种球数五场。历史基准见 [CVAE Teacher](m1_cvae_teacher_training.md)、[原 Student 蒸馏](m1_cvae_student_dagger.md) 和 [原 60 分钟趋势](m1_cvae_student_training_trend.md)。

## 数据与训练合同

重新回放完整的 800 个训练布局和 20 个验证布局。使用 CVAE Final Teacher，SHA-256 为 `409c90706c39a862d6b0f98be37f868f377d2c1f8ed0ceea5c26671cd1301e35`。真实 MuJoCo 回放在每个控制时刻用实际 History、Task、Command 和 Future Reference 生成确定性 Posterior latent、腿轮臂动作及 reference jaw；每八步保留一条标签，同步保存该步的参考帧、球序、动作和阶段。训练集仅保留合法完成整场任务的轨迹，20 场固定验证回放独立保存。

| 每场球数 | 完成／采集场次 | 首球行数 | 第二球 | 第三球 | 第四球 |
|---|---:|---:|---:|---:|---:|
| 1 | 200/200 | 36,309 | — | — | — |
| 2 | 200/200 | 46,570 | 55,932 | — | — |
| 3 | 192/200 | 44,522 | 50,535 | 54,710 | — |
| 4 | 188/200 | 43,626 | 50,249 | 47,685 | 55,003 |

训练集回放共 4,017,334 个物理转移，成功场次 780/800，固定池保留 485,141 条。四球布局第四球包括 434 条抓取、255 条抬升、9,182 条运输及 171 条投放阶段样本。验证集 20/20 完成，保留 12,601 条。两组回放记录的非法物理转移均为 0。原 RSI 池独立提供出生、Uniform RSI、Difficult RSI，沿用 30%／30%／40% 及原严重偏离终止。

专家池从按样本计的只读分片均匀抽样，每批固定 1,024 条专家样本和 1,024 条在线样本。在线半批各有 512 次 Recent 与全环抽样。在线交互由 Student 执行，Teacher 实时生成纠偏标签。恢复合同校验 Teacher、Controller、输入、Motion Bank、分片哈希和混采比例，且保留独立专家采样器状态。

Student 仍以 790D History、Task 和 Command 输入 Conditional Prior，使用 `tanh(mu_prior)`、冻结 Action Decoder 和自主 Jaw Head。只优化 Conditional Prior 与 Jaw Head，损失保持 `L_action + 0.1 × L_latent + L_jaw`。Teacher、PD、Motor23、参考时钟和辅助抓取协议沿用源实验。Command 仍由仿真参考接口提供，其中包括参考底盘速度与机体坐标系 TCP 目标。Task 使用仿真真实目标相对位置，抓取仍依赖辅助物理协议。

[专家池清单与逐阶段覆盖](results/m1_cvae_student_expert_replay/expert_manifest.json) · [采集日志](results/m1_cvae_student_expert_replay/expert_collection.jsonl) · [定向回归](results/m1_cvae_student_expert_replay/tests.log)

## 恢复验证与正式配置

54 项定向回归通过。完整恢复短测使用原 1,024 环境合同，在 Best5349 上更新两个 block，再从混采 checkpoint 恢复并更新一个 block。源与首次恢复的 128 条固定输入输出逐张量相同，Student、Optimizer、Online Replay、随机数和关键物理状态及 History 一致。二次恢复核验新增专家采样器，训练入口在每个保存点逐张量核对冻结 Teacher 和 Decoder。短测每次更新都是 1,024 条专家和 1,024 条在线数据，执行 Teacher 动作的在线步数为 0。

正式运行从原 Best5349 独立恢复。源累计 3,019.443 秒，本轮上限为累计 80.324 分钟。每 block 采集 8 步并更新 4 次，batch 2,048，Online Replay 容量 131,072，recent 比例 0.5，AdamW 学习率 1e-4，每五分钟闭环评估四场。Best 按原开发集闭环排序选取，依次比较完整成功、投放、抬升和覆盖修正跟踪指标。

[短测逐项核验](results/m1_cvae_student_expert_replay/smoke_checks.json) · [实际启动、评测和复跑命令](results/m1_cvae_student_expert_replay/commands.md)

## 续训与固定专家验证集

正式更新在累计 80.328 分钟结束，相对源状态增加 30.004 分钟。末次评估及保存后累计 80.649 分钟。完成 3,122 个 block、12,488 次更新和 25,575,424 条有效在线转移。训练日志记录 0 次非法物理转移、0 次 Teacher 动作执行。所有更新的采样配比均为 1,024／1,024。四场开发集在累计 55、60、65、70、75、80 分钟的投放数分别为 2、3、3、3、1、3，Final 投放 2 球。起点投放 3 球。所有开发集评估的第二球投放均为 0。

![固定专家与在线监督损失及四场闭环趋势](results/m1_cvae_student_expert_replay/training.png)

Expert 行为与 latent 损失持续下降。Online 行为与 latent 损失在各自初始量级附近波动。在线状态由持续变化的 Student 产生，Online Loss 对应的输入分布也随之变化。

| 固定验证集全部 12,601 条 | Best5349 | 混训 Best8467 | 混训 Final8471 |
|---|---:|---:|---:|
| Latent MSE | 0.011208 | 0.000914 | 0.000968 |
| 腿部动作 RMSE（rad） | 0.01929 | 0.00543 | 0.00548 |
| 轮速动作 RMSE（rad/s） | 0.24458 | 0.09993 | 0.10216 |
| 机械臂动作 RMSE（rad） | 0.00723 | 0.00289 | 0.00362 |
| Jaw 目标 RMSE（mm） | 0.386 | 0.102 | 0.069 |

Best 在转向及对准样本上的 latent MSE 从 0.01596 降到 0.000969，持球运输及对准样本从 0.01217 降到 0.000763。固定专家状态上的正常运动和动作拟合得到改善。

[开发集及固定专家评估曲线](results/m1_cvae_student_expert_replay/development_curve.json) · [逐 Block 损失](results/m1_cvae_student_expert_replay/training_blocks.csv) · [训练统计](results/m1_cvae_student_expert_replay/training_statistics.json)

## 固定 20 场物理闭环

| 指标 | Best5349 | 混训 Best8467 | 混训 Final8471 |
|---|---:|---:|---:|
| 完整任务 | 1/20 | **4/20** | 1/20 |
| 总投放 | 9/50 | **13/50** | 10/50 |
| 首球捕获／抬升／投放 | 16／13／9 | **18／18／13** | 15／13／10 |
| 第二球到达／捕获／抬升 | 8／4／3 | 9／0／0 | 9／0／0 |
| 第二球投放 | 0/15 | 0/15 | 0/15 |
| 跌倒／掉球 | 0／1 | 0／5 | 0／1 |
| 严重跟踪终止／抓取超时 | 10／4 | 8／3 | 8／8 |
| 底盘 XY RMSE（mm） | 49.92 | 49.42 | 48.96 |
| 底盘 yaw RMSE（°） | 5.30 | 3.96 | 3.91 |
| TCP RMSE（mm） | 77.52 | 74.10 | 71.35 |
| 旋转 yaw RMSE（°） | 10.38 | 7.22 | 7.94 |
| 旋转对角支撑占比 | 31.1% | 25.8% | 21.6% |
| 计划摆动召回 | 25.8% | 27.8% | 26.8% |
| 旋转四轮同时接地 | 41.8% | 38.8% | 40.8% |

XY、整体 yaw 和 TCP 是各场 RMSE 的算术平均。旋转 yaw 按命令角速度绝对值至少 0.20 rad/s 的有效步汇总。支撑及摆动统计限于其中参考计划有摆动的物理步，三组分母分别为 7,320、8,394、7,248 步。摆动需要 MuJoCo 无轮地接触且轮胎几何净空超过 3 mm。各策略到达的参考帧不同，步态统计描述各自实际执行过的片段。

混训 Best 的四场完整成功均为单球布局。首球抬升从 13 场增加到 18 场，投放净增 4 球，掉球也从 1 场增至 5 场。Best 的 9 场第二球尝试中，8 场因严重跟踪偏差终止，1 场因抓取超时终止。Final 的 9 场第二球尝试中，6 场因严重跟踪偏差终止，3 场因抓取超时终止。两组都停在第二球捕获之前，第三及第四球的 Student 闭环仍未得到验证。

本次 50/50 混采改善了固定专家状态上的动作匹配，Best 也提高了首球成绩。首球增益在 Final 回落，第二球捕获从源策略的 4 场降至两版权重的 0 场。这组结果没有验证持续多球能力的提升。历史 Best5220 在同批布局完成 13/20、投放 34/50，当前 CVAE Final Teacher 达到 20/20、50/50。

[汇总及步态统计](results/m1_cvae_student_expert_replay/validation_summary.json) · [Best5349 逐场](results/m1_cvae_student_expert_replay/validation_source.json) · [混训 Best 逐场](results/m1_cvae_student_expert_replay/validation_best.json) · [混训 Final 逐场](results/m1_cvae_student_expert_replay/validation_final.json)

两段视频均从出生跟到实际终止。四球布局 929 的首球投放由 0 增至 1，随后严重跟踪终止。布局 789 中，源策略投放首球，混训 Best 在首球抓取超时。[布局 929 并排视频](results/m1_cvae_student_expert_replay/episode_929.mp4) · [布局 789 并排视频](results/m1_cvae_student_expert_replay/episode_789.mp4)

## 本地权重与播放

新运行目录为 `logs/m1_multiball/cvae_student_expert_20261227_202544`。

| 权重 | 策略文件 | 完整恢复文件 |
|---|---|---|
| 混训 Best8467 | `train/best.pt` | `train/checkpoint_00008467/state.pt` |
| 混训 Final8471 | `train/final.pt` | `train/checkpoint_00008471/state.pt` |

```bash
logs=logs/m1_multiball
out="$logs/cvae_student_expert_20261227_202544"
python -u scripts/m1_student_dagger.py play \
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
  --clean "$logs/phase_replay_teacher_20261221_193804/rolled_bank" \
  --device cuda --seed 731 --checkpoint "$out/train/best.pt" \
  --split validation --episode-id 929
```

[源及新权重路径和 SHA-256](results/m1_cvae_student_expert_replay/checkpoints.json) · [运行汇总](results/m1_cvae_student_expert_replay/run_summary.json)

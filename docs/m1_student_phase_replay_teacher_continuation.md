# M1 Student 阶段感知 Replay 与 Teacher 续训

实验目录为 `logs/m1_multiball/phase_replay_teacher_20261221_193804/`，起点为 `c52d31c` 对应专项审计。

## Student 对照

从 `student_dagger_formal_20261221_144416/train/checkpoint_00005220/state.pt` 完整恢复两路训练。Teacher 为原 C final，冻结 Decoder、Actor 动作合同、PD、辅助夹取及自主 Jaw 沿用原实验。两路均为 1024 env、8 步采集、4 次 2048 样本更新、LR 3e-4、Replay 131072、Teacher 执行概率 0、30/30/40 RSI。每路精确追加 131 Block、524 次优化更新、1,073,152 个实际控制转移。使用固定 seed 731，每种球数取四个 validation 布局，覆盖原四个开发场景。

Replay 记录控制前真实 gate 对应阶段、球序、当前 reference frame、grasp_start/safe_lift/release 相对帧及三个窗口标记。抓取窗口覆盖抓取开始前 50 帧至抓取结束，抬升和释放各采用事件前后 25 帧。等待中的重复参考帧按 clip、target、frame 的重复数倒数加权，专项样本无放回抽取，两个专项集合之间排除已用行。专项不足时剩余配额自动交还原近期/全池采样。Loss 沿用 Action + 0.1 Latent + Jaw，日志另保存各阶段的逐批损失和样本计数。

原 collection contract 2 到 3 的显式迁移仅增加采样合同字段，新元数据对旧数据赋予未知阶段/球序及全 false 专项标记。严格比较其余全部合同，保留原 ring、优化器、物理状态、观测历史、随机数和困难统计。A 专项比例 0，B 为 .10/.05。两组起点评估一致。34 项定向和回归测试通过。[测试日志](results/m1_student_phase_replay_teacher_continuation/tests.log)

| 固定 16 场验证 | 原 Best 起点 | A 普通采样 | B 阶段感知 |
|---|---:|---:|---:|
| 完整任务成功 | 12 | 4 | 9 |
| 投放 | 26 | 18 | 25 |
| 首球捕获 | 14 | 11 | 11 |
| 首球抬升 | 14 | 10 | 11 |
| 跌倒 | 0 | 0 | 0 |
| 腿 RMSE rad | .05601 | .05261 | .05537 |
| 臂 RMSE rad | .01585 | .02436 | .01806 |
| TCP RMSE mm | 38.10 | 42.09 | 40.41 |
| 机身 XY RMSE mm | 33.76 | 36.41 | 29.47 |

A 再现此前 Best 到 Final 的退化。B 明显缓解该退化，但仍未保持起点的完整成功数，原 Best 继续作为正式 Student；B 的完整末期状态留作进一步短程比较候选。两组均无数值无效转移。

| 实际 SGD 样本占比 | A | B |
|---|---:|---:|
| 未知历史阶段 | 2.87% | 2.42% |
| 接近 | 14.70% | 19.29% |
| 转向 | 12.72% | 10.62% |
| 抓取 | 1.10% | 4.23% |
| 抬升 | .39% | .66% |
| 运输 | 20.85% | 19.12% |
| 对准 | 36.20% | 32.65% |
| 投放 | .38% | .71% |
| 撤离 | 10.79% | 10.30% |

B 的专项每批平均 205 个抓取窗口和 102 个抬升/释放窗口样本，配额 100% 达成，专项内均为不同 ring 行。平均样本年龄分别 61209 和 61869 个转移。窗口覆盖动作前后的相邻阶段，专项配额和单一 phase 比例口径不同。

训练中抓取窗口内未持球且合法的转移数，A 为 32327，B 为 29978。TCP 半径通过数为 17792/17398，比例 55.04%/58.04%。半径、夹缝、闭合同时成立 422/427 次，比例 1.31%/1.42%。该指标来自训练混合 RSI 的实际执行，完整出生能力以上表为准。

固定输入回归使用原 Best ring，根据参考事件重建窗口，历史 gate 缺失，因此此分组仅用于同一输入的回归诊断。抓取、抬升、释放的样本数分别 5135、4134、3212。

| 固定输入窗口 Action MSE | 起点 | A | B |
|---|---:|---:|---:|
| 抓取 | .00021457 | .00027680 | .00021914 |
| 抬升 | .00017222 | .00020619 | .00017871 |
| 释放 | .00026514 | .00028007 | .00027094 |

抓取窗口中 A 的误差上升约 29.0%，B 上升约 2.1%。同窗口 Jaw MSE 起点 .00038177、A .00044771、B .00039367。结果支持关键阶段专项采样能保持已有模仿能力。完整 16 场结果及训练实际采样/损失、固定输入数据见 [Student 对照汇总](results/m1_student_phase_replay_teacher_continuation/student_comparison.json)。

可恢复权重为本实验 `student_A/checkpoint_00005351/state.pt`、`student_B/checkpoint_00005351/state.pt`，原 Best5220 保留。

## Teacher 续训与 Motion Bank

阶段 1 从 C 的 `checkpoints/block_00027627` 完整恢复。阶段 2 从阶段 1 的 Best（block 31137）跨 Motion Bank 初始化。两段各追加约 60 分钟，包含周期评估及保存。原 C 使用 tracking 排序，本次按任务成功、投放和跟踪误差选择 Best。原四场开发集用于选模，固定 20 场 validation 用于独立对照。

| 指标 | 阶段 1 原 Motion Bank | 阶段 2 滚动 Motion Bank |
|---|---:|---:|
| 实际新增时长 | 60.61 min | 60.61 min |
| 新增真实有效转移 | 7,188,480 | 7,680,000 |
| 新增 Actor 更新 | 3,510 | 3,450 |
| 新增 WM 更新 | 14,040 | 14,972 |
| 新增 Critic 更新 | 70,200 | 69,000 |
| 无效物理转移 | 0 | 0 |
| Best block | 31137 | 33373 |
| Final block | 31137 | 34887 |
| 四场开发集 Best 完整成功及投放 | 4/4，10 球 | 4/4，10 球 |

Teacher 使用 tracking_only_v1、bootstrap 0、纯 PD、辅助抓取、参考夹爪、2048 env、50 Hz、Replay 512、H8/H32、WM/Actor batch 2048/4096、micro 2048/1024，WM/Actor/Critic 学习率 2e-4/6e-5/2e-4，每次 Actor 更新对应 20 次 Critic 更新。OU 为 .045/1.35/.045/0，相关系数 .95，使用 Inductor all 和 pageable transfer。两阶段使用同一串行脚本，每五分钟评估并保存完整 checkpoint。学习率、噪声、动作合同和归一化来自 C 的既有配置。[训练参数与执行命令](../scripts/run_m1_teacher_continuation.sh)

### 滚动数据及恢复合同

生成器按原 multiball YAML 生成每种球数 50 条合格新参考。索引纳入的 231 次尝试中通过 200 条，拒绝 31 条，包括碰撞 7、布置间距 8、轮腿工作区 16。生成耗时共 432.04 秒，另有并行在途结果保存在本地归档。新轨迹通过 seed、几何指纹与文件哈希查重。阶段 1 Best 对 800 条原训练布局完整出生复播，774 条成功。从各球数类别的低误差成功参考中替换 50 条，保留 600 条旧训练参考及全部 200 条原 validation/test 记录。新 bank 的参考哈希与原 bank 交集为 600 条。

阶段 1 Best 在滚动 bank 上真实物理采集 3,991,071 条有效转移并完成 770/800 场。新 RSI 池保存 95,956 个快照，参考片段覆盖 98.97%。`--bank-warm-start` 校验来源 Teacher、控制合同、奖励、模型结构、优化配置及原四场验证参考哈希。继承 Actor、WM、Critic、Target、全部优化器、WM 在线归一化及学习计数。Replay、物理 lane、时钟、观测历史、探索噪声、困难统计和 RNG 重新建立。原普通 resume 的严格检查仍有效。

阶段 2 启动时 Replay 为 0，两个归一化计数均为 63,768,576。前 300 个新 block 完成 1,172 次 WM 更新，获得 19,181,857 个有效 WM 预测步，Actor 首次更新于 block 31438。预热边界持久化在 checkpoint 中。训练完成后，已核对两阶段 Best/Final 均能定位到完整保存点。[迁移、生成及训练计数](results/m1_student_phase_replay_teacher_continuation/teacher_summary.json) · [RSI 池清单](results/m1_student_phase_replay_teacher_continuation/rolled_pool_manifest.json)

### Teacher 闭环对比

| 固定旧 validation | C 原始 | 阶段 1 Best | 阶段 2 Best |
|---|---:|---:|---:|
| 完整成功 | 19/20 | 18/20 | 20/20 |
| 投放 | 47/50 | 48/50 | 50/50 |
| 腿 RMSE rad | .03176 | .01263 | .01074 |
| 臂 RMSE rad | .01092 | .00547 | .00510 |
| TCP RMSE mm | 17.87 | 8.47 | 6.23 |
| 底盘 XY RMSE mm | 18.88 | 7.34 | 5.89 |
| 跌倒／掉球 | 0／0 | 0／0 | 0／0 |

新训练 bank 的代表性 20 场在迁移前后均完成 20/20，投放 50/50。TCP RMSE 从 8.99 mm 降到 6.74 mm，腿 RMSE 从 .01302 rad 降到 .01098 rad。这组布局属于新训练集，结果反映该数据上的拟合进度。完整测试集继续留出。此次比较同时包含额外训练和换库，无法单独估计换库的因果收益。Student 短程比较仍使用原冻结 C，Teacher 新权重已独立保存供后续迁移研究。[C 原始验证](results/m1_student_phase_replay_teacher_continuation/teacher_source_validation.json) · [阶段 1 验证](results/m1_student_phase_replay_teacher_continuation/teacher_1_validation.json) · [阶段 2 验证](results/m1_student_phase_replay_teacher_continuation/teacher_2_validation.json) · [新布局迁移前](results/m1_student_phase_replay_teacher_continuation/new_before.json) · [新布局迁移后](results/m1_student_phase_replay_teacher_continuation/new_after.json)

### 复现及复播

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=logs/m1_multiball
run="$logs/phase_replay_teacher_20261221_193804"

python scripts/m1_supermimic_training.py play \
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
  --clean "$run/rolled_bank" --checkpoint "$run/teacher_2/best" \
  --split validation --episode-id 588 --cpus 0

source="$logs/student_dagger_formal_20261221_144416"
new_run="$logs/phase_replay_recheck_$(date +%Y%m%d_%H%M%S)"
mkdir "$new_run"
for group in A B; do
  fractions=(--grasp-fraction 0 --lift-release-fraction 0)
  if [[ "$group" == B ]]; then fractions=(--grasp-fraction .10 --lift-release-fraction .05); fi
  python scripts/m1_student_dagger.py train \
    --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
    --clean "$logs/student_bc.VE5O70DU/demos" \
    --teacher "$logs/tracking_only_reward.yhbSXyol/C/final/teacher.pt" \
    --pool "$source/pool" --resume "$source/train/checkpoint_00005220/state.pt" \
    --output "$new_run/student_$group" --max-minutes 90 --additional-blocks 131 \
    --dev-per-count 4 --eval-every-minutes 60 "${fractions[@]}"
done

bash scripts/run_m1_teacher_continuation.sh "$new_run"
```

阶段 2 Best 的完整训练状态在 `teacher_2/checkpoints/block_00033373/state.pt`，Final 在 `teacher_2/checkpoints/block_00034887/state.pt`。训练快照、生成参考及原始日志保存在本地实验目录。

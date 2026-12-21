# M1 Student 在线 DAgger 首轮正式实验

2026-12-21。实验目录 `logs/m1_multiball/student_dagger_formal_20261221_144416/`。沿用 [Teacher–Student 开发合同](m1_student_online_dagger.md)，Teacher 来源为 `tracking_only_reward.yhbSXyol/C/final/teacher.pt`，SHA256 为 `bb883aec855d073188b04d56907ccac6561a671304811249e9fc95b7d9439bfa`。

## 实现及验证

- Student Best 采用字典序比较完整成功数、投放总数、实际抬升总数、覆盖加权跟踪质量、负跌倒数、负掉球数。原 Teacher 排序保持原合同。
- 对初始无效 lane 保存诊断、独立恢复并重新验证状态、实际上一动作和观测历史。恢复后的有效控制步正常进入 Replay。
- 困难片段访问统计在实际物理推进和有效性判定后更新。有限任务失败保留监督标签，native 数值异常和人为采集长度截断排除出任务失败计数。同 clip 前两片段权重传播及 .995 衰减沿用。
- 新增采集合同标记、实际转移和有效转移计数、任务阶段失败率、推理/Replay/评估/保存时间统计。

四组定向及历史回归测试 41 项通过，包含本轮新增的排序、单 lane 恢复及有效性统计测试。[测试日志](results/m1_student_dagger_formal/tests.log)

### Physical RSI 与纠偏

固定双球训练布局 257 中，从真实 Teacher 轨迹保存未抓取、CONNECT 已接合、已抬升、已释放、第二球状态，分别恢复至五个 lane。qpos、qvel、Motor23、历史观测、目标、gate、CONNECT active/anchor 及其余快照字段差异均为 0。交换 lane 后重复下一控制步，完整 packed state 最大差异均为 0。

随机 Student 从物理快照独立执行 4–21 步形成偏离，保存实际历史及参考时钟，然后从相同状态比较继续 Student 与切换 Teacher 的 50 步闭环结果。

| 起始阶段 | 偏离 TCP mm | Student 1 秒后 mm | Teacher 1 秒后 mm |
|---|---:|---:|---:|
| 接近 | 76.7 | 219.6 | 13.4 |
| CONNECT 已接合 | 111.4 | 414.9 | 33.1 |
| 已抬升 | 110.2 | 400.1 | 28.1 |
| 持球运输 | 76.2 | 125.9 | 11.4 |

两种分支均推进 50 个参考帧，四组均无跌倒、掉球或数值异常。Teacher 接管后的腿、臂及姿态误差均低于继续随机 Student 的结果。测试限制为单个布局的四个局部状态。[完整纠偏数据](results/m1_student_dagger_formal/recovery.json)

## 完整物理状态池

本轮从 800 条训练布局重新生成 C Teacher 真实物理快照，256 lane，采集耗时 488.96 秒。

| 指标 | 结果 |
|---|---:|
| 完整成功 | 741/800 |
| 真实有效转移 | 3,880,463 |
| 数值异常转移 | 0 |
| 覆盖布局 | 800/800 |
| 覆盖参考片段 | 77,762/81,071 (95.92%) |
| 保存快照 | 93,208 |
| 存储 | 408,783,945 bytes |

各阶段实际存量为接近 16631、转向 12176、抓取 2072、抬升 2234、运输 16589、对准 32871、投放 2129、撤离 8506。存量统计包含被替换后保留的快照，生成过程排除物理异常及严重偏离候选。[状态池清单](results/m1_student_dagger_formal/pool_manifest.json)

## 正式训练

1024 环境、每块 8 个控制步，4×2048 监督更新，LR 3e-4，Replay 131072，近期样本比例 .5，Teacher 执行概率 0，初始 30/30/40 出生/均匀/困难 RSI。Student 随机初始化 Encoder 和夹爪头，Teacher 与 Decoder 全程冻结。Pure PD、50 Hz、辅助抓取开启、Oracle 6D Command。严重偏离参数为持续 20 步、XY .35m、姿态 .75rad、TCP .30m。前五分钟检查通过后在同一进程继续执行。

最终完成 5351 块、21404 次监督更新和 43,835,392 条有效物理转移，用时 3020.07 秒（含评估和保存）。采集无数值异常、native warning、自动 reset 或跌倒，Teacher 执行转移为 0。Replay 容量 475136000 bytes。各阶段 checkpoint 包含优化器、随机数、实际物理状态、历史、Replay 和困难统计，可完整恢复。

![训练曲线](results/m1_student_dagger_formal/learning_curves.png)

| 开发评估时间 min | 完整成功/4 | 投放球数 | 首球抬升/4 | 平均执行 s | 覆盖 % |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0 | 0 | 0 | 3.43 | 4.51 |
| 5.14 | 0 | 0 | 0 | 13.81 | 13.81 |
| 10.42 | 1 | 2 | 2 | 28.94 | 38.07 |
| 15.75 | 0 | 1 | 1 | 25.02 | 19.59 |
| 21.10 | 1 | 2 | 2 | 29.36 | 38.07 |
| 26.35 | 1 | 1 | 2 | 23.66 | 35.39 |
| 32.08 | 1 | 4 | 2 | 50.30 | 50.79 |
| 37.63 | 1 | 5 | 3 | 62.16 | 56.22 |
| 43.38 | 1 | 5 | 3 | 61.13 | 63.96 |
| 48.84 | 2 | 4 | 3 | 45.50 | 62.19 |
| 50.29 | 0 | 1 | 1 | 25.02 | 19.59 |

Best 为 5220 块，42762240 条真实转移，完成单球和双球开发任务。Final 为 5351 块，四场有三场首球抓取等待超时，四球场景完成首球后续抓取等待超时。48.84 至 50.29 分钟间的开发集退化发生在操作阶段，且腿跟踪误差仍约 .05 rad。监督 loss 在 45–50 分钟窗口均值 .002884，持续降低的监督 loss 无法保证闭环成功率单调增长。

训练初五分钟正常任务失败 11922 次，最后完整五分钟窗口为 137 次。每千有效转移的抓取失败从 3.68 降至 1.34，运输从 87.73 降至 0。完整出生训练 episode 的平均终止时长从 12.81 秒增长至 90.89 秒，失败时平均参考进度从 38.56% 增长至 51.86%。各阶段统计来自混合 RSI 的训练分布，完整出生开发集的实际覆盖率与成功率提供独立验证。累计初始化来源为出生 8513、均匀 8299、困难 11463，与目标配比一致。累计训练投放 21723 次，包含从 RSI 初始状态开始的任务。 [开发曲线](results/m1_student_dagger_formal/development.csv) · [阶段失败率](results/m1_student_dagger_formal/phase_failures_per_1000_valid.csv)

### 性能

稳态真实物理速度约 28–30k steps/s，端到端及有效监督样本速度约 15.5–17k steps/s，GPU 更新阶段约 170–194 updates/s。含评估和保存的总体吞吐约 14,515 steps/s。物理耗时占块内约 56%，双网络推理加输入输出传输约 3.3%，Replay 写入约 1.7%，RSI 恢复约 2.5%（初始 9.4%）。其余包含状态/条件构建、有效性检查、采样统计、更新及同步。进程平均 CPU 使用约 5 核，GPU 利用率抽样约 6–11%，PyTorch 峰值显存 84.48 MiB，峰值进程 RSS 8712.95 MiB。逐次开发评估耗时 3–42 秒，保存耗时 .03–.75 秒。主要开销来自 CPU 物理，现有批量推理及 CPU Replay 能充分维持训练数据流。[分窗口性能数据](results/m1_student_dagger_formal/training.csv)

## 独立保留测试

Best 和 Final 分别执行同一组 100 个保留布局，包含每种球数各 25 场。从完整出生开始，实际 Student 控制、自主夹爪、Oracle 6D Command、辅助捕获协议开启。保留测试结果在训练结束后生成，Best 已由开发集事先确定。

| 指标 | Best | Final |
|---|---:|---:|
| 完整任务成功 | 69/100 | 22/100 |
| 投放球数（250 个目标） | 167 | 88 |
| 首球辅助捕获 | 79/100 | 68/100 |
| 首球真实抬升 | 78/100 | 58/100 |
| 跌倒 | 0 | 0 |
| 掉球 | 4 | 0 |
| 平均执行时间 s | 71.93 | 46.74 |
| 平均参考覆盖率 | 76.96% | 48.78% |
| 腿 RMSE rad | 0.05603 | 0.05565 |
| 臂 RMSE rad | 0.01631 | 0.02384 |
| TCP RMSE mm | 39.37 | 47.23 |
| 机身 XY RMSE mm | 34.31 | 36.49 |
| 机身高度 RMSE mm | 5.68 | 6.96 |

| 球数 | Best 完整成功/25 | Final 完整成功/25 | Best 投放 | Final 投放 |
|---|---:|---:|---:|---:|
| 1 | 25 | 12 | 25 | 12 |
| 2 | 18 | 6 | 36 | 23 |
| 3 | 16 | 4 | 50 | 30 |
| 4 | 10 | 0 | 56 | 23 |

Best 的 31 个失败由 25 个抓取等待超时、4 个辅助掉球、2 个投放超时构成。Final 的 78 个失败由 65 个抓取等待超时和 13 个抬升等待超时构成。两份策略均有较好的全身跟踪，末期操作成功明显退化。完整任务的独立泛化能力已经得到实证，后续仍需处理抓取成功率波动及多球连续操作稳定性。[逐场数据](results/m1_student_dagger_formal/test_scenes.csv) · [评估汇总](results/m1_student_dagger_formal/evaluation_summary.json)

### Oracle Gripper 与 RSI 局部诊断

固定四场开发集的 Best 自主夹爪完成 2 场、投放 4 球，Oracle Gripper 完成 3 场、投放 7 球。其中三球场景由投放首球后失败转为完整成功，四球场景从首球失败改善至投放首球后失败。Final 使用 Oracle Gripper 仍为 0/4 完整成功，但投放数从 1 提高到 2，双球场景得到改善。说明夹爪预测误差确实参与任务失败，运动控制与参考同步的协同误差也限制末期策略。四场诊断的样本规模有限，具体失败根因仍需针对抓取前后的 TCP 相对球位置、夹爪目标及 gate 时序作配对轨迹分析。[Best Oracle](results/m1_student_dagger_formal/best_oracle.json) · [Final Oracle](results/m1_student_dagger_formal/final_oracle.json)

Best 的 8 个 Physical RSI 局部诊断分别覆盖各阶段，最长 500 控制步。7 个片段持续完成 500 步，第 8 个撤离片段在 206 步完成任务，均无跌倒，总投放 3 球。TCP RMSE 为 13–33 mm。这表明 Student 具备运输和投放等后续局部技能，完整出生测试的主要瓶颈仍是抓取及连续任务串联。这里的局部成功不参与 Best 选择及保留测试成功率。[RSI 诊断](results/m1_student_dagger_formal/best_rsi.json)

## 复现与续训

本轮使用以下配置。历史实验目录及权重均已保留。运行新实验时将 `run` 指向新的输出目录。

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
logs=logs/m1_multiball
controller="$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt"
clean="$logs/student_bc.VE5O70DU/demos"
teacher="$logs/tracking_only_reward.yhbSXyol/C/final/teacher.pt"
run="$logs/student_dagger_formal_20261221_144416"
new_run="$logs/student_dagger_$(date +%Y%m%d_%H%M%S)"
mkdir "$new_run"

# 重新生成独立的完整训练池
python scripts/m1_student_dagger.py pool \
  --controller "$controller" --clean "$clean" --teacher "$teacher" \
  --output "$new_run/pool" --envs 256 --device cuda

# 从随机 Student 开始在线训练
python scripts/m1_student_dagger.py train \
  --controller "$controller" --clean "$clean" --teacher "$teacher" \
  --pool "$new_run/pool" --output "$new_run/train" --max-minutes 50 \
  --envs 1024 --collect-steps 8 --updates 4 --batch 2048 \
  --teacher-probability 0 --eval-every-minutes 5 --device cuda

# 恢复 Best 对应完整 checkpoint，额外训练 50 分钟
resume="$run/train/checkpoint_00005220"
minutes=$(python -c 'import sys,torch; print(torch.load(sys.argv[1],map_location="cpu",weights_only=True,mmap=True)["elapsed_s"]/60+50)' "$resume/state.pt")
python scripts/m1_student_dagger.py train \
  --controller "$controller" --clean "$clean" --teacher "$teacher" \
  --pool "$run/pool" --resume "$resume" \
  --output "$new_run/continued" --max-minutes "$minutes" \
  --envs 1024 --collect-steps 8 --updates 4 --batch 2048 \
  --teacher-probability 0 --eval-every-minutes 5 --device cuda

# 独立评估
python scripts/m1_student_dagger.py evaluate \
  --controller "$controller" --clean "$clean" \
  --checkpoint "$run/train/best.pt" --split test \
  --output "$new_run/eval_best_test" --device cuda --batch 100

# 双球开发场景闭环可视化
python scripts/m1_student_dagger.py play \
  --controller "$controller" --clean "$clean" \
  --checkpoint "$run/train/best.pt" \
  --split validation --episode-id 588 --cpus 0
```

Best 的可恢复训练状态为 `train/checkpoint_00005220/state.pt`，Final 为 `train/latest/state.pt`（链接至 5351 块）。当前优先保存 Best 用于播放和后续比较。下一轮续训需要以相同完整出生开发布局监测操作成功率，并保留阶段权重。当前实验已经结束。

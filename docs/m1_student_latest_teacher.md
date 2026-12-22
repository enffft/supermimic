# M1 最新 Teacher 的 Student 迁移与长程训练

实验目录为 `logs/m1_multiball/student_latest_teacher_20261222_103611/`。Teacher 使用阶段 2 Best block 33373，训练轨迹来自其对应滚动 bank。原 Student Best5220 的 Encoder 和 Jaw Head 通过独立 `--warm-start` 接口加载，复制并冻结新 Teacher Decoder，校验网络、执行合同及归一化 buffer。Optimizer、Replay、物理状态、困难统计和 RNG 从新实验建立。普通 resume 仍使用完整合同校验。

固定四个验证布局在新 Teacher 真实物理轨迹上获得 4800 个共享输入。Teacher latent RMSE 为 .22440，原 Student latent 对新 Teacher 为 .24542。原/迁移 Student 在相同输入上的 Encoder latent 和 Jaw 输出逐位相同，22 维运动目标随 Decoder 迁移变化。原 Student 完整出生成功 2/4、投放 4 球，迁移起点成功 0/4、投放 0 球。该差异表明需要在线适配。[固定输入及物理评估](results/m1_student_latest_teacher/preflight.json)

新版 Teacher SHA256 为 `2ddc9142df785e70f30e0e3e595c666e5160d5b45e5a69941c2b58f744d0eaf2`，独立生成 800 条训练布局的新 RSI 池。Teacher 完成 788/800 场，获得 96,764 个物理快照，参考片段覆盖 99.81%，4,024,028 个采集转移中无数值异常。35 项回归测试通过。[状态池清单](results/m1_student_latest_teacher/pool_manifest.json) · [测试日志](results/m1_student_latest_teacher/tests.log)

长程训练采用 1024 env、8 步采集、4×2048 监督更新、LR 3e-4、Replay 131072、85/10/5 普通/抓取/抬升释放采样、30/30/40 出生/均匀/困难 RSI，Teacher 执行概率 0，自主夹爪和现有辅助协议。总预算 120 分钟，6 分钟迁移检查，之后每 15 分钟评估及保存完整状态。迁移检查记录固定 16 场的捕获、抬升、成功与覆盖率，若既无捕获也无覆盖改善则保存证据退出。Best 按任务排序并同时保留完整保存点链接。

训练及训练结束后的 100 场独立测试、曲线和报告由 [运行脚本](../scripts/run_m1_student_latest_teacher.sh) 串行执行。训练完成报告位于本地实验目录 `report.md`，实际最终指标需以完成后的评测数据为准。

## 正式训练及最终评估

总训练时间 120.65 分钟，完成 12,088 个 Block、48,352 次监督更新，共 99,024,896 条有效真实物理转移。数值无效转移为 0。迁移检查在 6.31 分钟完成，16 场开发集的参考覆盖率由 11.58% 增至 39.19%，首球捕获和抬升均为 12/16，完整成功 1/16，随后继续训练。

| 训练时间 min | 完整成功 /16 | 投放 | 首球抬升 /16 | 覆盖率 |
|---:|---:|---:|---:|---:|
| 0.09 | 0 | 0 | 0 | 11.58% |
| 6.30 | 1 | 11 | 12 | 39.19% |
| 15.28 | 2 | 6 | 9 | 34.96% |
| 30.20 | 2 | 2 | 15 | 39.00% |
| 45.29 | 1 | 4 | 13 | 37.03% |
| 60.29 | 2 | 5 | 8 | 32.01% |
| 75.29 | 2 | 4 | 7 | 31.42% |
| 90.29 | 3 | 15 | 16 | 54.91% |
| 105.29 | 3 | 15 | 15 | 52.79% |
| 120.58 | 5 | 19 | 15 | 62.79% |

任务排序选中末次评估 block 12088，Best 和 Final 对应同一策略。训练末期抓取窗口 Action MSE 从首个完整 15 分钟统计窗口的 .000676 降至 105–120 分钟的 .000358。抓取合法窗口的半径通过率约从 15.03% 增至 16.61%，闭合和几何同时成立的比例由 .411% 增至 .463%。完整任务仍存在明显短板。[训练曲线](results/m1_student_latest_teacher/learning_curves.png) · [分阶段统计](results/m1_student_latest_teacher/long_run_metrics.json)

### 独立 100 场评估

与历史 Student Best 的 100 场独立评估逐场匹配，验证了 episode ID 和参考路径完全相同，包含 1–4 球各 25 场。两者均使用自主夹爪、辅助协议和 Oracle Command。

| 指标 | 原 Best5220 | 最新 Teacher Student Best |
|---|---:|---:|
| 完整成功 | 69/100 | 29/100 |
| 投放球数 | 167/250 | 92/250 |
| 首球捕获 | 79/100 | 93/100 |
| 首球抬升 | 78/100 | 93/100 |
| 跌倒 | 0 | 0 |
| 掉球 | 4 | 33 |
| 参考覆盖率 | 76.96% | 58.37% |
| 腿 RMSE rad | .05603 | .07894 |
| 臂 RMSE rad | .01631 | .01524 |
| TCP RMSE mm | 39.37 | 54.22 |
| 机身 XY RMSE mm | 34.31 | 43.35 |

| 球数 | 原 Best 成功/25 | 新 Best 成功/25 | 原投放 | 新投放 |
|---|---:|---:|---:|---:|
| 1 | 25 | 19 | 25 | 19 |
| 2 | 18 | 5 | 36 | 17 |
| 3 | 16 | 4 | 50 | 27 |
| 4 | 10 | 1 | 56 | 29 |

配对结果为 24 场双方成功、45 场仅原 Best 成功、5 场仅新 Best 成功。新策略失败由 33 场辅助掉球、21 场严重跟踪偏离、17 场抓取等待超时构成。首球抬升改善明显，但连续持球、参考跟踪和后续操作的能力下降。

### Oracle Gripper 补充诊断

针对相同 Best 及固定 16 场 validation 将夹爪目标替换为参考命令进行完整出生对照。

| 指标 | 自主 Jaw | Oracle Jaw |
|---|---:|---:|
| 完整成功 | 5/16 | 5/16 |
| 投放 | 19 | 20 |
| 首球抬升 | 15 | 15 |
| 掉球 | 2 | 2 |
| 跌倒 | 0 | 0 |

Oracle Jaw 使场景 514 多投放一个球，但依然没有完整成功，其余场景结束原因一致。该小规模诊断支持运动控制与任务进度同步是重要瓶颈。保留测试中的 33 次掉球还需逐场分析具体的 TCP、篮筐几何与释放状态，当前结果无法确定其统一上游原因。

迁移起点评估的 latent 差异及初始性能下降与本轮恢复趋势相符。当前实验无法独立区分 latent 迁移、Decoder 权重、训练 bank 变更及在线样本分布的影响。现有证据支持原 Best5220 继续作为当前表现更好的部署版本。

完整权重为本实验 `train/best.pt`，完整续训状态为 `train/best_state/state.pt`（block 12088）。本地训练、独立评估及补充诊断均已结束。[逐场评估数据](results/m1_student_latest_teacher/scenes.csv) · [对比汇总](results/m1_student_latest_teacher/evaluation_comparison.json) · [开发集进度](results/m1_student_latest_teacher/development.csv)

复播命令

```bash
cd /home/yifeiy/ws_supermimic_sugarv2
conda activate go2_unilab
export PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"
logs=logs/m1_multiball
python scripts/m1_student_dagger.py play \
  --controller "$logs/ppo_b120.QMkruPLP/train/teacher_1300.pt" \
  --clean "$logs/phase_replay_teacher_20261221_193804/rolled_bank" \
  --checkpoint "$logs/student_latest_teacher_20261222_103611/train/best.pt" \
  --split validation --episode-id 352 --cpus 0
```

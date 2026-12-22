# M1 最新 Teacher 的 Student 迁移与长程训练

实验目录为 `logs/m1_multiball/student_latest_teacher_20261222_103611/`。Teacher 使用阶段 2 Best block 33373，训练轨迹来自其对应滚动 bank。原 Student Best5220 的 Encoder 和 Jaw Head 通过独立 `--warm-start` 接口加载，复制并冻结新 Teacher Decoder，校验网络、执行合同及归一化 buffer。Optimizer、Replay、物理状态、困难统计和 RNG 从新实验建立。普通 resume 仍使用完整合同校验。

固定四个验证布局在新 Teacher 真实物理轨迹上获得 4800 个共享输入。Teacher latent RMSE 为 .22440，原 Student latent 对新 Teacher 为 .24542。原/迁移 Student 在相同输入上的 Encoder latent 和 Jaw 输出逐位相同，22 维运动目标随 Decoder 迁移变化。原 Student 完整出生成功 2/4、投放 4 球，迁移起点成功 0/4、投放 0 球。该差异表明需要在线适配。[固定输入及物理评估](results/m1_student_latest_teacher/preflight.json)

新版 Teacher SHA256 为 `2ddc9142df785e70f30e0e3e595c666e5160d5b45e5a69941c2b58f744d0eaf2`，独立生成 800 条训练布局的新 RSI 池。Teacher 完成 788/800 场，获得 96,764 个物理快照，参考片段覆盖 99.81%，4,024,028 个采集转移中无数值异常。35 项回归测试通过。[状态池清单](results/m1_student_latest_teacher/pool_manifest.json) · [测试日志](results/m1_student_latest_teacher/tests.log)

长程训练采用 1024 env、8 步采集、4×2048 监督更新、LR 3e-4、Replay 131072、85/10/5 普通/抓取/抬升释放采样、30/30/40 出生/均匀/困难 RSI，Teacher 执行概率 0，自主夹爪和现有辅助协议。总预算 120 分钟，6 分钟迁移检查，之后每 15 分钟评估及保存完整状态。迁移检查记录固定 16 场的捕获、抬升、成功与覆盖率，若既无捕获也无覆盖改善则保存证据退出。Best 按任务排序并同时保留完整保存点链接。

训练及训练结束后的 100 场独立测试、曲线和报告由 [运行脚本](../scripts/run_m1_student_latest_teacher.sh) 串行执行。训练完成报告位于本地实验目录 `report.md`，实际最终指标需以完成后的评测数据为准。

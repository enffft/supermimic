# M1 CVAE Student 对齐与 Physical DAgger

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

[RSI 清单](../logs/m1_multiball/cvae_student_20261227_165215/pool/manifest.json) · [初始对齐曲线数据](../logs/m1_multiball/cvae_student_20261227_165215/alignment/training.jsonl) · [四场开发集](../logs/m1_multiball/cvae_student_20261227_165215/alignment/development_validation_best/results.json) · [短测恢复摘要](../logs/m1_multiball/cvae_student_20261227_165215/smoke_resume/summary.json)

## 对齐闭环诊断

从相同出生状态，仅替换运动 Decoder 使用的 latent 为当前 Teacher Posterior，Jaw 继续用 Student 在本分支实时生成的 Prior latent。四场全部进入 45 mm 捕获范围，最小 TCP 距离 5.0–13.3 mm。具有转向样本的三场 yaw RMSE 从 11.9–20.3° 降至 0.13–0.21°。四场仍在抓取窗口超时，窗口末段自主 Jaw 开度约 48 mm，参考标签已到约 27.5 mm，合法捕获几何帧数均为零。这个对照支持运动和夹爪两个闭环问题。[分支日志及逐场结果](../logs/m1_multiball/cvae_student_20261227_165215/alignment_diagnostic/paired/results.json)

追加的 128 环境有界校正使用普通 Replay 和相同损失，零 Teacher 动作执行概率。500 个 block 获得 512,000 条有效在线监督，完成 2,000 次更新。布局 541 从严重跟踪终止推进至抓取超时，首球最小 TCP 距离从 326.5 mm 降至 90.7 mm，四场仍无捕获。随后从该短跑的 Best 出发进行最后 1,000 步监督对齐，每批等量采样名义 Teacher 标签和同一 Teacher 给实际偏离状态生成的 Replay 标签。这个混合仅用于对齐阶段。[有界校正摘要](../logs/m1_multiball/cvae_student_20261227_165215/alignment_correction/summary.json) · [混合对齐日志](../logs/m1_multiball/cvae_student_20261227_165215/alignment_mixed/training.jsonl)

## 运行记录

运行根目录为 `logs/m1_multiball/cvae_student_20261227_165215`。使用 `go2_unilab`，并设置 `PYTHONPATH="$PWD/src:$PWD:$PWD/logs/m1_dynamic_deps"`、`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1` 和 `MKL_NUM_THREADS=1`。

[RSI 与监督数据采集命令](../logs/m1_multiball/cvae_student_20261227_165215/pool.command.sh) · [初始对齐命令](../logs/m1_multiball/cvae_student_20261227_165215/align.command.sh) · [短程校正命令](../logs/m1_multiball/cvae_student_20261227_165215/alignment_correction.command.sh) · [混合对齐命令](../logs/m1_multiball/cvae_student_20261227_165215/alignment_mixed.command.sh) · [DAgger 训练入口](../logs/m1_multiball/cvae_student_20261227_165215/train.command.sh)

混合对齐的固定验证 Best 为第 800 步，四场闭环排序也选出同一权重。布局 541 首球最小 TCP 距离达到 12.4 mm，并完成自主捕获和抬升，随后掉球。其余三场因严重跟踪偏差终止。混合对齐选择的权重比初始对齐多完成一次抬升，仍需通过在线训练改善连续闭环能力。初始对齐、短程校正和混合对齐合计执行 5,000 次更新。[混合对齐四场逐场结果](../logs/m1_multiball/cvae_student_20261227_165215/alignment_mixed/development_validation_best/results.json)

正式 DAgger 从 `alignment_mixed/best.pt` 启动。配置为 1,024 环境、60 分钟、每 block 采集 8 步并更新 4 次、batch 2048、Replay 容量 131072、Recent 0.5、LR 1e-4、Teacher 执行概率 0、每 5 分钟闭环评估。沿用出生、Uniform RSI、Difficult RSI 的 30%／30%／40% 配比和普通 Replay。启用已有的五分钟迁移检查，若首球捕获和参考覆盖改善均未达到，则按原入口退出。正式评测使用 `train/best.pt`、`train/final.pt` 和固定 20 场 validation，完整结果及视频待正式运行结束后生成。

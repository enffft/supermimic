# CoMotive M1 历史 checkpoint 清理

2026-12-27 的 checkpoint 趋势复评和本地资产清理见 [能力趋势与保留清单](m1_cvae_student_training_trend.md)。部分历史路径已归档评测结果并清理本机权重。

清理在当前工作区的 `logs/m1_multiball/` 进行。清理前检查进程、受版本控制的报告和复现脚本、本地生成的配置与日志、PyTorch checkpoint 元数据中的路径、符号链接及硬链接。三处候选实验都已结束。候选限定为路径清单中的周期 `teacher_<iteration>.pt`，均包含优化器状态。删除前逐条再核对 inode、文件类型、硬链接数、大小和修改时间。[删除文件及占用清单](results/m1_training_readiness/deleted_checkpoints.csv)

| 历史实验 | 清理前同级 checkpoint 数 | 清理前占用 MiB | 移除周期文件 | 释放 MiB |
| --- | ---: | ---: | ---: | ---: |
| `command_latent.uoRAqiGr/ppo` | 34 | 164.5 | 23 | 114.7 |
| `teacher_2048_continue_30min` | 154 | 1,203.6 | 142 | 1,109.9 |
| `teacher_full_residual_dynamic_bank_240min` | 41 | 1,255.8 | 24 | 736.5 |
| 合计 | 229 | 2,623.9 | 189 | 1,961.2 |

文件系统可用空间由 **139,972,747,264** 增至 **142,029,189,120** 字节，实际增加 **2,056,441,856 字节，约 1.92 GiB**。清理前 `logs/` 约 107 GiB，其中 28 GiB 为扰动实验、25 GiB 为历史 Command–Latent 实验、约 9.9 GiB 为学习动力学实验、约 8.7 GiB 为 Student BC 实验。每个周期文件的完整占用用于清理计量，优化器状态未与同一文件内的权重单独计费。[清理和读回验证数据](results/m1_training_readiness/verification.json)

## 保留资产和复现

- 保留 `ppo_b120.QMkruPLP/train/teacher_1300.pt`、单帧与历史动力学的 `best.pt`，以及训练、验证和测试参考运动及布局。示教、扰动、B 表和历史 Dynamics 标签均保留。
- 保留历史 DAgger `best.pt`、PPO `initial.pt` 和 `best.pt`，以及 2M、10M、25M 和 47.51M 代表权重。SHA-256 相同的初始与最佳 PPO 权重通过不同名称被诊断和评估引用，两个文件均保留。全身 Residual 实验的时间里程碑及共享硬链接继续可用。
- 保留旧 2048 环境的第 3376 轮和回归报告引用的全部中间样本。交替 Pilot 的 Teacher/Dynamics 配对、RSI、固定与随机评估场景继续可用。
- 删除后读回了关键权重与 Dynamics 配对散列，打开原始示教和两种扰动分区样本、参考轨迹及历史 Dynamics 分片。复现入口提供的权重路径和场景路径可解析。历史复盘仍可使用保留的周期权重和对应进度日志。

## 占用较大的保留目录

`command_latent.uoRAqiGr/data` 是历史 BC/DAgger 复现用派生数据，约 24 GB。`alternating_training.InsFRx57/label_mmap` 约 3.7 GiB，继续供历史 Dynamics 按需读取。`logs/m1_dual_head_prior_cache` 约 5 GiB，含现有 Controller 消费的 B 表。原始扰动档案约 28 GiB，包含训练、验证和物理回放数据。其它实验目录中用途未确认的权重留在原处。

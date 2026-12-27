# M1 CVAE Student 能力趋势与工作区清理

2026-12-27，补测了累计 20、35、40、55 分钟的四个 checkpoint，与启动时、5 分钟、50 分钟 Best 和 60 分钟 Final 合并比较。所有权重使用相同的 20 个 validation 布局、参考轨迹、物理协议和自主 Jaw Head。[60 分钟实验报告](m1_cvae_student_dagger.md) · [各 checkpoint 评测汇总](results/m1_cvae_student_dagger/checkpoint_trend/summary.csv)

| 累计训练 | Block | 首球捕获 | 完整任务 | 总投放 | 第二球投放 |
|---|---:|---:|---:|---:|---:|
| 启动 | 0 | 4/20 | 0/20 | 0/50 | 0/15 |
| 5 分钟 | 535 | 4/20 | 0/20 | 0/50 | 0/15 |
| 20 分钟 | 2144 | 7/20 | 1/20 | 1/50 | 0/15 |
| 35 分钟 | 3750 | 19/20 | 1/20 | 4/50 | 0/15 |
| 40 分钟 | 4286 | 12/20 | 1/20 | 3/50 | 0/15 |
| 50 分钟 Best | 5349 | 16/20 | 1/20 | 9/50 | 0/15 |
| 55 分钟 | 5865 | 6/20 | 0/20 | 4/50 | 0/15 |
| 60 分钟 Final | 6395 | 11/20 | 3/20 | 5/50 | 0/15 |

![同一批 20 个布局上的 checkpoint 趋势](results/m1_cvae_student_dagger/checkpoint_trend/checkpoint_trend.png)

首球能力和总投放较启动时改善，后半程仍波动。35 分钟时 19/20 场捕获并抬升首球，只有 4 次投放。50 分钟 Best 在 15 个多球布局中有 8 场投完首球并进入第二球，4 场捕获第二球、3 场抬升，第二球投放仍为零。60 分钟 Final 完成更多单球任务，但首球捕获和总投放均低于 50 分钟 Best。训练采样中的抓取窗口内，进入 45 mm 捕获半径的帧占比从首 10 分钟的 16.9% 升至末 10 分钟的 47.2%，同时满足夹爪和几何条件的帧占比只从约 0.4% 升至 1.1%。这些计数来自包含 RSI 的训练分布，不能替代出生闭环验证。

当前暂停训练。若之后继续，50 分钟 Best 的完整状态适合作为 30 分钟的受控续训起点。固定 20 场同时检查首球捕获和第二球的抬升、合法释放与投放，再根据多 checkpoint 的结果决定更长预算。

## 2026-12-27 工作区清理

清理未跟踪的本地实验产物前先确认无训练进程，再核查 checkpoint 链接、Motion Bank 引用、对照模型和现有 Git 文件。移除了 14,056 个文件或符号链接以及 2,474 个空目录。按文件系统可用空间计，约从 15.4 GiB 增至 227.4 GiB，实际释放约 **212.0 GiB**。

| 清理类别 | 文件／链接数 | 第一轮估算释放 |
|---|---:|---:|
| 非关键权重和中间恢复点 | 761 | 97.95 GiB |
| 可重建的监督张量与缓存 | 200 | 74.55 GiB |
| 已淘汰的 Student 运行 | 403 | 19.82 GiB |
| 已归档的评测轨迹和本地渲染副本 | 1,827 | 8.98 GiB |
| 已被取代的短测、诊断目录 | 9,953 | 3.88 GiB |
| 本地进程日志和训练流 | 862 | 0.91 GiB |
| 废弃产物的别名 | 27 | <0.01 GiB |

第二轮清除了旧 Controller 的本地评测轨迹和 Dynamics 回放的编译场景副本，共 23 项。删除 12 个编译场景前重新加载了各自的 XML，保留 XML、评测摘要及源码。

保留资产如下。

- 当前 CVAE Student Block 5349 与 Block 6395 的策略导出及完整 `state.pt`，以及恢复所需的 RSI Pool。清理了其余中间 Student 恢复点，补测的数值证据在本报告结果目录。
- 历史推荐 Student Best5220 的策略、完整恢复点和对应 RSI Pool。删除了表现较弱的旧 29/100 Student、Anchor Replay 对照、阶段回放 Student A/B，以及旧 BC、消融和短测策略。与确定性 Teacher 2 对应的独立 RSI Pool 保留。
- CVAE Teacher Final 和 Best、确定性 Teacher 2 Best、历史 C Teacher，保留相应完整恢复点。阶段 1 Teacher 的对照导出、CVAE 预训练关键初始化、Controller、Dynamics 和仍有复现入口使用的少量旧模型保留。
- 保留原始 Motion Bank 和原始示教／扰动物理档案，以及复现关键 Teacher 所需的先验缓存。已清理的历史监督张量需由原始数据重新生成。历史报告中指向被删除 checkpoint 的本机路径是当时的运行记录。

清理后复核了 53 个关键资产路径、2,400 个基准参考文件的引用及四个关键权重的 SHA-256，无新增悬空符号链接。CVAE Student Best/Final 的完整恢复点及历史 Best5220 的 Teacher、RSI、参考索引和 Replay 元数据均通过读取校验。定向回归 51 项通过。本次未恢复正式训练。

[清理汇总](results/m1_cvae_student_dagger/workspace_cleanup_20261227/summary.json) · [保留资产清单](results/m1_cvae_student_dagger/workspace_cleanup_20261227/retained_artifacts.csv) · [删除明细压缩包](results/m1_cvae_student_dagger/workspace_cleanup_20261227/deleted_artifacts.csv.gz) · [保留权重核验](results/m1_cvae_student_dagger/workspace_cleanup_20261227/verify_retained.log) · [清理后回归](results/m1_cvae_student_dagger/workspace_cleanup_20261227/tests.log)

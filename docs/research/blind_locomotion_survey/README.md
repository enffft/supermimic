# Go2-W 盲走运控调研 · 2026-12-16

**建议先用冻结的130k策略检验一个问题：在轮地接触切换附近，模型认为更好的速度修正，物理模拟器执行后真的更好吗？** 以慢速下阶和平台退出为检验场景。首轮预计4–7人日，无需重新训练。若固定减速、简单辨识或同预算采样已经足够，就停止可微优化路线。[最终推荐、评分和淘汰条件](08_final_recommendation.md)

- 盲走已有坚实的复杂地形和迁移基础。应用关心的是交接、载荷、冲击、热约束和到达后的可用性。早期无信息的低梁和沟壑需要外部信息或保守假设。
- 本地微速侧移和偏航弱响应成立，领域普遍死区、普遍需要毫米每秒精度的证据不足。优先量任务失败与有效纠偏间隔。
- 地形进度值得保留。只给奖励或Critic累计量不能保证在线零偏。先和带抗饱和的PI及参考调时比较。
- 变高度指令、连续姿态规划、上下同时避障、策略感知路径和终态恢复均已有先例。单加高度、风险头或积分项不足以承担论文主贡献。
- 可微WM的特殊价值在于用学习动力学计算局部命令改变的后果。预测拟合、梯度有限和最终动作有用需要独立验证。

## 阅读顺序

|文档|用途|
|---|---|
|[01 领域](01_field_overview.md)|盲走演变、轮足限制及工程差距|
|[02 精度](02_precision_tracking_review.md)|原始曲线、数值、低速与应用需求|
|[03 进度](03_integral_and_terrain_tracking.md)|反馈、可观测性和积分条件|
|[04 高度](04_height_conditioned_locomotion.md)|可控命令、几何定义与实机|
|[05 规划](05_posture_aware_navigation.md)|地图、形态、接触和恢复价值对照|
|[06 世界模型](06_world_model_opportunities.md)|PPO、解析控制、预测与反传|
|[07 六个候选](07_research_direction_candidates.md)|最接近的工作与低成本反证|
|[08 决策](08_final_recommendation.md)|五个原想法、六个候选及最小实验|
|[证据卡](evidence_cards.md) · [矩阵](literature_matrix.csv) · [BibTeX](references.bib)|按 L 编号查作者、原文、方法、实测和限制|

## 检索与证据边界

以本地提交 `5c1ca01835ece98b9e80d4b29c63b230391e2d8c` 为项目依据。[早期盲走](../../experiments/go2w_precision_benchmark/research_findings.md) · [预训练](../../experiments/go2w_precision_optimization/pretraining_report.md) · [扩展诊断](../../experiments/go2w_precision_optimization/training_acceleration_report.md) · [105k→130k评测](../../experiments/go2w_structured_joint_evaluation/evaluation_report.md)。实际新增25,000次Actor更新，最终130k。评测是固定种子仿真，不能视作实机成功率。

按问题组在 arXiv Atom API 检索标题和摘要元数据，辅以引用追溯、Crossref DOI、官方项目和开源实现。检索词包括 wheeled-legged / quadruped / blind locomotion 与 velocity tracking、low-speed、posture、body height、confined spaces、traversability、viability、recoverability、skill chaining，以及 offset-free、integral action、world model、policy gradient、model bias。52组查询每组最多100项，合并得到1058个候选ID，含大量非机器人条目。先按标题和任务过滤，重点纳入能改变假设判断、带对照或可部署证据的工作。排除同稿重复版及仅词汇相关的结果。arXiv覆盖偏向预印本，近年工作尚待复现，此为定向综述，不作穷尽性或首创证明。

共92条。A深读13篇，B专题阅读19篇，两者均查正文，合计32张卡。C为58篇扩展筛选，仅作检索指引或引用特定已核片段。D为两篇经典控制书目，仅核DOI。矩阵的“—”表示未作为该项证据，未核、未提取均不等于没有能力。年份取首次投稿，渠道按作者版本说明或已核发表信息，未确认则保留arXiv。正文数字归于论文作者，估读和推导另标，未尝试复现实验。

另核查了训练命令采样、Cheetah高度接口、Nav2和Recast文档。抽帧检查[HiPAN](https://sgvr.kaist.ac.kr/~Jeil/project_page_HiPAN/)、[WMP](https://wmp-loco.github.io/)、[Open-DiffLoco](https://diffloco.martin-opat.com/)的项目视频，只用于辨别场景和演示形式。LocoWM摘要中项目地址大小写返回404，矩阵采用[作者仓库](https://github.com/zhaozijie2022/locowm)列出的地址。未独立核实所有补充档案。论文、视频及模型均未纳入仓库。

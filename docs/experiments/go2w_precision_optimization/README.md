# Go2W Blind V8 后训练报告

本目录记录 V7→V8 修复、CUDA 验收、1000 轮验证短训，以及 2026-12-15 定时续训到全局 105000 轮后的评测。

后续高难度地形单种子结果见 [high_terrain_evaluation.md](high_terrain_evaluation.md)：105000 轮策略通过了 25 cm 楼梯的部分速度工况，但在 0.10 m/s 上楼和 30–40 cm 双平台测试中发生非轮碰撞。

本次 6 小时训练预算在全局 105000 的保存点后触发，实际墙钟约 6 小时 10 分钟。模型标准关键工况单种子通过 9/9；低速配对项目 60000 基线通过 7/14，105000 模型通过 10/14。低速侧移改善明显，低速正向旋转死区仍存在，正反表现不对称。训练吞吐约 4049 transitions/s，较此前对照约低 4.8%。

- [实现修复](implementation.md)
- [奖励、梯度与课程验收](reward_validation.md)
- [训练结果、资源和 checkpoint](training_report.md)
- [固定能力及低速评测](evaluation_report.md)
- [数据及限制](research_findings.md)
- [训练汇总 JSON](data/scheduled_training_summary.json)
- [配对评测 JSON](data/scheduled_evaluation_comparison.json)

完整高频训练/评测日志和模型权重留在本机 artifacts 目录；仓库只保存汇总、轻量报告及逐工况指标。

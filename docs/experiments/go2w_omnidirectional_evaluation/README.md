# Go2W 150k 全向运动能力评估

本目录记录130k起点及135k、140k、145k、150k权重的针对性物理仿真评估，重点检查速度精度、方向对称、低速位姿误差、复杂地形全向移动、启停和严格越障通过。

- [复杂地形全向跟踪复盘与下一轮方案](complex_terrain_tracking_plan.md)
- [评估报告](evaluation_report.md)：主要结果、Checkpoint选择、能力变化及剩余问题。
- [评测协议与Checkpoint清单](data/evaluation_manifest.json)
- [训练摘要](data/training_summary.json)
- [CSV结果](data/)
- [综合图表](figures/)

测试采用单个配对种子，作为工程诊断，不代表跨种子统计结论。模型仅在评估中运行；没有启动新的训练。原始完整轨迹保存在artifact目录，未提交到仓库。

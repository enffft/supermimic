# Go2W Blind 精度优化后训练准备

本目录记录从 Blind V7 `model_60000.pt` 出发的精度优化实现与预检。当前交付包含可选的 Revision 8 训练补丁、独立算法配置和后训练配置。**按本次要求，没有启动仿真训练或新策略评测。** 因此目前没有优化后的 checkpoint，也不能声称速度跟踪或越障能力已经改善。

主要文件：

- [implementation.md](implementation.md)：Revision 8 奖励、命令采样、课程和后训练兼容实现。
- [reward_validation.md](reward_validation.md)：CPU 公式检查和现有平地时序的轮速校准。
- [training_report.md](training_report.md)：未执行训练的记录及之后可直接使用的命令。
- [evaluation_report.md](evaluation_report.md)：待训练后的基线配对评测项。
- [research_findings.md](research_findings.md)：已有现象与待验证假设。
- [manifest.json](manifest.json)：源码、配置、基线模型及引用数据校验信息。

独立训练代码仍通过 `tools/go2w_reference/train.py` 从固定参考 commit 物化。未指定 `--optimization-config` 时，原 V7 入口保持原行为。

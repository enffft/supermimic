# SuperMimic · M1 + Piper-X

本项目从 [SuperMimic 论文](https://arxiv.org/abs/2610.28480)的复现出发，在 `feat/sugarv2-m1-student` 上开发 M1 + Piper-X 抓球、运输和落框。当前训练使用 UniLab 的 CPU MuJoCo 批量仿真采集数据，教师可选 PPO 或基于世界模型和 BPTT 的 SuperMimic，学生使用教师动作做蒸馏。

- [训练与复现](docs/TRAINING.md)说明环境、场景导出、算法选择和检查点用法。
- [开发上下文](docs/DEVELOPMENT.md)记录现行契约、已验证的结果和待解决的问题。
- [文档索引](docs/README.md)汇总训练报告、评测数据和 G1、Go2、M1 历史资料。

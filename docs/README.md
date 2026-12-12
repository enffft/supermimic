# 开发文档

M1 开发集中在 GitHub 的 `feat/sugarv2-m1-student`。训练方法和代码一起维护，报告、评测数据和交接记录也直接进入这个分支。

| 文档 | 内容 |
| --- | --- |
| [M1 参考残差 Teacher 退化复盘](M1_TEACHER_RESIDUAL_RETROSPECTIVE.md) | 复跑旧 #1049，定位前馈、抬升时钟和接触预测问题，附随机 40 场无辅助闭环对照 |
| [训练与复现](TRAINING.md) | UniLab 环境、场景导出、PPO、SuperMimic、蒸馏和固定评测 |
| [开发上下文](DEVELOPMENT.md) | 当前决策、任务与数据契约、实验状态和交接记录 |
| [UniLab 训练评测](M1_UNILAB_TRAINING_REPORT.md) | 教师和学生的完整训练分析与原始数据 |
| [教师续训评测](M1_UNILAB_TEACHER_EVALUATION.md) | 40 分钟辅助 PPO 续训与纯物理复测 |
| [UniLab 迁移与吞吐](M1_UNILAB_MIGRATION.md) | mjlab GPU、UniLab GPU 与 CPU 的物理步进对照 |
| [M1 抓放与 WBC 评测](M1_SUGAR_EVALUATION.md) | 抓放结果、运动控制和实验局限 |
| [历史文档](archive/README.md) | G1、Go2、早期 M1 的实现、实验、审计和旧方案 |

修改训练接口或数据契约时同步更新训练文档和开发上下文。独立实验写一份报告并从这里链接。记录代码提交、数据版本、场景和配置、运行耗时、实际评测以及复现命令。与报告一起提交的结构化数据放在 [docs/results](results/)，大型数据集、检查点和训练日志通过报告引用运行目录。

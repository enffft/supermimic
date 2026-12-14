# Go2W Blind V8 后训练修复验收

本目录记录对提交 e148955 的专项修复和 1000 轮 GPU 后训练验收。基线为 Terrain Revision 7 的 60000 轮权重；候选 Revision 8 在固定 2048 环境、FP32、queued、compile-learning all 配置下完成 60000→61000 验证。没有启动剩余的长程训练。

本次修复包括累计运动误差奖励负号、Replay 想象样本的 course 字段、Critic 新增输入列零初始化、V7 首次迁移与 V8 正常续训的状态区分，以及 GPU 环境实际暴露出的初始化/评测兼容问题。细节见 implementation.md 和 reward_validation.md。

1000 轮后训练完成，61000 checkpoint 已生成；V7 基线与 V8 候选的 27 项关键能力配对评测均为 27/27。上楼/下楼各 3/3 通过，平地误差则有升有降，不能据此声称整体能力提升。性能短测约 3903 个真实 transitions/s，低于对照值。

详细文件：

- implementation.md：实现修改与状态迁移协议。
- reward_validation.md：GPU 真实环境/想象奖励对拍。
- training_report.md：训练配置、更新计数、速度、资源和剩余长训命令。
- evaluation_report.md：基线与 61000 checkpoint 的配对能力结果。
- research_findings.md：本次验证支持的事实及尚未验证的研究结论。
- data/post_training_validation.json：训练、奖励对拍、迁移与续训的机器可读结果。
- data/fixed_evaluation_comparison.json：配对能力评测聚合及本机原始结果校验和。

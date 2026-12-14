# V8 修复实现记录

## 基线及范围

- 分支：experiment/go2w-reference-reproduction
- 本次修复基点：e14895509ab52cdadf75d48276c4fbaab436f457
- 固定参考源码：9d15569a8e7d688eda27b3ed2ae14315ea90bbd2
- 基线权重：model_60000.pt，SHA-256：f022f648f436b02232adfb76844df09096470c275e7535fa23d309284f802769
- 实现位于 tools/go2w_reference/post_training.patch，并在 aligned + queued 训练路径下应用。原始参考 clone 未修改；V7 默认训练路径不应用 V8 补丁。

## 针对审查意见的修复

1. 累计运动误差使用非负 Smooth L1 作为损失，RewardManager 权重改为负的绝对配置权重。禁用时置零。真实环境与想象环境共享此权重语义。
2. queued Actor 想象 Replay 的起始 keys 加入 course，避免 terrain_type 缺失导致精细奖励及轮速奖励门控失效。
3. Critic 从 V7 迁移时，扩展后的首层权重先清零，再复制旧输入列；新增 3 列明确保持零值。归一化新列均值为零、方差为一，Critic optimizer 重新初始化。
4. checkpoint 加载分为 V7→V8 首次迁移与 V8→V8 正常恢复。V7 载入 Actor/WM 及其兼容 optimizer，Critic 状态重建；V7 地形等级保留，V8 新增课程统计重新开始。V8 恢复全部网络、三个 optimizer、课程统计/速度 EMA、命令阶段和地形状态，并检查课程张量形状。
5. GPU 环境验收发现并修复了几个运行时问题：reset 前创建 platform_seen_top；轮速体索引不依赖平台奖励是否开启；采样配置支持现有 ranges 键；固定评测的整数地形等级与 Tensor 等级均可处理；V8 评测的旧等级高度映射保留旧 0–5 级实际高度。

没有修改已确定的 reward 参数、速度命令采样配置或课程高度。

## 验收状态

实际 GPU 训练从 V7 的 60000 权重执行 1000 轮并写出 61000 checkpoint。使用的配置、哈希和迁移/恢复证据见 data/post_training_validation.json。当前完整 patch SHA-256：6495f6d3cdc0d1adcda33b60cfaa247a3e1cd2d7db751882a717804f2c1d9de1。训练启动时 patch SHA 为 5320c0f88259aa1f4eb27e7106a56188ce0caa4fa2582f1077bd75496ef66738；后续提交只增加续训恢复和固定评测等级兼容修正，不改变本次训练的奖励或采样核心实现。

训练与配对评测均使用固定参考源码物化后的工作副本；参考 clone 保持干净。

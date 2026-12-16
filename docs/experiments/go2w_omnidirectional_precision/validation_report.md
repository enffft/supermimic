# 验证报告

## 数学、状态与 Checkpoint

CPU 验证覆盖了镜像观测/动作双重变换、左右命令与关节轴符号、双尺度 Huber 的零点与分段连续性及有限梯度、地形倍率、τ/α、rolling gate、髋/腿/Upright 倍率和任务分类。`data/audit_function_validation.json`、`data/motion_error_validation.json` 和 `data/symmetry_validation.json` 保存了具体结果。

人工零速漂移从 0m 开始，每秒注入 0.002m 位移共 60 秒；累计误差持续增加并在既有限幅 −0.10m 截断，loss 持续计算。运动→停车、连续停车、停车→运动、方向反转与 Episode reset 均通过。真实环境和想象环境在 8 个固定样本上的速度、姿态、轮速奖励最大差为 0；运动状态最大差 `5.59e-9`，累计误差 loss 最大差 `1.49e-8`。两条路径共享数学函数、地形次序、命令倍率、状态更新、终止 mask 与一次 dt 缩放。

130k manifest 确认逻辑迭代为 130000。Actor、WM、Critic、Target Critic、优化器和地形/课程状态可恢复；旧 10 技能状态迁移到 12 技能；Actor/WM/Critic 网络维度不变；更新前同观测 Actor 输出与源 Checkpoint 一致。细节见 `data/audit_checklist.json`。

## 命令、课程与接触覆盖

39 个地形等级组合、实际坡角和台阶高度分桶通过 CPU 检查；命令 profile 生成抽样与目标比例接近。真实短训累计约 901,120 条环境技能样本，均覆盖 12 个技能。最后报告的 4096 个 Actor Replay 起点包含 50% Uniform 和 50% Adaptive；12 类均满足 16 条候选门槛，没有回退或重复填充。最后 batch 中平地侧移正/负样本为 177/121、yaw 为 112/145；低速 vx/vy/wz 样本为 730/505/351，零命令 563。方向都被覆盖，但短窗口仍略有比例差异。

低等级障碍全向任务的 4 秒进入前缀记录 37 次开始、37 次完成。真实接触覆盖中，低等级上楼侧移/yaw 在起伏或障碍面上的支撑比例为 77.6%/79.5%；下楼侧移样本较少，为 49.1%（652 个低等级样本），yaw 为 80.8%；平台侧移/yaw 为 65.7%/98.8%。启停记录 182 次停车事件，其中 92 次位于非平地起伏区域。分地形/任务的完整计数见 `data/complex_contact_coverage.json`；逐事件 trace 见 `data/command_transition_trace.csv`。

## GPU 短训

先前 128 环境功能 smoke 完成 25 次 Actor 更新，WM/Actor/Critic 均更新，跳过更新和 invalid reset 均为 0。先前 2048 环境 smoke 完成 100 次 Actor 更新，但本轮审计发现其 Critic/Lambda/想象编译链没有全部确认，因此用最终 retry2 独立从源 130k Checkpoint 重跑并替代为正式链路验证。

| 指标 | 最终独立短训 |
|---|---:|
| 环境数 / warmup | 2048 / 300 |
| Actor 更新 | 140（逻辑迭代 130000→130140） |
| WM / Critic / Target Critic 更新 | 1732 / 2800 / 140 |
| skipped / rejected Actor 更新 | 0 / 0 |
| FP32 queued、fixed-shape compiled WM | 确认 |
| compiled H32 imagination / Critic Loss / Lambda Returns | 均确认 |
| 稳态真实 transitions/s | 3214 |
| 上一阶段参考吞吐 | 约 3371 transitions/s（本次低约 4.7%） |
| 平均采样 GPU 利用率 | 72.2% |

运行从 130k 源 Checkpoint 独立恢复，完成训练的 Actor、WM 和 Critic 更新。Actor 镜像梯度实测为基础 Actor 梯度的 4.99%，有效镜像样本 555/4096。Replay 速度奖励探针（440 条）线/角平均损失 0.500/0.298，最大 8.091/4.511；负速度回报比例 2.27%/1.14%。这些值用于观察奖励量级，不表明运动性能已有改善。短训开头出现 1 次 invalid environment reset，之后计数保持 1；没有观察到非有限梯度导致的跳过更新或 Actor 拒绝更新。

完整模式、checkpoint manifest、loss 和采样数据见 `data/final_gpu_smoke_summary.json` 与 `data/execution_mode_validation.json`。运行原始产物在仓库外：`artifacts/go2w_reference_reproduction/training/omni_precision_validation_20261216_retry2/`。训练吞吐包含采样 profile 的执行环境，与长期阶段仍有测量差异。

## 下一阶段正式训练命令

配置从源 130k 状态恢复，目标为再进行 20k 次有效 Actor 更新，使逻辑 Actor iteration 达到 150k。输出目录尚未创建；本轮未启动正式长训。命令从仓库根目录运行：

```bash
base=/home/yifeiy/ws_go2_unilab
artifact="$base/artifacts/go2w_reference_reproduction"
run="$artifact/training/omni_precision_joint_20261216_seed0"
"$artifact/venv/bin/python" tools/go2w_reference/train.py \
  --reference "$base/go2w-supermimic-reference" --aligned \
  --config tools/go2w_reference/precision_omnidirectional_training_config.json \
  --profile "$run/profile.json" --profile-every 0 \
  --execution queued --precision fp32 \
  --compile-learning imagination \
  --optimization-config tools/go2w_reference/precision_optimization_config.json \
  --imagination compiled --
```

正式训练仍需关注：速度方向对称是否改善、低速跟踪是否出现长期漂移或反向运动、停车期间的位姿保持、非目标轴串扰、障碍越障进度、负速度奖励比例和 Critic 适应。短训仅证明代码路径可执行，不证明死区、启停或楼梯能力已经解决。

## 最终150k续训准备

后续16cm任务扩展、真实物理启停积分时序以及正式训练准备已单独验收，详见[final_training_readiness.md](final_training_readiness.md)。本轮新的事件中心trace替换旧的128行启动trace：旧trace仅有step 31601的`resume_motion`，新trace覆盖实际运动、停车、零速保持和恢复。Reward输入复算误差为0；外层bridge对Reward实际位姿存在最多5.335mm的一物理子步派生状态时差，详见新报告。正式150k训练仍未启动。

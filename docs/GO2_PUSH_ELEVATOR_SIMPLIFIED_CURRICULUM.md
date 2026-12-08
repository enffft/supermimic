# Go2 Push Elevator 简化 Teacher 课程

开发在 `/home/yifeiy/ws_supermimic_push_elevator` 的 `feat/push-elevator` 完成，基线为 `64c3dc1d23f83071bbee4e0b53d5d35b7c23fc09`。开发前工作树干净。检查到桌面远程连接的 GPU 进程，未发现其他训练。使用已有的 `go2_unilab` Conda 环境和 RTX 4070 SUPER，mjwarp 3.11.0 在当前驱动下使用 eager。旧 checkpoint 保留原样。

## 速度命令与奖励

正式训练移除了 A/B/C、256 回合窗口、连续窗口通过、覆盖率晋级、旧指令回采和固定指令评估门槛。两个 Stage 的 Loco 都从第一步使用同一套机身坐标系全向采样，每 5 s 或 Reset 重采样。Mani 的速度指令维持 0，Loco 奖励由任务标志屏蔽。

120,000 条样本从运行时使用的 CUDA sampler 生成，seed 为 2026。

| 类别 | 设定 | 实测 |
| --- | ---: | ---: |
| 前进 | 20% | 20.038% |
| 后退 | 15% | 14.910% |
| 侧移 | 20% | 20.011% |
| 旋转 | 20% | 20.066% |
| 混合 | 20% | 19.990% |
| 静止 | 5% | 4.985% |

纯左 / 右侧移为 10.002% / 10.009%，纯正 / 负旋转为 10.050% / 10.016%，纯后退为 14.910%。显式低速占非静止样本 30.104%，按线速不超过 0.15 m/s 且角速不超过 0.25 rad/s 实测为 30.314%。非静止类别产生全零指令的样本为 0。

| 分量 | 负 | 零 | 正 |
| --- | ---: | ---: | ---: |
| vx | 22.533% | 45.062% | 32.406% |
| vy | 20.066% | 59.999% | 19.935% |
| wz | 20.033% | 59.944% | 20.023% |

分量直方图、vx-vy 分布和原始计数见 [分布图](../results/push_elevator_simplified/commands.png) 与 [统计 JSON](../results/push_elevator_simplified/commands.json)。vx 的正负分布来自有意设置的不等前进 / 后退概率和速度范围。

Loco 的原 15 个奖励项、权重、0.09 方差、零速基线和 0.02 s 控制周期保持原样。低速侧移与旋转的测试确认，实际速度为零时两项跟踪收益为 0，朝指令方向的速度导数为正，且奖励率只乘一次 dt。PPO 高斯分布围绕 Actor 的 tanh 均值采样，PPO 的 log-prob、动作历史及 action rate 使用实际采样的动作，执行端继续执行限幅和关节限制。测试了大于 1 的动作以及 Mani 从已搭墙姿态 Reset 时的 0.15 rad 单步目标变化上限。历史固定评估中 61.8% 的动作饱和是早期旧策略的实测值，短测没有发现裁剪或动作语义错误。饱和率按执行动作绝对值 ≥0.98 记录，仍需用正式训练曲线判断。

## 两阶段训练与单环境课程

- 默认先执行 30 分钟 100% Loco，完成当次 PPO 更新后保存并进入 Stage 2。默认总预算 120 分钟，CLI 可指定。有限预算在完整 PPO 更新边界检查，极短诊断预算仍保留至少一次混合更新。速度评估通过与否不参与切换。
- Stage 2 固定分配约 30% Loco、70% 完整 Mani，3072 环境时为 922 / 2150。沿用同一 241-D Teacher 与 12-D 动作。跨阶段严格继承 Actor 状态，重新初始化 Critic 与优化器。brace-only 保留为诊断环境。
- Mani 环境独立保存 `terrain_level` 和 `success_count`。从 30° 开始，每个 world 在本级累计两次有效按压后于回合 Reset 晋级，最高 90°。失败保留进度。已搭墙 Reset 可用于探索，不累计晋级。终局结算结合已搭墙、有效目标按压、误触、跌倒与非预期碰撞锁存，同一回合只记一次。
- 有效按压计入晋级。恢复和完整任务分别统计，完整任务评估要求按压后恢复四足站立。按坡度记录四项成功率和回合数，并记录各坡度 world 数量与累计晋级次数。
- 沿面距离继续使用 0.90–1.10 m 的离散库。30–40° 采居中名义点，50–60° 扩展沿面距离与横向偏移，70–90° 覆盖完整任务网格。站立与墙前 Reset 的起始横向偏移，随各自坡度等级从 ±0.15 m 放宽到 ±0.30 m，接近距离和朝向沿用已有全范围。16 个姿态 × 3 个坡度 × 2 种站立初始化均未与墙面或按钮发生初始接触。
- 发现并修复 mjwarp 3.11 在创建数据时缓存 world-welded 墙面世界位姿的问题。此前只写每 world 模型参数时，实际碰撞可能仍使用原位。现在在选中 Reset 时同步写入墙面的世界位置和旋转缓存。测试直接验证晋级 world 的碰撞墙面法向正确、其他 world 保持原配置，Loco world 实际没有墙面接触。按钮仍是物理滑块。

搭墙前保留 Base 和双前腿支撑引导。搭墙后按原有 0.25 s 交接，放宽 Base 并解除操作足位置约束，支撑足引导继续生效。完成交接后将 Base/支撑密集引导乘 0.30。按四项权重计算，交接后其理论上限约为 0.54/s，完整 10 s 仅此部分约 5.4，真实按压仍有 8 分一次性奖励。按钮接近与按压引导随支撑交接增强，成功后关闭，恢复奖励启用。未向 Actor 增加按钮位移或进度真值。这个调整通过事件和奖励测试，实际探索效果仍需正式训练验证。

## 验证与诊断

- 31 项直接相关测试通过，包括 CUDA 采样覆盖、极短预算下的真实 CPU PPO 自动切换、独立环境晋级与失败保持、重复结算、坡度和按钮 Reset 隔离、奖励隔离、Checkpoint 恢复和旧物理接口回归。用 Stage 1 checkpoint 重启超短运行时，直接进入 Stage 2，保留已消耗的 Stage 1 时间。
- 32 环境 Stage 2 GPU PPO smoke 采集 256 个 transitions，Loco / Mani 为 80 / 176，Actor 参数变化、损失有限、接触溢出为 0，Checkpoint 可读。短测没有按钮成功事件。
- [同一 mjwarp 批次的多坡度截图](../results/push_elevator_simplified/mixed_worlds.png) 同时展示平地 Loco 与 30/60/90° Mani。截图使用诊断姿态初始状态和实际仿真后的状态，观察到了本轮的场景隔离与坡度布置。
- Checkpoint 保存 resolved config、两段训练时钟、Actor/Critic/优化器、各 world 任务和课程张量及 RNG。恢复后重建物理回合，保留任务分配、坡度与成功次数。旧全局课程 checkpoint 仅支持显式 `--init-actor`，不能用 `--resume` 解释为新课程。
- [采样与独立晋级](../src/supermimic/push_elevator/unilab/curriculum.py)、[任务逻辑](../src/supermimic/push_elevator/unilab/task.py)、[训练与恢复](../src/supermimic/push_elevator/unilab/train.py)、[场景和 Reset](../src/supermimic/push_elevator/unilab/model.py)、[配置](../configs/push_elevator/unilab.yaml)、[测试](../tests/test_push_elevator_unilab.py)。CLI、环境入口和评估同步切换至简化流程。

## 3072 环境吞吐

| 模式 | 物理 steps/s | 环境 transitions/s | 完整 PPO transitions/s | PPO s/update | GPU 峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100% Loco | 135,166 | 32,705 | 20,845 | 4.72 | 2,559 |
| 混合 30% / 70% | 133,416 | 12,628 | 10,120 | 9.71 | 2,561 |

两组均使用 32 步 rollout、96 个 1024 样本 minibatches、5 个 PPO epochs，奖励和损失有限、接触缓冲区溢出为 0。平地比同机历史 21,562 transitions/s 低约 3.3%。混合环境采用 2 ms step、十个物理子步及真实按压检测，CPU/显存尚有余量。以上是单次带检查的 PPO update 吞吐，长程性能仍需观察。原始数据见 [平地 benchmark](../results/push_elevator_simplified/bench_loco.json)、[混合 benchmark](../results/push_elevator_simplified/bench_button.json) 和 [GPU smoke](../results/push_elevator_simplified/smoke.json)。

实现提交为 `4f57aec0e8b4ff8f9722a9bdc517a122f0df5b81`。本报告和实测产物随同一分支提交。报告提交可在当前仓库用 `git log -1 --format=%H -- docs/GO2_PUSH_ELEVATOR_SIMPLIFIED_CURRICULUM.md` 查询。

## 正式训练命令

本轮只运行了必要的短测，未开始正式长训。以下命令会从随机初始化训练 30 分钟全向 Loco，随后使用同一 Actor 进入混合任务，按各 world 的结果独立向 90° 晋级。

```bash
cd /home/yifeiy/ws_supermimic_push_elevator
PYTHONPATH=src OMP_NUM_THREADS=2 conda run --no-capture-output -n go2_unilab \
  python -m supermimic.push_elevator.unilab train \
  --backend mjwarp --envs 3072 --loco-pretrain-minutes 30 \
  --total-training-minutes 120 --log-dir logs/push_elevator_teacher
```

训练日志和 Checkpoint 写入该目录。Stage 1 在 `loco/latest.pt`，Stage 2 在 `button/latest.pt`。恢复时传 `--resume <latest.pt>` 并保持原环境数。固定指令评估及 Viewer 仍可用 `eval` 或 `play` 命令独立运行。当前尚无新正式训练的全向步态、垂直墙面按压或恢复成功率。

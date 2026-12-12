# Go2 单任务搭墙训练 · 2026-12-12

[两小时训练复盘、滑移实验与 GPU 对照数据](audits/go2_wall_brace_20261212/README.md)

目标是从四足站立自行接近，在 90° 墙上用双前足支撑，双后足留在地面。15° 至 80° 用于练习。保留真实按钮几何，碰盖算违规。旧按键训练已在更新 333 正常停存；本次从更早的双头 1165 权重重新建立优化器。没有按键轨迹、支撑姿态脚本、IK 动作覆盖、预搭墙重置或机身外力。

## 依据和取舍

- [Legs as Manipulator](https://arxiv.org/pdf/2303.11330) 将爬墙和单腿操作拆开，用斜坡课程学习上墙。此处只保留行走接近和搭墙。参考 [Extreme Parkour](https://arxiv.org/pdf/2309.14341) 的地形课程思路，保留固定练习世界，另设可晋级世界。直接给垂直墙分配独立样本，避免所有世界都卡在低坡。
- [GeCCo](https://arxiv.org/abs/2509.17582) 以期望接触点引导全身运动。这里利用两个真实支撑区域，以离区域更远的脚计算进度，首次靠近和连续保持分别给奖励。额外惩罚头下缘靠近坡面和落脚前过快的法向速度。净空估算用于奖励，成败仍由真实接触决定。
- [DeepMimic](https://arxiv.org/pdf/1804.02717) 讨论参考状态初始化和提前终止。本轮从站姿开始，排除预搭墙姿态对成绩的影响，违规直接终止，物理跌倒另报。
- 1165 在原局部中距离起点的 90° CPU 诊断中，32 回合均未取得区内双前足承载，30 个回合首次违规为下头部碰墙。扫描 0.800 至 1.115 m 的 64 个距离后，选 0.955 m 作为统一起点。这里指沿接近方向的机身原点到坡脚距离，横向对准各坡的接近目标，航向无偏差。固定起点数据不能代表任意站位的泛化能力。

## 训练与验收

4096 个世界全部做搭墙。冻结行走分支和 Actor 主干，接触前按几何切换。行走与搭墙初始采样标准差分别缩到原来的 35% 和 50%。策略均值仍由原网络产生。每 18 个世界中，前 9 个固定练习 15/20/30/40/50/60/70/80/90°，其余从 30/40/40/50/50/60/60/70/90° 出发，累计两次合格后晋级。训练分布会变化，高坡碰撞提前终止使失败回合更短。应按坡度和结算回合数比较。

- 原有 brace_success_rate 衡量干净回合内曾连续稳定 1 秒。新 finish_stable_rate 要求结束时仍满足连续 2 秒，50 Hz 下为 100 步。正式评估时使用完整 10 秒。双前足在区域内各 ≥2.5 N、两后足着地，滑移 <0.08 m/s、机身线速度 <0.10 m/s、角速度 <0.45 rad/s。中断即重新计时。
- 在 metrics.jsonl 按窗口累加 wall/90deg/finish_stable_count 除以 wall/90deg/episodes。没有结算样本时跳过。区分曾双足承载、最终保持、碰撞与物理跌倒。训练模式带探索，确定性回放在同一起点只需一个世界。
- 初始权重单次确定性 CPU 回放的最长保持分别为 30° 2.42 s、40° 1.18 s、50° 1.34 s、60° 和 90° 均 0 s。仅 30° 通过末段 2 秒标准。此次探测用于选起点，不是独立测试集。

## 命令

在仓库根目录的 go2_unilab 环境中运行。已有训练时不要重复启动。恢复使用 train --resume 并指定同一日志目录和总时长。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2
CLI=supermimic.push_elevator.ppo_dual_head_cli
RUN=logs/go2_wall_brace_1165_120min
python -m "$CLI" train --wall-brace --init-model logs/go2_ppo_dual_head_240min_fresh/checkpoint_001165.pt --envs 4096 --minutes 120 --log-dir "$RUN"
python -m "$CLI" evaluate "$RUN/checkpoint.pt" --slope 90 --envs 1 --seconds 10 --include-worlds
python -m "$CLI" evaluate "$RUN/checkpoint.pt" --slope 90 --envs 32 --seconds 10 --sample-actions
python -m "$CLI" play "$RUN/checkpoint.pt" --slope 90 --reset standing --until-done
```

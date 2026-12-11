# Go2 Push Elevator Full-Mani Policy

实现提交 `0744d2d255b19176cbdcfa263f168ea4fa932a81`，分支 `feat/push-elevator`，基线 `fda3ade`。本轮将 Mani 改为整回合固定使用 Mani Head，并提供可独立配置的前足–坡面摩擦。旧权重在缩短起步距离后能从普通站姿完成部分固定路由回合。两档增摩擦测试均出现稳定性代价，因此正式配置保留实测有效值 **0.65**。 [上一轮数据及交接截图](GO2_PUSH_ELEVATOR_DUAL_HEAD_TRAINING_REVIEW.md)

## 控制与迁移

Full-Mani 通过训练入口的 `--init-model` 启用。每个环境在 reset 时按任务选择 Head，Mani 从第一条 12 维动作开始使用 Mani Head，并读取完整坡面、按钮和支撑区域观测。接触建立或丢失、越过 Goal A、后退、搭墙成功等事件均不重新选择 Head。保留旧 `precontact` 路由及其历史 checkpoint；Play/Evaluate 可单独覆盖路由、起点分布和摩擦，以做受控对照。

Shared Backbone、双 Actor/Value Head、235D Actor 观测、逐关节 log std 和原固定安全关节映射保持兼容。普通 Loco 维持原观测屏蔽与全向速度采样。新模式的 PPO 按 Loco 和 Mani 两组分层抽样，保留组内 Advantage 归一化、组均衡 loss、原始动作与 log probability、GAE 和 timeout bootstrap。Mani 全程使用已有 Mani reward，接触奖励按传感器和几何生效。集成维持 50 Hz 控制、2 ms 物理步、PD 与力矩限位。坡度为 15/20/30/40/50/60/70/80/90°，每环境同坡度两次干净成功晋级，按钮沿面距离 0.75 m。稳定搭墙依旧要求区内双足各 ≥2.5 N、两后足地面支撑、滑移 <0.08 m/s、机身速度 <0.10 m/s、角速度 <0.45 rad/s，连续 1 秒且回合干净。

两种起点各 50%，按 Goal A 航向测到坡脚的推进距离。横向以 Goal A 为中心采样 ±0.10 m，偏航误差 ±15°，全为默认四足姿态、零初速。

| 起点 | 配置距离 | 9 坡度实际抽样距离 | 首帧机体系前向指令 |
|---|---:|---:|---:|
| Near | 0.50–0.70 m | 0.510–0.689 m | 0.134–0.163 m/s |
| Medium | 0.70–1.00 m | 0.709–0.994 m | 0.139–0.306 m/s |

每坡每类 32 个初态，共 576 个，独立 MuJoCo FK/contact forward 检查未发现坡面接触、非足端碰撞或超过 1 µm 的穿透。速度引导沿用原几何关系，经过 Goal A 继续向坡面运动，区内双前足承载后减速。

初始化使用 `logs/go2_ppo_dual_head_240min_fresh/checkpoint_000900.pt`，SHA-256 为 `d6bed20f23a2e571fdb0dbb4a1ea4eca8b381ad95b967e6dfd3e8d4cbaa706d0`。继承 Actor、Critic、两个 std 向量与兼容的输入缩放 buffer，初始物理 std 的逐关节均值分别为 **0.1161 / 0.0240 rad**。同输入同 Head 的动作均值、Value、std 和解码后的物理目标一致。优化器、学习率调度、rollout、课程信用和 episode 从头开始。严格 `--resume` 校验新路由、起点、场景及模型配置，旧路由的权重跨模式进入新流程须用 `--init-model`。

## 摩擦的真实生效方式

用 MuJoCo 的运行时 contact 直接读两个切向摩擦系数。旧版足端自身 geom 设置为 1.0，但坡面优先级 2 高于足端 1，所以坡面接触实际采用 0.65。地面优先级为 0，按钮为 3。正式配置中没有摩擦 DR 事件。配置增摩擦时，仅为 FL/FR 足端碰撞体与坡面建两条显式 pair，保留接触维数、软约束参数、扭转和滚动摩擦。请求值低于原值会保留原摩擦。

| 接触 | 原有效值 | 前足坡面候选 1.0 时 |
|---|---:|---:|
| 前足–地面 | 1.00 | 1.00 |
| 前足–坡面 | 0.65 | 1.00 |
| 前足–按钮 | 0.45 | 0.45 |

两后足和机身的坡面接触仍走原 geom 规则。新模式在 resolved config 记录实际前足系数；启用显式 pair 时，mjwarp 启动会核对编译的 geom 配对和 Warp 模型上的摩擦数组。CUDA 上的该检查本次未运行。 [物理接触验证](../results/push_elevator_full_mani/cpu_validation.json)

## 只改一个因素的确定性回放

同一 Update 900、每条件每起点 32 世界、10 秒、同一摩擦 0.65。表中两列数字分别为固定 reset ID 0/1 的成功回合数，每类分母 32。旧起点是普通远起点／墙前，局部起点对应 Medium／Near。同一套起点下，两种路由的初始状态哈希一致。

| 坡度 | 旧路由＋旧起点 | 旧路由＋局部起点 | 固定 Mani＋旧起点 | 固定 Mani＋局部起点 |
|---|---:|---:|---:|---:|
| 15° | 30 / 32 | 29 / 32 | 2 / 32 | 23 / 32 |
| 20° | 31 / 32 | 29 / 32 | 2 / 32 | 20 / 32 |
| 30° | 28 / 31 | 28 / 31 | 0 / 31 | 22 / 31 |
| 40° | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

旧路由仅在 15°、旧远起点组有 1/32 回合未合法选到 Mani。局部起点降低了旧权重在固定路由下的接近难度，但单纯取消接管，并没有改善这批未微调权重的总体成功率。固定路由所有回合切换次数均为 0，仍可能出现较大的关节目标变化。30° Medium 的目标最大关节步差 P95 为 0.401 rad，旧路由同起点为 0.248 rad。对应足端同时无地面或坡面支撑的累计时长均值为 0.48 s 和 0.34 s。 [配对回放数据](../results/push_elevator_full_mani/paired_replay.json)

### 防滑对照

下表均固定 Mani 路由和局部起点。下滑为连续承载样本中，两前足沿坡向下的位移增量累加后，按有有效承载的世界平均。承载门槛为每足 2.5 N，未承载的样本不计为不滑。完整数据另记录沿坡下行超过 0.02 m/s 的足秒、切向速度、法向与切向力、到首次接触及稳定的时间、后足丢失支撑和目标步差。接触峰值仅为 50 Hz 读数。

| 坡度／起点 | 稳定成功 0.65／0.8／1.0 | 下滑 m 0.65／0.8／1.0 | 跌倒 0.65／0.8／1.0 |
|---|---:|---:|---:|
| 15° Medium | 23 / 19 / 13 | 0.272 / 0.301 / 0.354 | 0 / 0 / 0 |
| 15° Near | 32 / 32 / 32 | 0.271 / 0.296 / 0.350 | 0 / 0 / 0 |
| 30° Medium | 22 / 19 / 8 | 0.762 / 0.574 / 0.722 | 3 / 5 / 10 |
| 30° Near | 31 / 24 / 21 | 0.616 / 0.611 / 0.656 | 1 / 3 / 6 |
| 40° Medium | 0 / 0 / 0 | 1.913 / 1.492 / 0.985 | 5 / 8 / 16 |
| 40° Near | 0 / 0 / 0 | 2.203 / 1.478 / 0.990 | 4 / 9 / 20 |

15° Medium 在 0.65→1.0 时，两档几乎有相同的有效承载样本数，但下滑足秒从 51.0 升至 186.1，最长保持均值由 2.96 s 降到 1.45 s。30° Medium 使用 0.8 虽减少累计下滑，同时降低成功率。1.0 则把 30° Medium 的 50 Hz 前足载荷峰值由 343 N 提至 391 N。40° 增摩擦后累计下滑有下降，但跌倒增多、承载时段变化，全组稳定成功仍为 0。摩擦上限与实际法向力、足端轨迹和姿态共同作用，几组复放不足以把原下滑归因于摩擦介质本身。默认保留 0.65。两档候选均可显式用于后续试验，本次未继续加到 1.2。 [0.65/1.0 数据](../results/push_elevator_full_mani/paired_replay.json) · [0.8 数据](../results/push_elevator_full_mani/friction_080.json)

## 验证结果与正式训练前检查

- CPU 回归共 **90 项通过、17 项 CUDA 用例跳过**。固定路由、首帧观测、9 坡度站姿、摩擦、模型复制与严格恢复均通过。
- CPU 32 环境、每环境 32 步、每轮 5 epochs，共 3 轮。每轮 Loco 和 Mani 各 512 transitions，两分支、双 Value、两组 std 和共享主干实际更新，无非有限值或接触溢出，第 3 轮权重与优化器可恢复。采集约 2,822–2,906 transitions/s，整轮约 1.34–1.68 s。
- **首轮 Mani KL 明显异常。** 32 世界默认摩擦的三轮 Mani KL 为 **13.729 / 0.0567 / 0.0080**，首轮 Loco KL 为 0.0813。首轮 Mani KL 远高于目标 0.01，随后随 adaptive KL 降低。大规模实际首轮仍需单独验证；CPU 短测权重未用作正式初始化，也没有据此改学习率或探索算法。
- Update 900 在新入口复测十组平地固定指令共 **0/80 跌倒**，平均 XY/Yaw RMSE 为 0.070 m/s、0.150 rad/s。15° 第 0 个 Medium 起点的完整复放全程 `HEAD: MANI`，0 次切换，最长稳定保持 3.96 秒。 [CPU 与平地数据](../results/push_elevator_full_mani/cpu_validation.json) · [10 秒完整回放](../results/push_elevator_full_mani/15deg_medium.mp4)
- 按任务间隔离要求，本轮未启动 GPU 128/4096 smoke、CUDA 回归或任何长训，尚无本版本的 GPU 吞吐、显存、接触容量及大规模 KL 实测。

## 命令

```bash
ROOT=/home/yifeiy/ws_supermimic_push_elevator
PY=/home/yifeiy/miniconda3/envs/go2_unilab/bin/python
SOURCE="$ROOT/logs/go2_ppo_dual_head_240min_fresh/checkpoint_000900.pt"
RUN="$ROOT/logs/go2_ppo_dual_head_full_mani_120min"
export PYTHONPATH="$ROOT/src" OMP_NUM_THREADS=2

go2_full() {
  "$PY" -m supermimic.push_elevator.ppo_dual_head_cli "$@"
}

# GPU 空闲且获准后分别验证候选材质和正式配置
go2_full train --init-model "$SOURCE" --envs 128 --updates 3 \
  --wall-foot-friction 1.0 --log-dir "${RUN}_smoke128"
go2_full train --init-model "$SOURCE" --envs 4096 --updates 3 \
  --log-dir "${RUN}_smoke4096"

# Train
go2_full train --init-model "$SOURCE" --backend mjwarp --envs 4096 \
  --minutes 120 --log-dir "$RUN"

# Resume
go2_full train --resume "$RUN/checkpoint.pt" --minutes 120 --log-dir "$RUN"

# 复放当前验证样本
MUJOCO_GL=glfw go2_full play "$SOURCE" --slope 15 --reset medium \
  --head-routing task_fixed --mani-starts local --envs 32 --world 0 --until-done

# Evaluate
go2_full evaluate "$RUN/checkpoint.pt" --loco --envs 8 --seconds 5 --include-worlds
go2_full evaluate "$RUN/checkpoint.pt" --slope 30 --envs 32 --seconds 10 --include-worlds
"$PY" "$ROOT/scripts/evaluate_go2_full_mani.py" "$RUN/checkpoint.pt" "$RUN/all_slopes.json" \
  --after-training
"$PY" "$ROOT/scripts/evaluate_go2_full_mani.py" "$RUN/checkpoint.pt" "$RUN/all_slopes_sampled.json" \
  --after-training --sample-actions
```

GPU smoke 及正式 Train 使用独立目录和 checkpoint。每 25 更新一份独立存档，并保留第 0 次权重及最接近 15/30/60/90/120 分钟的权重。Full-Mani Viewer 保留 Ghost、坡度、按钮和支撑区域，隐藏接管线。原前足摩擦和更高候选值可用 `--wall-foot-friction` 独立覆盖评估；正式默认已经是原摩擦。

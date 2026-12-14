# Go2W Blind 正式尺寸长训与固定评测

2026 年 12 月 14 日北京时间 02:00 从随机初始化启动，seed 0。训练使用 `4e68f21ba275c4dd99d9330e7671e6b6e36f3c51`，固定参考源码 `9d15569a8e7d688eda27b3ed2ae14315ea90bbd2`。运行在 RTX 4070 SUPER 12 GB，驱动 535.230.02，PyTorch 2.11.0+cu126、MJLab 1.6.1、MuJoCo/MuJoCo Warp 3.11.0、Warp 1.16.0。环境执行为 MJLab/Warp queued，学习编译为 all，精度为 FP32，物理 CUDA Graph 禁用。 [运行元数据与训练数据](data/long_run_training.json)

## 训练结果

训练以 80,000 轮为上限，每 5,000 轮保存一次并检查 8 小时预算。达到预算后在 **60,000 轮**完成保存并正常退出。训练循环用时 **8 小时 7 分 27 秒**，实际采集 **122,880,000** 条真实转移。配置为 2,048 环境，WM 有效批和微批 2,048、H8、每轮 4 次，Actor 有效批 4,096、微批 1,024、H32，Critic 5×4，预热 300 轮。其余训练配置见 [正式配置](../../../tools/go2w_reference/blind_training_config.json)。

| 指标 | 实测 |
| --- | ---: |
| 全程真实 transitions/s | 4,201.5 |
| 稳态真实 transitions/s，单轮耗时中位数折算 | 4,251.1 |
| 稳态真实 / 想象 transitions/s，完整迭代平均耗时折算 | 4,198.9 / 268,729.4 |
| 50,000–60,000 轮真实 transitions/s | 4,030.6 |
| 实际 WM / Actor / Critic 更新 | 239,972 / 59,700 / 1,194,000 |
| 想象转移 | 7,824,998,400 |
| PyTorch allocated / reserved 峰值 | 3,259 / 3,322 MiB |
| 整卡显存采样峰值 / 稳态 GPU 平均利用率 | 7,441 MiB / 79.3% |
| 跳过的非有限更新 / 无效环境恢复 | 0 / 55 |

全程日志未记录 CUDA 710 或运行时异常。本次 40,000 轮时已用 5 小时 20 分 29 秒。最后 10,000 轮吞吐低于全程中位数，本次采用无同步阶段诊断的训练配置，现有数据无法把降速归因到单一阶段。最近 1,000 轮的日志 WM loss 均值为 0.356，20,000 轮对应窗口为 0.530，二者来自各自阶段的训练 Replay。

## 固定能力评测

使用 `model_60000.pt`、MJLab/Warp queued、`cuda:0`。沿用公开 Blind 权重此前的 9 种能力、同一组种子 2026/2027/2028、同一时长及阈值。平地列给出三个种子的目标轴全程 RMSE 均值，停止行给出 `vx / vy / wz` 三轴。楼梯使用 +0.50 m/s 直行指令，表中为成功穿越用时。两份权重均通过 **27/27**。本次评测没有跌倒或触发非轮碰撞。 [本次逐例](data/long_run_evaluation.json) · [公开权重逐例](data/acceleration_debug_public_gpu.json)

| 固定测试 | 本次通过 | 本次误差或用时 | 公开权重误差或用时 |
| --- | ---: | ---: | ---: |
| 停止 | 3/3 | 0.00966 / 0.00156 m/s / 0.02266 rad/s | 0.01009 / 0.00267 m/s / 0.01527 rad/s |
| 前进 +0.30 m/s | 3/3 | 0.04200 m/s | 0.05021 m/s |
| 后退 −0.30 m/s | 3/3 | 0.02964 m/s | 0.02992 m/s |
| 侧移 +0.20 m/s | 3/3 | 0.02677 m/s | 0.02743 m/s |
| 侧移 −0.20 m/s | 3/3 | 0.02099 m/s | 0.02419 m/s |
| 偏航 +0.40 rad/s | 3/3 | 0.03827 rad/s | 0.03468 rad/s |
| 偏航 −0.40 rad/s | 3/3 | 0.02811 rad/s | 0.05038 rad/s |
| 20 cm 连续上楼 | 3/3 | 6.38–6.44 s | 6.28–6.54 s |
| 20 cm 连续下楼 | 3/3 | 6.36–6.46 s | 6.14–6.20 s |

## 训练课程中的地形表现

训练平均地形等级从 30,000 轮的 3.67 升至 60,000 轮的 4.22，终点有 981/2,048 个环境达到 Level 5。20 cm 上楼的在线课程通过率在末段仍约 31%。课程统计筛选近似直行的回合，初始状态、指令幅值和探索动作仍随训练变化。固定评测的三次上楼成功覆盖的是指定速度和种子下的闭环表现。

| 训练区间 | 20 cm 上楼 | 上楼终止次数 | 20 cm 下楼 |
| --- | ---: | ---: | ---: |
| 30,000–40,000 | 650/2,040（31.9%） | 846 | 1,364/1,807（75.5%） |
| 40,000–50,000 | 720/2,307（31.2%） | 908 | 1,426/1,868（76.3%） |
| 50,000–60,000 | 701/2,305（30.4%） | 912 | 1,408/1,857（75.8%） |

终点仍在命令 Stage 1，`vx` 为 −0.50 至 +1.00 m/s，`vy` 为 ±0.40 m/s，`wz` 为 ±1.00 rad/s。升到 Stage 2 需要本阶段 8 cm 上楼累计通过率达到 60%，实际为 1,209/2,596（46.6%）。速度跟踪 EMA 满足晋级阈值。

## 播放与复评

从项目工作区根目录运行。旧 UniLab 播放入口的地形机器人资产仅包含车轮网格，且原窗口同时显示碰撞几何。Blind 播放入口使用固定参考源码的 29 个机器人 visual mesh，默认显示机身 OBJ、轮子和小腿 STL，并关闭机器人碰撞体图层。用 60,000 轮权重确认了 EGL 截图中的网格外观，GLFW 窗口完成 5 步和 100 步两次播放并正常退出。窗口跟随机身，`R` 重置，`C` 切换碰撞体叠加。将 `--terrain-kind up` 改为 `down` 可看同级下楼。

```bash
base=/home/yifeiy/ws_go2_unilab
artifact="$base/artifacts/go2w_reference_reproduction"
ref="$base/go2w-supermimic-reference"
py="$artifact/venv/bin/python"
pt="$artifact/training/blind_locomotion_20261214-020000_seed0/model_60000.pt"

MUJOCO_GL=glfw WARP_CACHE_PATH="$artifact/cache/warp" \
  "$py" -B tools/go2w_reference/play.py --reference "$ref" --checkpoint "$pt" \
  --device cuda:0 --terrain-kind up --terrain-level 5 --vx 0.50

out="$(mktemp -d "$artifact/eval/blind-review-XXXXXXXX")"
MUJOCO_GL=egl WARP_CACHE_PATH="$artifact/cache/warp" \
  "$py" -B tools/go2w_reference/evaluate.py --aligned --reference "$ref" \
  --checkpoint "$pt" --device cuda:0 --execution queued --output "$out/results" \
  --select stop forward_+0.30 backward_-0.30 lateral_+0.20 lateral_-0.20 yaw_+0.40 yaw_-0.40 up_L5 down_L5
```

本机训练目录为 `artifacts/go2w_reference_reproduction/training/blind_locomotion_20261214-020000_seed0`。完整评测日志、轨迹和图保存在 `artifacts/go2w_reference_reproduction/eval/blind_locomotion_20261214-020000_seed0_60000-BXSsc5cn`。Checkpoint SHA-256 记录在训练数据中。
